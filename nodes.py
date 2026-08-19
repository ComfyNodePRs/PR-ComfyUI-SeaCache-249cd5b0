"""Native ComfyUI implementation of SeaCache.

SeaCache's published implementation targets Diffusers and the authors' native
inference scripts.  This module adapts its SEA-filtered change metric to
ComfyUI's native FLUX, HunyuanVideo and Wan 2.1 DiTs.

The copied calling conventions in the three forward functions intentionally
track ComfyUI's native model implementations.  Keep this node updated with
ComfyUI when those model APIs change.
"""

from __future__ import annotations

import logging
import math
from unittest.mock import patch

import torch

import comfy.ldm.common_dit
import comfy.model_management as model_management
import comfy.model_patcher
import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.flux.layers import apply_mod, timestep_embedding
from comfy.ldm.wan.model import repeat_e, sinusoidal_embedding_1d

try:
    from comfy.ldm.minimax.model import MiniMaxH3Model, unpack_audio, unpatchify_video
except ImportError:  # Allows the node to load on ComfyUI versions predating H3.
    MiniMaxH3Model = None
    unpack_audio = None
    unpatchify_video = None


_STATE_ATTR = "_seacache_state"
_H3_CACHE_KEY = "_seacache_minimax_h3"
_H3_WRAPPER_KEY = "seacache_minimax_h3"


def _relative_l1(current: torch.Tensor, previous: torch.Tensor) -> float:
    numerator = (current - previous).abs().mean()
    denominator = previous.abs().mean().clamp_min(1e-16)
    return float((numerator / denominator).detach().float().cpu())


def _sea_filter(x: torch.Tensor, a: float, b: float, dims: tuple[int, ...], power: float) -> torch.Tensor:
    """Apply SeaCache's separable, scheduler-aligned Wiener filter.

    The upstream code uses a full complex FFT (`real=False`), so this does too;
    changing it to rFFT alters the filter normalisation and cache schedule.
    """
    original_dtype = x.dtype
    x32 = x.contiguous().float()
    eps = 1e-16
    gain = None
    for dim in dims:
        frequency = torch.fft.fftfreq(x32.shape[dim], device=x32.device, dtype=torch.float32).abs()
        spectrum = 1.0 / (frequency.pow(power) + eps)
        axis_gain = (a * spectrum) / (a * a * spectrum + b * b + eps)
        shape = [1] * x32.ndim
        shape[dim] = axis_gain.shape[0]
        axis_gain = axis_gain.reshape(shape)
        gain = axis_gain if gain is None else gain * axis_gain

    mean_gain = gain.mean()
    if torch.isfinite(mean_gain) and mean_gain > 0:
        gain = gain / mean_gain
    return torch.fft.ifftn(torch.fft.fftn(x32, dim=dims) * gain, dim=dims).real.to(original_dtype)


def _filter_tokens(
    tokens: torch.Tensor,
    grid: tuple[int, ...] | None,
    transformer_options: dict,
    power: float,
) -> torch.Tensor:
    """SEA-filter token features only when their token count matches the grid."""
    if grid is None or math.prod(grid) != tokens.shape[1]:
        # Reference latents / special context can add tokens.  Preserve a safe
        # cache metric in those cases instead of reshaping the wrong layout.
        return tokens
    shaped = tokens.reshape(tokens.shape[0], *grid, tokens.shape[-1])
    filtered = _sea_filter(
        shaped,
        transformer_options["_seacache_a"],
        transformer_options["_seacache_b"],
        tuple(range(1, len(grid) + 1)),
        power,
    )
    return filtered.reshape_as(tokens)


def _partitions(batch: int, transformer_options: dict) -> list[tuple[int, slice]]:
    cond_or_uncond = list(transformer_options.get("cond_or_uncond") or [])
    if cond_or_uncond and batch % len(cond_or_uncond) == 0:
        chunk = batch // len(cond_or_uncond)
        return [(int(key), slice(index * chunk, (index + 1) * chunk)) for index, key in enumerate(cond_or_uncond)]
    return [(0, slice(0, batch))]


def _reset_state(model) -> None:
    setattr(model, _STATE_ATTR, {})


def _cache_decision(model, representation: torch.Tensor, transformer_options: dict) -> tuple[bool, list[tuple[int, slice]]]:
    """Update per-CFG-branch cache state and return whether blocks must run."""
    if not transformer_options.get("_seacache_enabled", False):
        _reset_state(model)
        return True, _partitions(representation.shape[0], transformer_options)

    cache_device = transformer_options["_seacache_device"]
    representation = representation.to(cache_device).detach()
    states = getattr(model, _STATE_ATTR, None)
    if states is None:
        states = {}
        setattr(model, _STATE_ATTR, states)

    threshold = transformer_options["_seacache_threshold"]
    must_run = False
    partitions = _partitions(representation.shape[0], transformer_options)
    for key, section in partitions:
        current = representation[section]
        state = states.setdefault(key, {"previous": None, "residual": None, "accumulated": 0.0})
        previous = state["previous"]
        if previous is None or previous.shape != current.shape or state["residual"] is None:
            state["accumulated"] = 0.0
            should_run = True
        else:
            try:
                state["accumulated"] += _relative_l1(current, previous)
                should_run = state["accumulated"] >= threshold
            except RuntimeError:
                state["accumulated"] = 0.0
                should_run = True
            if should_run:
                state["accumulated"] = 0.0
        state["previous"] = current
        must_run = must_run or should_run
    return must_run, partitions


def _store_residuals(model, source: torch.Tensor, result: torch.Tensor, partitions, transformer_options: dict) -> None:
    states = getattr(model, _STATE_ATTR)
    cache_device = transformer_options["_seacache_device"]
    residual = (result - source).to(cache_device).detach()
    for key, section in partitions:
        states[key]["residual"] = residual[section]


def _restore_residuals(model, target: torch.Tensor, partitions) -> torch.Tensor:
    states = getattr(model, _STATE_ATTR)
    target = target.clone()
    for key, section in partitions:
        target[section] += states[key]["residual"].to(target.device)
    return target


def _flux_seacache_forward(
    self,
    img,
    img_ids,
    txt,
    txt_ids,
    timesteps,
    y,
    guidance=None,
    control=None,
    timestep_zero_index=None,
    transformer_options={},
    attn_mask=None,
):
    # FLUX Kontext's special per-token timestep modulation is not in SeaCache's
    # supported model list.  Use the native implementation unchanged there.
    fallback = transformer_options.get("_seacache_original_forward_orig")
    if timestep_zero_index is not None or self.params.global_modulation:
        return fallback(img, img_ids, txt, txt_ids, timesteps, y, guidance, control, timestep_zero_index, transformer_options, attn_mask)

    transformer_options = transformer_options.copy()
    patches = transformer_options.get("patches", {})
    patches_replace = transformer_options.get("patches_replace", {})
    if img.ndim != 3 or txt.ndim != 3:
        raise ValueError("SeaCache: FLUX img and txt inputs must be rank-3 tensors.")

    img = self.img_in(img)
    vec = self.time_in(timestep_embedding(timesteps, 256).to(img.dtype))
    if self.params.guidance_embed and guidance is not None:
        vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
    if self.vector_in is not None:
        if y is None:
            y = torch.zeros((img.shape[0], self.params.vec_in_dim), device=img.device, dtype=img.dtype)
        vec = vec + self.vector_in(y[:, :self.params.vec_in_dim])
    if self.txt_norm is not None:
        txt = self.txt_norm(txt)
    txt = self.txt_in(txt)

    if "post_input" in patches:
        for post_input in patches["post_input"]:
            output = post_input({"img": img, "txt": txt, "img_ids": img_ids, "txt_ids": txt_ids, "transformer_options": transformer_options})
            img, txt, img_ids, txt_ids = output["img"], output["txt"], output["img_ids"], output["txt_ids"]

    pe = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1)) if img_ids is not None else None
    grid = None
    if img_ids is not None and img_ids.shape[-1] >= 3:
        height = int(img_ids[0, :, 1].max().item()) + 1
        width = int(img_ids[0, :, 2].max().item()) + 1
        grid = (height, width)
    mod1, _ = self.double_blocks[0].img_mod(vec)
    monitor = apply_mod(self.double_blocks[0].img_norm1(img), 1 + mod1.scale, mod1.shift)
    monitor = _filter_tokens(monitor, grid, transformer_options, power=2.0)
    should_run, partitions = _cache_decision(self, monitor, transformer_options)

    blocks_replace = patches_replace.get("dit", {})
    if should_run:
        original_img = img.clone()
        transformer_options["total_blocks"] = len(self.double_blocks)
        transformer_options["block_type"] = "double"
        for index, block in enumerate(self.double_blocks):
            transformer_options["block_index"] = index
            if ("double_block", index) in blocks_replace:
                def block_wrap(args, block=block):
                    image, text = block(img=args["img"], txt=args["txt"], vec=args["vec"], pe=args["pe"], attn_mask=args.get("attn_mask"), transformer_options=args["transformer_options"])
                    return {"img": image, "txt": text}
                output = blocks_replace[("double_block", index)]({"img": img, "txt": txt, "vec": vec, "pe": pe, "attn_mask": attn_mask, "transformer_options": transformer_options}, {"original_block": block_wrap})
                img, txt = output["img"], output["txt"]
            else:
                img, txt = block(img=img, txt=txt, vec=vec, pe=pe, attn_mask=attn_mask, transformer_options=transformer_options)
            if control is not None and index < len(control.get("input", [])):
                addition = control["input"][index]
                if addition is not None:
                    img[:, :addition.shape[1]] += addition

        if img.dtype == torch.float16:
            img = torch.nan_to_num(img, nan=0.0, posinf=65504, neginf=-65504)
        img = torch.cat((txt, img), dim=1)
        transformer_options["total_blocks"] = len(self.single_blocks)
        transformer_options["block_type"] = "single"
        transformer_options["img_slice"] = [txt.shape[1], img.shape[1]]
        for index, block in enumerate(self.single_blocks):
            transformer_options["block_index"] = index
            if ("single_block", index) in blocks_replace:
                def block_wrap(args, block=block):
                    return {"img": block(args["img"], vec=args["vec"], pe=args["pe"], attn_mask=args.get("attn_mask"), transformer_options=args["transformer_options"])}
                output = blocks_replace[("single_block", index)]({"img": img, "vec": vec, "pe": pe, "attn_mask": attn_mask, "transformer_options": transformer_options}, {"original_block": block_wrap})
                img = output["img"]
            else:
                img = block(img, vec=vec, pe=pe, attn_mask=attn_mask, transformer_options=transformer_options)
            if control is not None and index < len(control.get("output", [])):
                addition = control["output"][index]
                if addition is not None:
                    img[:, txt.shape[1]:txt.shape[1] + addition.shape[1]] += addition
        img = img[:, txt.shape[1]:]
        _store_residuals(self, original_img, img, partitions, transformer_options)
    else:
        img = _restore_residuals(self, img, partitions)

    return self.final_layer(img, vec)


def _hunyuan_seacache_forward(
    self, img, img_ids, txt, txt_ids, txt_mask, timesteps, y=None, txt_byt5=None,
    clip_fea=None, guidance=None, guiding_frame_index=None, ref_latent=None,
    disable_time_r=False, control=None, transformer_options={},
):
    fallback = transformer_options.get("_seacache_original_forward_orig")
    if guiding_frame_index is not None or ref_latent is not None:
        return fallback(img, img_ids, txt, txt_ids, txt_mask, timesteps, y, txt_byt5, clip_fea, guidance, guiding_frame_index, ref_latent, disable_time_r, control, transformer_options)

    transformer_options = transformer_options.copy()
    patches_replace = transformer_options.get("patches_replace", {})
    initial_shape = list(img.shape)
    img = self.img_in(img)
    vec = self.time_in(timestep_embedding(timesteps, 256, time_factor=1.0).to(img.dtype))
    if self.time_r_in is not None and not disable_time_r:
        matched = torch.where(transformer_options["sigmas"][0] == transformer_options["sample_sigmas"])[0]
        if len(matched) > 0:
            next_timestep = transformer_options["sample_sigmas"][matched[0] + 1].unsqueeze(0).to(device=timesteps.device, dtype=timesteps.dtype)
            vec_r = self.time_r_in(timestep_embedding(next_timestep, 256, time_factor=1000.0).to(img.dtype))
            vec = (vec + vec_r) if self.params.meanflow_sum else (vec + vec_r) / 2
    if self.vector_in is not None:
        vec = vec + self.vector_in(y[:, :self.params.vec_in_dim])
    if self.params.guidance_embed and guidance is not None:
        vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
    if txt_mask is not None and not torch.is_floating_point(txt_mask):
        txt_mask = (txt_mask - 1).to(img.dtype) * torch.finfo(img.dtype).max
    txt = self.txt_in(txt, timesteps, txt_mask, transformer_options=transformer_options)
    if self.cond_type_embedding is not None:
        self.cond_type_embedding.to(txt.device)
        txt = txt + self.cond_type_embedding(torch.zeros_like(txt[:, :, 0], dtype=torch.long)).to(txt.dtype)
    if self.byt5_in is not None and txt_byt5 is not None:
        txt_byt5 = self.byt5_in(txt_byt5)
        if self.cond_type_embedding is not None:
            txt_byt5 = txt_byt5 + self.cond_type_embedding(torch.ones_like(txt_byt5[:, :, 0], dtype=torch.long)).to(txt_byt5.dtype)
            txt = torch.cat((txt_byt5, txt), dim=1)
        else:
            txt = torch.cat((txt, txt_byt5), dim=1)
        extra_ids = torch.zeros((txt_ids.shape[0], txt_byt5.shape[1], txt_ids.shape[-1]), device=txt_ids.device, dtype=txt_ids.dtype)
        txt_ids = torch.cat((txt_ids, extra_ids), dim=1)
    if clip_fea is not None:
        vision = self.vision_in(clip_fea)
        if self.cond_type_embedding is not None:
            vision = vision + self.cond_type_embedding(2 * torch.ones_like(vision[:, :, 0], dtype=torch.long)).to(vision.dtype)
        txt = torch.cat((vision.to(txt.dtype), txt), dim=1)
        extra_ids = torch.zeros((txt_ids.shape[0], vision.shape[1], txt_ids.shape[-1]), device=txt_ids.device, dtype=txt_ids.dtype)
        txt_ids = torch.cat((txt_ids, extra_ids), dim=1)

    pe = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))
    img_len = img.shape[1]
    if txt_mask is not None:
        attn_mask = torch.zeros((1, 1, img_len + txt.shape[1]), dtype=img.dtype, device=img.device)
        attn_mask[:, 0, :txt.shape[1]] = txt_mask
    else:
        attn_mask = None

    grid = tuple(size // patch for size, patch in zip(initial_shape[-len(self.patch_size):], self.patch_size))
    mod1, _ = self.double_blocks[0].img_mod(vec)
    monitor = apply_mod(self.double_blocks[0].img_norm1(img), 1 + mod1.scale, mod1.shift)
    monitor = _filter_tokens(monitor, grid, transformer_options, power=3.0)
    should_run, partitions = _cache_decision(self, monitor, transformer_options)
    blocks_replace = patches_replace.get("dit", {})
    if should_run:
        original_img = img.clone()
        transformer_options["total_blocks"] = len(self.double_blocks)
        transformer_options["block_type"] = "double"
        for index, block in enumerate(self.double_blocks):
            transformer_options["block_index"] = index
            if ("double_block", index) in blocks_replace:
                def block_wrap(args, block=block):
                    image, text = block(img=args["img"], txt=args["txt"], vec=args["vec"], pe=args["pe"], attn_mask=args["attention_mask"], transformer_options=args["transformer_options"])
                    return {"img": image, "txt": text}
                output = blocks_replace[("double_block", index)]({"img": img, "txt": txt, "vec": vec, "pe": pe, "attention_mask": attn_mask, "transformer_options": transformer_options}, {"original_block": block_wrap})
                img, txt = output["img"], output["txt"]
            else:
                img, txt = block(img=img, txt=txt, vec=vec, pe=pe, attn_mask=attn_mask, transformer_options=transformer_options)
            if control is not None and index < len(control.get("input", [])):
                addition = control["input"][index]
                if addition is not None:
                    img += addition
        img = torch.cat((txt, img), dim=1)
        transformer_options["total_blocks"] = len(self.single_blocks)
        transformer_options["block_type"] = "single"
        transformer_options["img_slice"] = [txt.shape[1], img.shape[1]]
        for index, block in enumerate(self.single_blocks):
            transformer_options["block_index"] = index
            if ("single_block", index) in blocks_replace:
                def block_wrap(args, block=block):
                    return {"img": block(args["img"], vec=args["vec"], pe=args["pe"], attn_mask=args["attention_mask"], transformer_options=args["transformer_options"])}
                output = blocks_replace[("single_block", index)]({"img": img, "vec": vec, "pe": pe, "attention_mask": attn_mask, "transformer_options": transformer_options}, {"original_block": block_wrap})
                img = output["img"]
            else:
                img = block(img, vec=vec, pe=pe, attn_mask=attn_mask, transformer_options=transformer_options)
            if control is not None and index < len(control.get("output", [])):
                addition = control["output"][index]
                if addition is not None:
                    img[:, txt.shape[1]:txt.shape[1] + img_len] += addition
        img = img[:, txt.shape[1]:txt.shape[1] + img_len]
        _store_residuals(self, original_img, img, partitions, transformer_options)
    else:
        img = _restore_residuals(self, img, partitions)

    img = self.final_layer(img, vec)
    shape = [size // patch for size, patch in zip(initial_shape[-len(self.patch_size):], self.patch_size)]
    img = img.reshape([img.shape[0]] + shape + [self.out_channels] + list(self.patch_size))
    if img.ndim == 8:
        return img.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(initial_shape[0], self.out_channels, initial_shape[2], initial_shape[3], initial_shape[4])
    return img.permute(0, 3, 1, 4, 2, 5).reshape(initial_shape[0], self.out_channels, initial_shape[2], initial_shape[3])


def _wan_seacache_forward(self, x, t, context, clip_fea=None, freqs=None, transformer_options={}, **kwargs):
    transformer_options = transformer_options.copy()
    patches_replace = transformer_options.get("patches_replace", {})
    patches = transformer_options.get("patches", {})
    x_input = x
    x = self.patch_embedding(x.float()).to(x.dtype)
    grid_sizes = x.shape[2:]
    transformer_options["grid_sizes"] = grid_sizes
    x = x.flatten(2).transpose(1, 2)
    e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).to(dtype=x.dtype)).reshape(t.shape[0], -1, self.dim)
    e0 = self.time_projection(e).unflatten(2, (6, self.dim))
    full_ref = None
    img_offset = 0
    if self.ref_conv is not None:
        full_ref = kwargs.get("reference_latent")
        if full_ref is not None:
            full_ref = self.ref_conv(full_ref).flatten(2).transpose(1, 2)
            x = torch.cat((full_ref, x), dim=1)
            img_offset = full_ref.shape[1]
    context_latents = kwargs.get("context_latents")
    main_len = x.shape[1]
    if context_latents is not None:
        for latent in context_latents:
            encoded = self.patch_embedding(latent.float().to(x.device)).to(x.dtype).flatten(2).transpose(1, 2)
            x = torch.cat((x, encoded), dim=1)
    context = self.text_embedding(context)
    context_img_len = None
    if clip_fea is not None:
        if self.img_emb is not None:
            context = torch.cat((self.img_emb(clip_fea), context), dim=1)
        context_img_len = clip_fea.shape[-2]

    modulation = (self.blocks[0].modulation.to(device=x.device, dtype=x.dtype).unsqueeze(0) + e0).unbind(2)
    monitor = torch.addcmul(repeat_e(modulation[0], x), self.blocks[0].norm1(x), 1 + repeat_e(modulation[1], x))
    monitor = _filter_tokens(monitor, tuple(int(v) for v in grid_sizes), transformer_options, power=3.0)
    should_run, partitions = _cache_decision(self, monitor, transformer_options)
    blocks_replace = patches_replace.get("dit", {})
    if should_run:
        original_x = x.clone()
        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "double"
        for index, block in enumerate(self.blocks):
            transformer_options["block_index"] = index
            if ("double_block", index) in blocks_replace:
                def block_wrap(args, block=block):
                    return {"img": block(args["img"], context=args["txt"], e=args["vec"], freqs=args["pe"], context_img_len=context_img_len, transformer_options=args["transformer_options"])}
                output = blocks_replace[("double_block", index)]({"img": x, "txt": context, "vec": e0, "pe": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})
                x = output["img"]
            else:
                x = block(x, e=e0, freqs=freqs, context=context, context_img_len=context_img_len, transformer_options=transformer_options)
            if "double_block" in patches:
                for block_patch in patches["double_block"]:
                    x = block_patch({"img": x, "x": x_input, "vec": e, "block_index": index, "img_offset": img_offset, "transformer_options": transformer_options})["img"]
        _store_residuals(self, original_x, x, partitions, transformer_options)
    else:
        x = _restore_residuals(self, x, partitions)
    x = self.head(x, e)
    if context_latents is not None:
        x = x[:, :main_len]
    if full_ref is not None:
        x = x[:, full_ref.shape[1]:]
    return self.unpatchify(x, grid_sizes)


class _H3SeaCacheHit(Exception):
    """Internal signal used to skip the remaining H3 DiT blocks."""

    def __init__(self, hidden, t_emb, audio_segment, video_segment):
        super().__init__()
        self.hidden = hidden
        self.t_emb = t_emb
        self.audio_segment = audio_segment
        self.video_segment = video_segment


class _H3SeaCacheRuntime:
    """Per-sampling-run state for the MiniMax H3 SEA cache.

    H3 jointly denoises audio and video in one packed token stream.  The video
    change signal uses the SEA 3-D filter; audio is included as an unfiltered
    companion signal so a stable video cannot incorrectly reuse a changing
    audio trajectory.
    """

    def __init__(self, threshold, start_percent, end_percent, cache_device, metric_stride):
        self.threshold = threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.cache_device = cache_device
        self.metric_stride = metric_stride
        self.start_sigma = float("inf")
        self.end_sigma = 0.0
        self.streams = {}
        self.current_grid = None
        self.current = None
        self.total_forwards = 0
        self.cache_hits = 0
        self.total_blocks = 0
        self.model = None

    def clone(self):
        clone = _H3SeaCacheRuntime(self.threshold, self.start_percent, self.end_percent, self.cache_device, self.metric_stride)
        clone.total_blocks = self.total_blocks
        clone.model = self.model
        return clone

    def prepare(self, model_sampling):
        self.start_sigma = float(model_sampling.percent_to_sigma(self.start_percent))
        self.end_sigma = float(model_sampling.percent_to_sigma(self.end_percent))
        return self

    @staticmethod
    def _stream_key(transformer_options):
        uuids = transformer_options.get("uuids")
        return tuple(str(value) for value in uuids) if uuids else ("default",)

    @staticmethod
    def _sigma(transformer_options):
        sigma = transformer_options.get("sigmas")
        if sigma is None:
            return None
        if isinstance(sigma, torch.Tensor):
            return float(sigma.flatten()[0])
        if isinstance(sigma, (tuple, list)):
            return float(sigma[0])
        return float(sigma)

    @staticmethod
    def _target_ranges(x, mod_segments):
        if len(mod_segments) < 2:
            raise RuntimeError("SeaCache: MiniMax H3 packed sequence has no target audio/video segments.")
        audio_start, audio_end = int(mod_segments[-2][0]), int(mod_segments[-2][1])
        video_start, video_end = int(mod_segments[-1][0]), int(mod_segments[-1][1])
        if audio_start >= audio_end or audio_end != video_start or video_end != x.shape[0]:
            raise RuntimeError("SeaCache: unsupported MiniMax H3 packed sequence layout.")
        return (audio_start, audio_end), (video_start, video_end)

    def _copy(self, tensor):
        device = "cpu" if self.cache_device == "cpu" else tensor.device
        return tensor.detach().to(device=device, copy=True).contiguous()

    def _eligible(self, sigma):
        return sigma is not None and self.end_sigma < sigma <= self.start_sigma

    def _clear_stream(self, stream):
        stream["previous_video"] = None
        stream["previous_audio"] = None
        stream["video_tail"] = None
        stream["audio_tail"] = None
        stream["video_accumulated"] = 0.0
        stream["audio_accumulated"] = 0.0

    def _video_monitor(self, tokens, grid, a, b):
        temporal, height, width = grid
        if temporal * height * width != tokens.shape[0]:
            return tokens[::self.metric_stride, ::self.metric_stride].float()
        # FFTing H3's full 5k-channel representation at 720p is needlessly
        # expensive.  Spatially subsampling only the cache metric preserves the
        # SEA schedule while keeping its transient FFT buffer bounded.
        stride = self.metric_stride
        sampled = tokens.reshape(temporal, height, width, tokens.shape[-1])[:, ::stride, ::stride]
        return _sea_filter(sampled, a, b, (0, 1, 2), power=3.0).detach()

    def begin(self, x, t_emb, mod_segments, transformer_options):
        audio_range, video_range = self._target_ranges(x, mod_segments)
        key = self._stream_key(transformer_options)
        sigma = self._sigma(transformer_options)
        metadata = (tuple(x.shape), x.dtype, x.device, audio_range, video_range, self.current_grid)
        stream = self.streams.setdefault(key, {})
        if stream.get("metadata") != metadata or (stream.get("last_sigma") is not None and sigma is not None and sigma > stream["last_sigma"]):
            stream.clear()
            stream["metadata"] = metadata
            self._clear_stream(stream)
        stream["last_sigma"] = sigma
        if not self._eligible(sigma):
            self._clear_stream(stream)
            self.current = {"stream": stream, "should_skip": False, "update_cache": False}
            self.total_forwards += 1
            return

        first_block = self.model.blocks[0]
        shift, scale, _, _, _, _ = first_block.adaln_proj(t_emb)
        modulated = first_block.norm1(x).clone()
        for start, end, row in mod_segments:
            modulated[start:end].mul_(1.0 + scale[row].to(modulated.dtype)).add_(shift[row].to(modulated.dtype))

        sigma_normalized = max(1e-6, min(1.0 - 1e-6, float(sigma) / 1000.0))
        a, b = 1.0 - sigma_normalized, sigma_normalized
        video_monitor = self._video_monitor(modulated[video_range[0]:video_range[1]], self.current_grid, a, b)
        audio_monitor = modulated[audio_range[0]:audio_range[1]][::self.metric_stride, ::self.metric_stride].float()
        video_monitor, audio_monitor = self._copy(video_monitor), self._copy(audio_monitor)

        can_compare = all(stream.get(name) is not None for name in ("previous_video", "previous_audio", "video_tail", "audio_tail"))
        should_skip = False
        video_score = audio_score = None
        if can_compare:
            video_score = _relative_l1(video_monitor, stream["previous_video"])
            audio_score = _relative_l1(audio_monitor, stream["previous_audio"])
            stream["video_accumulated"] += video_score
            stream["audio_accumulated"] += audio_score
            should_skip = max(stream["video_accumulated"], stream["audio_accumulated"]) < self.threshold
            if not should_skip:
                stream["video_accumulated"] = 0.0
                stream["audio_accumulated"] = 0.0
        else:
            stream["video_accumulated"] = 0.0
            stream["audio_accumulated"] = 0.0
        stream["previous_video"] = video_monitor
        stream["previous_audio"] = audio_monitor
        if not should_skip:
            stream["video_tail"] = None
            stream["audio_tail"] = None
            stream["audio_anchor"] = self._copy(x[audio_range[0]:audio_range[1]])
            stream["video_anchor"] = self._copy(x[video_range[0]:video_range[1]])
        self.current = {
            "stream": stream,
            "audio_range": audio_range,
            "video_range": video_range,
            "should_skip": should_skip,
            "update_cache": True,
            "video_score": video_score,
            "audio_score": audio_score,
        }
        self.total_forwards += 1

    def apply_tail(self, x):
        current = self.current
        stream = current["stream"]
        audio_start, audio_end = current["audio_range"]
        video_start, video_end = current["video_range"]
        x[audio_start:audio_end].add_(stream["audio_tail"].to(device=x.device, dtype=x.dtype))
        x[video_start:video_end].add_(stream["video_tail"].to(device=x.device, dtype=x.dtype))
        self.cache_hits += 1

    def finish(self, x):
        current = self.current
        if current is None:
            return
        if current.get("update_cache"):
            stream = current["stream"]
            audio_start, audio_end = current["audio_range"]
            video_start, video_end = current["video_range"]
            audio_tail = self._copy(x[audio_start:audio_end])
            video_tail = self._copy(x[video_start:video_end])
            audio_tail.sub_(stream["audio_anchor"])
            video_tail.sub_(stream["video_anchor"])
            stream["audio_tail"] = audio_tail
            stream["video_tail"] = video_tail
        self.current = None

    def reset(self):
        self.current = None
        self.streams.clear()


def _h3_cleanup_prefetch(model):
    """Drop queued H3 blocks after a cache hit, matching ComfyUI's prefetch API."""
    queues = getattr(comfy.model_prefetch, "PREFETCH_QUEUES", ())
    block_ids = {id(block) for block in model.blocks}
    for queue in reversed(queues):
        if not any(id(entry[1][0] if isinstance(entry, tuple) else entry) in block_ids for entry in queue if entry is not None):
            continue
        for entry in queue:
            if not isinstance(entry, tuple):
                continue
            module, comfy_modules = entry[1]
            if comfy_modules is not None:
                try:
                    comfy.model_prefetch.cleanup_prefetched_modules(module, comfy_modules)
                except TypeError:  # Older prefetch API
                    comfy.model_prefetch.cleanup_prefetched_modules(comfy_modules)
        queue[:] = [None]
        return


class _H3SeaBlockPatch:
    def __init__(self, block_index):
        self.block_index = block_index

    def __call__(self, args, extra_options):
        cache = args["transformer_options"].get(_H3_CACHE_KEY)
        if not isinstance(cache, _H3SeaCacheRuntime):
            raise RuntimeError("SeaCache: missing MiniMax H3 runtime state.")
        if self.block_index == 0:
            cache.begin(args["img"], args["t_emb"], args["mod_segments"], args["transformer_options"])
            if cache.current["should_skip"]:
                cache.apply_tail(args["img"])
                audio_start, audio_end = cache.current["audio_range"]
                video_start, video_end = cache.current["video_range"]
                audio_row = args["mod_segments"][-2][2] // 3
                video_row = args["mod_segments"][-1][2] // 3
                raise _H3SeaCacheHit(args["img"], args["t_emb"], (audio_start, audio_end, audio_row), (video_start, video_end, video_row))
            return extra_options["original_block"](args)
        output = extra_options["original_block"](args)
        if self.block_index == cache.total_blocks - 1:
            cache.finish(output["img"])
        return output


def _h3_outer_sample_wrapper(executor, *args, **kwargs):
    guider = executor.class_obj
    original_options = guider.model_options
    runtime = None
    try:
        prototype = original_options["transformer_options"][_H3_CACHE_KEY]
        guider.model_options = comfy.model_patcher.create_model_options_clone(original_options)
        runtime = prototype.clone().prepare(guider.model_patcher.model.model_sampling)
        guider.model_options["transformer_options"][_H3_CACHE_KEY] = runtime
        return executor(*args, **kwargs)
    finally:
        if runtime is not None:
            logging.info("SeaCache MiniMax H3 - reused %d/%d forwards", runtime.cache_hits, runtime.total_forwards)
            runtime.reset()
        guider.model_options = original_options


def _h3_diffusion_wrapper(executor, *args, **kwargs):
    try:
        x, timestep, _, transformer_options = args[:4]
        cache = transformer_options.get(_H3_CACHE_KEY)
        if isinstance(cache, _H3SeaCacheRuntime):
            cache.model = executor.class_obj
            video = x[0]
            cache.current_grid = tuple((video.shape[index + 2] + cache_model_patch - 1) // cache_model_patch for index, cache_model_patch in enumerate(executor.class_obj.patch_size))
        return executor(*args, **kwargs)
    except _H3SeaCacheHit as hit:
        model = executor.class_obj
        _h3_cleanup_prefetch(model)
        video_x, audio_x = args[0][0], args[0][1]
        original_t, original_h, original_w = video_x.shape[2:]
        padded = comfy.ldm.common_dit.pad_to_patch_size(video_x, model.patch_size)
        latent_t, latent_h, latent_w = padded.shape[2:]
        video_rows, audio_rows = model.final_layer(hit.hidden, hit.t_emb, hit.video_segment, hit.audio_segment)
        video_out = unpatchify_video(video_rows, latent_t, latent_h // model.patch_size[1], latent_w // model.patch_size[2], model.latents_dim, model.patch_size)
        video_out = video_out[:, :, :original_t, :original_h, :original_w]
        audio_out = unpack_audio(audio_rows)
        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]


def _apply_h3_seacache(model, threshold, start_percent, end_percent, cache_device, metric_stride):
    if MiniMaxH3Model is None:
        raise ValueError("SeaCache: this ComfyUI build predates native MiniMax H3 support.")
    patched_model = model.clone()
    diffusion_model = patched_model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise ValueError("SeaCache: MiniMax H3 support requires ComfyUI's native MiniMaxH3Model.")
    if len(diffusion_model.blocks) < 2:
        raise ValueError("SeaCache: MiniMax H3 requires at least two DiT blocks.")
    transformer_options = patched_model.model_options.setdefault("transformer_options", {})
    if "easycache" in transformer_options:
        raise ValueError("SeaCache: MiniMax H3 cannot be combined with EasyCache or LazyCache.")
    occupied = transformer_options.get("patches_replace", {}).get("dit", {})
    for index in (0, len(diffusion_model.blocks) - 1):
        if ("double_block", index) in occupied:
            raise ValueError("SeaCache: MiniMax H3's first/last DiT block is already patched.")
    runtime = _H3SeaCacheRuntime(threshold, start_percent, end_percent, cache_device, metric_stride)
    runtime.total_blocks = len(diffusion_model.blocks)
    runtime.model = diffusion_model
    transformer_options[_H3_CACHE_KEY] = runtime
    patched_model.set_model_patch_replace(_H3SeaBlockPatch(0), "dit", "double_block", 0)
    patched_model.set_model_patch_replace(_H3SeaBlockPatch(len(diffusion_model.blocks) - 1), "dit", "double_block", len(diffusion_model.blocks) - 1)
    patched_model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _H3_WRAPPER_KEY, _h3_outer_sample_wrapper)
    patched_model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _H3_WRAPPER_KEY, _h3_diffusion_wrapper)
    return (patched_model,)


def _model_kind(diffusion_model) -> str | None:
    name = diffusion_model.__class__.__name__.lower()
    module = diffusion_model.__class__.__module__.lower()
    if "hunyuan_video" in module or "hunyuanvideo" in name:
        return "hunyuan_video"
    if name == "flux" or ".flux." in module:
        return "flux"
    if name == "wanmodel" or (".wan." in module and "wanmodel" in name):
        return "wan2.1"
    if name == "minimaxh3model" or ".minimax." in module:
        return "minimax_h3"
    return None


def _sigma_parameters(timestep: torch.Tensor, sample_sigmas) -> tuple[float, float]:
    """Map ComfyUI's current flow sigma to SeaCache's a_t=1-sigma, b_t=sigma."""
    sigma = float(timestep.flatten()[0].detach().float().cpu())
    if sample_sigmas is not None and len(sample_sigmas) > 1:
        values = sample_sigmas.detach().float().cpu()
        start, end = float(values[0]), float(values[-1])
        if abs(start - end) > 1e-12:
            sigma = (sigma - end) / (start - end)
    elif abs(sigma) > 1.0:
        sigma /= 1000.0
    sigma = max(1e-6, min(1.0 - 1e-6, sigma))
    return 1.0 - sigma, sigma


class SeaCache:
    """Add SeaCache to a native ComfyUI diffusion model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Connect after Load Diffusion Model and any LoRA/model patches."}),
                "model_type": (["auto", "flux", "hunyuan_video", "wan2.1", "minimax_h3"], {"default": "auto", "tooltip": "SeaCache supports the upstream FLUX/HunyuanVideo/Wan2.1 architectures plus native MiniMax H3."}),
                "rel_l1_thresh": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 3.0, "step": 0.01, "tooltip": "Higher values reuse more steps and trade more quality for speed. 0 disables SeaCache."}),
                "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "cache_device": (["cuda", "cpu"], {"default": "cuda", "tooltip": "CPU saves VRAM but makes the SEA FFT and cache transfers slower."}),
                "h3_metric_stride": ("INT", {"default": 4, "min": 1, "max": 16, "step": 1, "tooltip": "MiniMax H3 only: spatial stride for the SEA metric. Higher values avoid large FFT buffers at high resolutions."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "SeaCache"
    TITLE = "SeaCache"

    def apply(self, model, model_type: str, rel_l1_thresh: float, start_percent: float, end_percent: float, cache_device: str, h3_metric_stride: int = 4):
        if rel_l1_thresh == 0:
            return (model,)
        if start_percent > end_percent:
            raise ValueError("SeaCache: start_percent must be less than or equal to end_percent.")

        patched_model = model.clone()
        diffusion_model = patched_model.get_model_object("diffusion_model")
        detected = _model_kind(diffusion_model)
        kind = detected if model_type == "auto" else model_type
        if kind is None:
            raise ValueError(f"SeaCache: unable to identify {diffusion_model.__class__.__module__}.{diffusion_model.__class__.__name__}. Select a supported native model type explicitly.")
        if model_type != "auto" and detected is not None and detected != model_type:
            raise ValueError(f"SeaCache: selected {model_type}, but the loaded model is {detected}.")
        if kind == "minimax_h3":
            return _apply_h3_seacache(model, rel_l1_thresh, start_percent, end_percent, cache_device, h3_metric_stride)
        if not hasattr(diffusion_model, "forward_orig"):
            raise ValueError("SeaCache requires a current native ComfyUI FLUX, HunyuanVideo, or Wan2.1 model.")

        forward = {"flux": _flux_seacache_forward, "hunyuan_video": _hunyuan_seacache_forward, "wan2.1": _wan_seacache_forward}[kind]
        original_forward_orig = diffusion_model.forward_orig
        cache_torch_device = model_management.get_torch_device() if cache_device == "cuda" else torch.device("cpu")
        if "transformer_options" not in patched_model.model_options:
            patched_model.model_options["transformer_options"] = {}
        patched_model.model_options["transformer_options"]["seacache"] = {"model_type": kind, "threshold": rel_l1_thresh}

        def unet_wrapper(model_function, kwargs):
            input_tensor = kwargs["input"]
            timestep = kwargs["timestep"]
            conditioning = dict(kwargs["c"])
            transformer_options = dict(conditioning.get("transformer_options", {}))
            sample_sigmas = transformer_options.get("sample_sigmas")
            current_index = 0
            if sample_sigmas is not None and len(sample_sigmas) > 1:
                matches = (sample_sigmas == timestep.flatten()[0]).nonzero()
                if len(matches) > 0:
                    current_index = int(matches.flatten()[0])
                else:
                    for index in range(len(sample_sigmas) - 1):
                        if (sample_sigmas[index] - timestep.flatten()[0]) * (sample_sigmas[index + 1] - timestep.flatten()[0]) <= 0:
                            current_index = index
                            break
                current_percent = current_index / (len(sample_sigmas) - 1)
            else:
                current_percent = 0.0
            if current_index == 0:
                _reset_state(diffusion_model)
            a, b = _sigma_parameters(timestep, sample_sigmas)
            transformer_options.update({
                "_seacache_enabled": start_percent <= current_percent <= end_percent,
                "_seacache_threshold": rel_l1_thresh,
                "_seacache_device": cache_torch_device,
                "_seacache_a": a,
                "_seacache_b": b,
                "_seacache_original_forward_orig": original_forward_orig,
            })
            conditioning["transformer_options"] = transformer_options
            with patch.multiple(diffusion_model, forward_orig=forward.__get__(diffusion_model, diffusion_model.__class__)):
                return model_function(input_tensor, timestep, **conditioning)

        patched_model.set_model_unet_function_wrapper(unet_wrapper)
        return (patched_model,)


NODE_CLASS_MAPPINGS = {"SeaCache": SeaCache}
NODE_DISPLAY_NAME_MAPPINGS = {"SeaCache": "SeaCache"}
