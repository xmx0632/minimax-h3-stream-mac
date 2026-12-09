"""Guarded end-to-end T2V runner assembled from the streamed MLX stages.

This code path is complete enough to begin real-weight validation, but remains
explicitly experimental until the gates in ``VALIDATION.md`` pass on the target
16 GB machine. It never silently falls back to loading a complete model.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

import numpy as np

from .config import H3Request
from .manifest import get_artifact
from .mlx_dit_shell import streamed_dit_lease
from .mlx_store import clear_mlx_cache, mlx_memory
from .mlx_text_stream import TextConfig, encode_token_ids, tokenize_prompt
from .mlx_vae_stage import decode_audio_rows, decode_video_rows
from .run_state import RunState, load_state, save_state
from .storage import artifact_path, sha256_file


GIB = 1024**3
MODEL_FILENAMES = {
    "transformer": "h3_transformer_mlx_q4",
    "text_encoder": "qwen3vl_32b_h3_mlx_q4",
    "video_vae": "h3_video_vae_mlx",
    "audio_vae": "h3_audio_vae_mlx",
    "tokenizer": "tokenizer",
}


class ModelSetError(RuntimeError):
    pass


class ExperimentalConsentError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class GenerationSummary:
    output_path: Path
    run_dir: Path
    duration_seconds: float
    steps: int
    wall_seconds: float
    audio: bool


def resolve_model_paths(model_dir: str | Path, *, audio: bool) -> dict[str, Path]:
    root = Path(model_dir)
    keys = ("transformer", "text_encoder", "video_vae", "tokenizer") + (("audio_vae",) if audio else ())
    return {key: artifact_path(root, get_artifact(MODEL_FILENAMES[key])) for key in keys}


def verify_model_paths(
    model_dir: str | Path,
    *,
    audio: bool,
    verify_sha256: bool = False,
) -> dict[str, Path]:
    paths = resolve_model_paths(model_dir, audio=audio)
    failures: list[str] = []
    for key, path in paths.items():
        artifact = get_artifact(MODEL_FILENAMES[key])
        if not path.is_file():
            failures.append(f"{key}: missing {path}")
            continue
        size = path.stat().st_size
        if size != artifact.size:
            failures.append(f"{key}: size {size:,}, expected {artifact.size:,}")
            continue
        if verify_sha256:
            digest = sha256_file(path)
            if digest != artifact.sha256:
                failures.append(f"{key}: SHA-256 mismatch")
    if failures:
        raise ModelSetError("model set is incomplete or invalid:\n  " + "\n  ".join(failures))
    return paths


def _atomic_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _prompt_digest(request: H3Request) -> str:
    payload = json.dumps(request.as_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_or_encode_text(
    paths: dict[str, Path],
    request: H3Request,
    run_dir: Path,
    progress,
    *,
    memory_limit_bytes: int,
) -> object:
    import mlx.core as mx
    from .mlx_store import MLXTensorStore

    cache = run_dir / "text_condition.npz"
    digest = _prompt_digest(request)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["request_sha256"].item()) == digest:
                hidden = mx.array(data["hidden"].astype(np.float32)).astype(mx.bfloat16)
                mx.eval(hidden)
                return hidden

    token_ids = tokenize_prompt(paths["tokenizer"], request.prompt)
    if len(token_ids) > request.text_tokens_budget:
        raise ValueError(
            f"prompt has {len(token_ids)} tokens, over configured budget {request.text_tokens_budget}; "
            "shorten it, raise --text-tokens, or pass --text-tokens auto"
        )
    hidden = encode_token_ids(
        MLXTensorStore(paths["text_encoder"]),
        token_ids,
        cfg=TextConfig(),
        progress=progress,
        memory_limit_bytes=memory_limit_bytes,
    )
    mx.eval(hidden)
    _atomic_npz(
        cache,
        request_sha256=np.array(digest),
        token_ids=np.array(token_ids, dtype=np.int32),
        hidden=np.array(hidden.astype(mx.float32)),
    )
    return hidden


def _vision_tower_path(model_dir: str | Path) -> Path:
    path = Path(model_dir) / "vision_tower.safetensors"
    if not path.is_file():
        raise ModelSetError(
            "keyframe/reference conditioning needs the Qwen3-VL vision tower at "
            f"{path}; produce it read-only from the serving ComfyUI checkpoint with "
            "scripts/extract_vision_tower.py"
        )
    return path


def _load_or_encode_text_i2v(
    paths: dict[str, Path],
    request: H3Request,
    run_dir: Path,
    progress,
    *,
    memory_limit_bytes: int,
    vision_tower_path: Path,
):
    """The FL2VA text phase: vision tower + M-RoPE + deepstack through the streamed encoder.

    Returns ``(hidden, token_tags)``; the cache key folds in every keyframe image's bytes so a
    swapped image at the same path cannot reuse a stale conditioning.
    """
    import mlx.core as mx
    from PIL import Image

    from .mlx_store import MLXTensorStore
    from .mlx_vision_stream import MERGE_SIZE, PATCH_SIZE, encode_vision_request, smart_resize

    image_paths = request.keyframe_images
    digest = hashlib.sha256(_prompt_digest(request).encode("utf-8"))
    for image_path in image_paths:
        with open(image_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
    digest = digest.hexdigest()

    cache = run_dir / "text_condition_i2v.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["request_sha256"].item()) == digest:
                hidden = mx.array(data["hidden"].astype(np.float32)).astype(mx.bfloat16)
                tags = np.array(data["token_tags"])
                mx.eval(hidden)
                return hidden, tags

    images = []
    for image_path in image_paths:
        with Image.open(image_path) as handle:
            images.append(handle.convert("RGB"))

    vision_tokens = 0
    for image in images:
        h_bar, w_bar = smart_resize(image.height, image.width)
        # merged pads plus the flanking start/end tokens
        vision_tokens += (h_bar // (PATCH_SIZE * MERGE_SIZE)) * (w_bar // (PATCH_SIZE * MERGE_SIZE)) + 3
    label_and_prompt = sum(
        len(tokenize_prompt(paths["tokenizer"], f"<Picture {index + 1}>: "))
        for index in range(len(images))
    ) + len(tokenize_prompt(paths["tokenizer"], request.prompt))
    if vision_tokens + label_and_prompt > request.text_tokens_budget:
        raise ValueError(
            f"keyframe request needs {vision_tokens + label_and_prompt} text-encoder tokens "
            f"(vision blocks {vision_tokens}), over configured budget {request.text_tokens_budget}; "
            "raise --text-tokens or pass --text-tokens auto"
        )
    hidden, tags = encode_vision_request(
        MLXTensorStore(paths["text_encoder"]),
        vision_tower_path,
        paths["tokenizer"],
        request.prompt,
        images,
        cfg=TextConfig(),
        progress=progress,
        memory_limit_bytes=memory_limit_bytes,
    )
    mx.eval(hidden)
    _atomic_npz(
        cache,
        request_sha256=np.array(digest),
        hidden=np.array(hidden.astype(mx.float32)),
        token_tags=np.array(tags, dtype=np.int64),
    )
    return hidden, tags


def _load_or_encode_text_refs(
    paths: dict[str, Path],
    request: H3Request,
    run_dir: Path,
    progress,
    *,
    memory_limit_bytes: int,
    vision_tower_path: Path,
):
    """The Ref2VA text phase: reference images through the vision tower, no anchor rows.

    Same streamed encoder path as FL2VA (vision blocks + M-RoPE + deepstack), but the request
    carries no keyframes: the references only shape the conditioning, so the packed sequence
    stays text + audio + video and nothing is pinned in the denoise loop. The cache key folds
    in every reference image's bytes.
    """
    import mlx.core as mx
    from PIL import Image

    from .mlx_store import MLXTensorStore
    from .mlx_vision_stream import MERGE_SIZE, PATCH_SIZE, encode_vision_request, smart_resize

    image_paths = request.reference_images
    digest = hashlib.sha256(_prompt_digest(request).encode("utf-8"))
    for media_path in (*image_paths, *request.reference_audios):
        with open(media_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
    digest = digest.hexdigest()

    cache = run_dir / "text_condition_refs.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["request_sha256"].item()) == digest:
                hidden = mx.array(data["hidden"].astype(np.float32)).astype(mx.bfloat16)
                tags = np.array(data["token_tags"])
                mx.eval(hidden)
                return hidden, tags

    images = []
    for image_path in image_paths:
        with Image.open(image_path) as handle:
            images.append(handle.convert("RGB"))

    vision_tokens = 0
    for image in images:
        h_bar, w_bar = smart_resize(image.height, image.width)
        # merged pads plus the flanking start/end tokens
        vision_tokens += (h_bar // (PATCH_SIZE * MERGE_SIZE)) * (w_bar // (PATCH_SIZE * MERGE_SIZE)) + 3
    label_and_prompt = sum(
        len(tokenize_prompt(paths["tokenizer"], f"<Picture {index + 1}>: "))
        for index in range(len(images))
    ) + len(tokenize_prompt(paths["tokenizer"], request.prompt))
    if vision_tokens + label_and_prompt > request.text_tokens_budget:
        raise ValueError(
            f"reference-image request needs {vision_tokens + label_and_prompt} text-encoder tokens "
            f"(vision blocks {vision_tokens}), over configured budget {request.text_tokens_budget}; "
            "raise --text-tokens or pass --text-tokens auto"
        )
    hidden, tags = encode_vision_request(
        MLXTensorStore(paths["text_encoder"]),
        vision_tower_path,
        paths["tokenizer"],
        request.prompt,
        images,
        audio_count=len(request.reference_audios),
        cfg=TextConfig(),
        progress=progress,
        memory_limit_bytes=memory_limit_bytes,
    )
    mx.eval(hidden)
    _atomic_npz(
        cache,
        request_sha256=np.array(digest),
        hidden=np.array(hidden.astype(mx.float32)),
        token_tags=np.array(tags, dtype=np.int64),
    )
    return hidden, tags


def _build_timestep_plan(layout, video_timesteps, audio_timesteps):
    import mlx.core as mx
    from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG, build_row_timesteps

    per_step = []
    for t, at in zip(video_timesteps.tolist(), audio_timesteps.tolist()):
        distinct, inverse = build_row_timesteps(layout, float(t), float(at), max(float(t), KEYFRAME_NOISE_AUG), 1.0)
        per_step.append((np.array(distinct), np.array(inverse)))
    table = sorted({float(value) for distinct, _inverse in per_step for value in distinct})
    lookup = {value: index for index, value in enumerate(table)}
    plan = []
    for distinct, inverse in per_step:
        remap = np.array([lookup[float(value)] for value in distinct], dtype=np.int32)
        plan.append(mx.array(remap[inverse].astype(np.int32)))
    return mx.array(np.array(table, dtype=np.float32)), plan


def _build_schedulers(steps: int, request: H3Request | None = None):
    from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

    video = MiniMaxH3Scheduler(shift=12.0)
    audio = MiniMaxH3Scheduler(shift=3.0)
    if request is not None and request.schedule == "piflow":
        # pi-Flow (pi-H3 / pi-Flow v2): raw t from max_raw_t down to a final-step-scaled
        # end, each node pushed through the model's own shift for its stream. ComfyUI's
        # get_piflow_schedule computes the video sigmas; audio follows its shift at the
        # same raw nodes (ModelSamplingAV carries audio on the video grid).
        import numpy as np

        n = int(steps)
        end = (request.max_raw_t - request.min_raw_t) * request.final_step_size_scale / (
            n - 1 + request.final_step_size_scale
        ) + request.min_raw_t
        raw_t = np.linspace(request.max_raw_t, end, n, dtype=np.float32)

        def shifted(shift: float) -> list[float]:
            s = np.float32(shift)
            values = (s * raw_t) / (np.float32(1.0) + np.float32(shift - 1.0) * raw_t)
            return [float(v) for v in values.tolist()] + [0.0]

        video.set_timesteps(sigmas=shifted(12.0))
        audio.set_timesteps(sigmas=shifted(3.0))
    else:
        # N requested integration intervals need N+1 sigma endpoints.
        video.set_timesteps(steps + 1)
        audio.set_timesteps(steps + 1)
    if len(video.timesteps) != steps or len(audio.timesteps) != steps:
        raise RuntimeError("video/audio schedules did not preserve the requested step count")
    return video, audio


def _load_latest_latents(run_dir: Path, request: H3Request):
    import mlx.core as mx

    checkpoints = sorted(run_dir.glob("latents-step-*.npz"))
    if not checkpoints:
        return None
    path = checkpoints[-1]
    with np.load(path, allow_pickle=False) as data:
        if str(data["request_sha256"].item()) != _prompt_digest(request):
            raise ValueError(f"checkpoint request mismatch: {path}")
        step = int(data["completed_step"].item())
        video = mx.array(data["video_rows"].astype(np.float32))
        audio = mx.array(data["audio_rows"].astype(np.float32))
    mx.eval(video, audio)
    return step, video, audio


def _save_latents(run_dir: Path, request: H3Request, completed_step: int, video_rows, audio_rows) -> Path:
    import mlx.core as mx

    mx.eval(video_rows, audio_rows)
    path = run_dir / f"latents-step-{completed_step:04d}.npz"
    _atomic_npz(
        path,
        request_sha256=np.array(_prompt_digest(request)),
        completed_step=np.array(completed_step, dtype=np.int32),
        video_rows=np.array(video_rows.astype(mx.float32)),
        audio_rows=np.array(audio_rows.astype(mx.float32)),
    )
    return path


def generate_experimental(
    request: H3Request,
    *,
    model_dir: str | Path,
    run_dir: str | Path,
    output_path: str | Path,
    accept_experimental: bool,
    verify_sha256: bool = False,
    resume: bool = True,
    memory_limit_gib: float = 12.5,
    progress: Callable[[str], None] = print,
) -> GenerationSummary:
    if not accept_experimental:
        raise ExperimentalConsentError(
            "real generation is not yet validated on 16 GB; pass explicit experimental consent"
        )
    started = time.perf_counter()
    paths = verify_model_paths(model_dir, audio=request.decode_audio, verify_sha256=verify_sha256)
    run_dir = Path(run_dir)
    output_path = Path(output_path)
    run_dir.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from minimax_h3_mlx.config import DiTConfig
    from minimax_h3_mlx.media import save_mp4
    from minimax_h3_mlx.packing import (
        AUDIO_CHANNELS,
        build_packed_sequence,
        patchify_video_latents,
    )

    if request.transformer_path:
        override = Path(request.transformer_path)
        if not override.is_file():
            raise ModelSetError(f"transformer override missing: {override}")
        if request.lora:
            raise ModelSetError("the pi-H3 pruned checkpoint has its adapter merged offline; pass no --lora")
        paths["transformer"] = override
    from .mlx_store import MLXTensorStore

    transformer_index = MLXTensorStore(paths["transformer"]).index
    pruned = "adaln_t_table" in transformer_index
    if request.dwd_decode and "dwd_norm_out.linear.weight" not in transformer_index:
        raise ModelSetError("dwd_decode requested but the checkpoint carries no DWD head")

    cfg = DiTConfig(pruned_adaln=pruned)
    lora_adapters = None
    if request.lora:
        from .lora import audit_lora_adapters, load_lora_adapters, verify_lora_targets
        from .mlx_store import MLXTensorStore

        lora_path = Path(request.lora)
        if not lora_path.is_file():
            raise ModelSetError(f"LoRA adapter file missing: {lora_path}")
        lora_adapters = load_lora_adapters(lora_path, strength=request.lora_strength)
        verify_lora_targets(MLXTensorStore(paths["transformer"]).index, lora_adapters)
        lora_summary = audit_lora_adapters(lora_adapters, cfg)
        progress(
            f"LoRA 就绪：{lora_path.name}，{lora_summary['total']} 个模块"
            f"（strength {request.lora_strength}），目标与基座逐一核对通过"
        )

    limit = int(memory_limit_gib * GIB)
    mx.set_memory_limit(limit)
    mx.set_cache_limit(256 * 1024**2)

    video_scheduler, audio_scheduler = _build_schedulers(request.steps, request)
    actual_steps = len(video_scheduler.timesteps)

    state_path = run_dir / "state.json"
    request_payload = request.as_dict()
    if state_path.exists() and resume:
        state = load_state(state_path)
        if state.request != request_payload or state.total_steps != actual_steps:
            raise ValueError("existing run state belongs to a different request")
    else:
        state = RunState(
            run_id=run_dir.name,
            total_steps=actual_steps,
            request=request_payload,
        )
        save_state(state_path, state)

    def layer_progress(phase: str, done: int, total: int, active: int) -> None:
        progress(f"{phase}: {done}/{total}, MLX active {active / GIB:.2f} GiB")

    state.advance(phase="text")
    save_state(state_path, state)
    if request.keyframe_images:
        for image_path in request.keyframe_images:
            if not Path(image_path).is_file():
                raise ModelSetError(f"keyframe image missing: {image_path}")
        vision_tower_path = _vision_tower_path(model_dir)
        text_embeds, text_tags = _load_or_encode_text_i2v(
            paths,
            request,
            run_dir,
            layer_progress,
            memory_limit_bytes=limit,
            vision_tower_path=vision_tower_path,
        )
        keyframe_anchors = request.keyframe_anchors
    elif request.reference_images or request.reference_audios:
        for image_path in request.reference_images:
            if not Path(image_path).is_file():
                raise ModelSetError(f"reference image missing: {image_path}")
        vision_tower_path = _vision_tower_path(model_dir)
        text_embeds, text_tags = _load_or_encode_text_refs(
            paths,
            request,
            run_dir,
            layer_progress,
            memory_limit_bytes=limit,
            vision_tower_path=vision_tower_path,
        )
        keyframe_anchors = ()
    else:
        text_embeds = _load_or_encode_text(
            paths,
            request,
            run_dir,
            layer_progress,
            memory_limit_bytes=limit,
        )
        text_token_count = text_embeds.shape[1]
        text_tags = np.ones((text_token_count,), dtype=np.int64)
        keyframe_anchors = ()

    latent_height, latent_width = request.height // 16, request.width // 16
    ref_image_rows = None
    ref_image_grids = ()
    if request.reference_images:
        from PIL import Image

        from .mlx_keyframe import encode_reference_image_rows

        images = []
        for image_path in request.reference_images:
            with Image.open(image_path) as handle:
                images.append(handle.convert("RGB"))
        ref_image_rows, ref_image_grids = encode_reference_image_rows(
            str(paths["video_vae"]), images, cfg.patch_size
        )
        del images
        mx.eval(ref_image_rows)
    ref_audio_rows = None
    if request.reference_audios:
        from .mlx_keyframe import encode_reference_audio_rows, load_reference_waveform

        pieces = []
        for audio_path in request.reference_audios:
            waveform = load_reference_waveform(audio_path)
            pieces.append(encode_reference_audio_rows(str(paths["audio_vae"]), waveform))
            del waveform
        ref_audio_rows = mx.concatenate(pieces)
        del pieces
        mx.eval(ref_audio_rows)
        ref_audio_rows = mx.stop_gradient(ref_audio_rows)
        mx.eval(ref_audio_rows)
        progress(f"Ref2VA 音频参考：{ref_audio_rows.shape[0] // AUDIO_CHANNELS} 个音频隐帧（干净条件行）")
    ref_audio_latents = 0 if ref_audio_rows is None else ref_audio_rows.shape[0] // AUDIO_CHANNELS
    layout = build_packed_sequence(
        text_tags,
        request.video_latent_frames,
        latent_height,
        latent_width,
        request.audio_latent_frames,
        cfg.patch_size,
        keyframe_anchors,
        ref_audio_latents,
        ref_image_grids,
    )
    if request.reference_images:
        progress(
            f"Ref2VA 参考：图 {len(request.reference_images)} 张"
            f"（条件行 {layout.num_condition_video_rows}，含 ref_img 隐向量行），"
            f"音频 {ref_audio_latents} 隐帧"
        )
    timestep_table, timestep_plan = _build_timestep_plan(
        layout, video_scheduler.timesteps, audio_scheduler.timesteps
    )
    if keyframe_anchors:
        progress(
            f"FL2VA 首帧条件：文本序列 {text_tags.shape[0]} 行（含视觉块），"
            f"条件视频行 {layout.num_condition_video_rows}"
        )

    restored = _load_latest_latents(run_dir, request) if resume else None
    if restored is None:
        # Keyframe rows are encoded before any request noise is drawn; the conditioning noise
        # comes off the request generator first, then video, then audio — the reference's draw
        # order, so a seed reproduces the same run.
        condition_rows = None
        if request.keyframe_images:
            from PIL import Image

            from .mlx_keyframe import encode_keyframe_rows

            keyframe_images = []
            for image_path in request.keyframe_images:
                with Image.open(image_path) as handle:
                    keyframe_images.append(handle.convert("RGB"))
            condition_rows = encode_keyframe_rows(
                str(paths["video_vae"]),
                keyframe_images,
                request.height,
                request.width,
                cfg.patch_size,
            )
            del keyframe_images

        if ref_image_rows is not None:
            from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG

            # the serving implementation mixes each visual condition separately from a generator
            # reseeded to the request seed; do the same before the request noise stream starts
            pieces = []
            offset = 0
            for rows_in_image in [(g[0] // 2) * (g[1] // 2) for g in ref_image_grids]:
                mx.random.seed(request.seed)
                chunk = ref_image_rows[offset : offset + rows_in_image]
                noise = mx.random.normal(chunk.shape).astype(mx.float32)
                aug = mx.array(np.float32(KEYFRAME_NOISE_AUG))
                pieces.append(aug * chunk + (mx.array(np.float32(1.0)) - aug) * noise)
                offset += rows_in_image
            ref_image_rows = mx.concatenate(pieces)
            del pieces
            mx.eval(ref_image_rows)

        mx.random.seed(request.seed)
        if condition_rows is not None:
            from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG
            from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

            condition_noise = mx.random.normal(condition_rows.shape).astype(mx.float32)
            # Anchors are not fully clean: they are noised to t = 0.999 and held there every step.
            condition_rows = MiniMaxH3Scheduler(shift=12.0).scale_noise(
                condition_rows, KEYFRAME_NOISE_AUG, condition_noise
            )
            del condition_noise
        initial_video = mx.random.normal(
            (1, cfg.latents_dim, request.video_latent_frames, latent_height, latent_width)
        ).astype(mx.float32)
        video_rows = patchify_video_latents(initial_video, cfg.patch_size)
        if ref_image_rows is not None:
            # packed order: keyframe anchors, then reference-image rows, then the target
            video_rows = mx.concatenate((ref_image_rows, video_rows))
            del ref_image_rows
        if condition_rows is not None:
            video_rows = mx.concatenate((condition_rows, video_rows))
            del condition_rows
        audio_rows = mx.random.normal(
            (request.audio_latent_frames * AUDIO_CHANNELS, cfg.audio_latents_dim)
        ).astype(mx.float32)
        if ref_audio_rows is not None:
            audio_rows = mx.concatenate((ref_audio_rows, audio_rows))
            del ref_audio_rows
        start_step = 0
    else:
        start_step, video_rows, audio_rows = restored
        progress(f"resume: continuing after step {start_step}")

    state.advance(phase="adaln", completed_step=start_step)
    save_state(state_path, state)
    dwd_frames = None
    with streamed_dit_lease(
        str(paths["transformer"]),
        cfg,
        query_chunk=request.query_chunk,
        lora=lora_adapters,
    ) as dit:
        tables = dit.precompute_adaln(timestep_table, progress=layer_progress)

        dwd_head = None
        if request.dwd_decode:
            from minimax_h3_mlx.dwd_head import head_from_store_weights

            dwd_names = tuple(name for name in transformer_index if name.startswith("dwd_"))
            if not dwd_names:
                raise ModelSetError("dwd_decode requested but the checkpoint carries no dwd_ tensors")
            dwd_weights = MLXTensorStore(paths["transformer"]).load_group(dwd_names, evaluate=True)
            try:
                dwd_head = head_from_store_weights(dwd_weights)
            finally:
                dwd_weights.clear()
                del dwd_weights
            progress(f"DWD head 已装载：{len(dwd_names)} 个张量")

        state.advance(phase="denoise")
        save_state(state_path, state)
        n_condition = layout.num_condition_video_rows
        n_condition_audio = layout.num_condition_audio_rows
        for index in range(start_step, actual_steps):
            step_started = time.perf_counter()
            want_hidden = dwd_head is not None and index == actual_steps - 1
            result = dit(
                video_rows[None].astype(mx.bfloat16),
                audio_rows[None].astype(mx.bfloat16),
                text_embeds.astype(mx.bfloat16),
                timestep_table,
                timestep_plan[index],
                layout.token_tags,
                layout.position_ids,
                layout.video_indices,
                layout.audio_indices,
                layout.text_indices,
                modulation_tables=tables,
                progress=layer_progress,
                memory_limit_bytes=limit,
                return_hidden=want_hidden,
            )
            video_pred, audio_pred = result[0], result[1]
            if n_condition:
                # Conditioning anchors survive the loop by construction: only the generated
                # rows are ever written back, so no masking is needed.
                stepped = video_scheduler.step(
                    video_pred[0, n_condition:].astype(mx.float32),
                    float(video_scheduler.timesteps[index].item()),
                    video_rows[n_condition:],
                )
                video_rows = mx.concatenate((video_rows[:n_condition], stepped))
            else:
                video_rows = video_scheduler.step(
                    video_pred[0].astype(mx.float32),
                    float(video_scheduler.timesteps[index].item()),
                    video_rows,
                )
            if n_condition_audio:
                # Reference audio rows stay clean at t = 1.0 for the whole run: only the
                # generated rows are ever written back, same re-imposition as keyframes.
                stepped_audio = audio_scheduler.step(
                    audio_pred[0, n_condition_audio:].astype(mx.float32),
                    float(audio_scheduler.timesteps[index].item()),
                    audio_rows[n_condition_audio:],
                )
                audio_rows = mx.concatenate((audio_rows[:n_condition_audio], stepped_audio))
            else:
                audio_rows = audio_scheduler.step(
                    audio_pred[0].astype(mx.float32),
                    float(audio_scheduler.timesteps[index].item()),
                    audio_rows,
                )
            mx.eval(video_rows, audio_rows)
            if want_hidden:
                # Pixels come from the final hidden states of the video segment; the
                # stepped latent is not decoded through the video VAE at all. The DWD head
                # eats target rows only — slice the conditioning anchor rows off the front.
                last_t = mx.array([float(video_scheduler.timesteps[index].item())], dtype=mx.float32)
                temb = dit.timestep_embeddings(last_t)[0]
                dwd_frames = dwd_head(
                    result[2][0, n_condition:],
                    temb,
                    request.video_latent_frames,
                    latent_height // 2,
                    latent_width // 2,
                )
                mx.eval(dwd_frames)
                dwd_frames = mx.stop_gradient(dwd_frames)
                mx.eval(dwd_frames)
                del result
            latent_path = _save_latents(run_dir, request, index + 1, video_rows, audio_rows)
            state.artifacts["latest_latents"] = str(latent_path)
            state.advance(completed_step=index + 1)
            save_state(state_path, state)
            progress(
                f"step {index + 1}/{actual_steps}: {time.perf_counter() - step_started:.1f}s, "
                f"active {mlx_memory().active_bytes / GIB:.2f} GiB"
            )
        del tables
        del dwd_head
    del text_embeds
    clear_mlx_cache()

    state.advance(phase="video_decode")
    save_state(state_path, state)
    if dwd_frames is not None:
        frames = (np.array(dwd_frames) * 255.0 + 0.5).astype(np.uint8)
        progress(f"DWD 像素解码完成：{frames.shape[0]} 帧")
    else:
        frames = decode_video_rows(
            video_rows[n_condition:],
            str(paths["video_vae"]),
            num_latent_frames=request.video_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            patch_size=cfg.patch_size,
        )
    audio = None
    sample_rate = 32000
    if request.decode_audio:
        state.advance(phase="audio_decode")
        save_state(state_path, state)
        audio, sample_rate = decode_audio_rows(
            audio_rows[n_condition_audio:],
            str(paths["audio_vae"]),
            num_audio_latents=request.audio_latent_frames,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_mp4(output_path, frames, request.fps, audio=audio, sample_rate=sample_rate)
    state.artifacts["output"] = str(output_path)
    state.advance(phase="complete")
    save_state(state_path, state)
    return GenerationSummary(
        output_path=output_path,
        run_dir=run_dir,
        duration_seconds=request.duration_seconds,
        steps=actual_steps,
        wall_seconds=time.perf_counter() - started,
        audio=request.decode_audio,
    )


__all__ = [
    "ExperimentalConsentError",
    "GenerationSummary",
    "ModelSetError",
    "generate_experimental",
    "resolve_model_paths",
    "verify_model_paths",
]
