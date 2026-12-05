"""Small resident shell plus streamed token-refiner and DiT blocks."""

from __future__ import annotations

from contextlib import contextmanager
import gc
from typing import Any, Callable, Iterator, Mapping, Sequence

from mlx.utils import tree_unflatten

from .mlx_dit_stream import precompute_adaln, run_streamed_blocks
from .mlx_store import MLXTensorStore, MLXWeightError, clear_mlx_cache


STATIC_PREFIXES = (
    "video_patch_proj.",
    "audio_patch_proj.",
    "condition_proj.",
    "time_embedder.",
    "final_layer.",
)


def make_static_shell(config: Any, *, bits: int = 4, group_size: int = 64):
    import mlx.nn as nn
    from minimax_h3_mlx.dit import FinalLayer, RotaryPosEmbed3D, TimestepEmbedder, TimeTable

    class StaticShell(nn.Module):
        def __init__(self):
            super().__init__()
            self.video_patch_proj = nn.Linear(config.video_patch_dim, config.hidden_size, bias=True)
            self.audio_patch_proj = nn.Linear(config.audio_latents_dim, config.hidden_size, bias=True)
            self.condition_proj = nn.QuantizedLinear(
                config.text_dim, config.hidden_size, bias=True, group_size=group_size, bits=bits
            )
            if config.pruned_adaln:
                self.time_embedder = TimeTable(config)
            else:
                self.time_embedder = TimestepEmbedder(config)
            self.final_layer = FinalLayer(config)

            if not config.pruned_adaln:
                # The pruned checkpoints keep their 8-wide AdaLN dense (a group-64 quantized
                # linear of in_features 8 has no whole group to encode).
                def predicate(path: str, module: Any):
                    if isinstance(module, nn.Linear) and path.endswith("adaln_proj.linear"):
                        return {"group_size": group_size, "bits": bits, "mode": "affine"}
                    return False

                nn.quantize(
                    self.final_layer,
                    group_size=group_size,
                    bits=bits,
                    mode="affine",
                    class_predicate=predicate,
                )
            self.rope = RotaryPosEmbed3D(config)

    return StaticShell()


def _static_names(store: MLXTensorStore) -> tuple[str, ...]:
    return tuple(name for name in store.index if name.startswith(STATIC_PREFIXES))


def make_quantized_refiner_block(config: Any, *, bits: int = 4, group_size: int = 64):
    import mlx.nn as nn
    from minimax_h3_mlx.dit import TokenRefinerBlock

    block = TokenRefinerBlock(config)

    def predicate(path: str, module: Any):
        if isinstance(module, nn.Linear) and path.endswith(
            ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
        ):
            return {"group_size": group_size, "bits": bits, "mode": "affine"}
        return False

    nn.quantize(block, group_size=group_size, bits=bits, mode="affine", class_predicate=predicate)
    return block


@contextmanager
def refiner_block_lease(
    store: MLXTensorStore,
    layer: int,
    config: Any,
    *,
    bits: int = 4,
    group_size: int = 64,
    lora: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    prefix = f"token_refiner.blocks.{layer}."
    names = store.names_for_prefix(prefix)
    if not names:
        raise KeyError(f"no token-refiner tensors for block {layer}")
    block = make_quantized_refiner_block(config, bits=bits, group_size=group_size)
    weights = store.load_group(names, strip_prefix=prefix, evaluate=True)
    try:
        block.update(tree_unflatten(list(weights.items())))
        if lora:
            from .lora import attach_lora

            attach_lora(block, lora, prefix=prefix)
        yield block
    finally:
        del block
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


def refine_text(
    store: MLXTensorStore,
    config: Any,
    hidden: Any,
    *,
    bits: int = 4,
    group_size: int = 64,
    lora: Mapping[str, Any] | None = None,
):
    import mlx.core as mx
    import mlx.nn as nn

    for layer in range(config.token_refiner_num_layers):
        with refiner_block_lease(
            store, layer, config, bits=bits, group_size=group_size, lora=lora
        ) as block:
            hidden = block(hidden)
            mx.eval(hidden)
            hidden = mx.stop_gradient(hidden)
            mx.eval(hidden)
    name = "token_refiner.final_norm.weight"
    weights = store.load_group([name], evaluate=True)
    try:
        hidden = mx.fast.rms_norm(hidden, weights[name], config.final_norm_eps)
        mx.eval(hidden)
        hidden = mx.stop_gradient(hidden)
        mx.eval(hidden)
    finally:
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()
    return hidden


class StreamedDiT:
    """A complete H3 DiT forward whose large stacks are leased per block."""

    def __init__(
        self,
        store: MLXTensorStore,
        config: Any,
        shell: Any,
        *,
        bits: int = 4,
        group_size: int = 64,
        query_chunk: int | None = None,
        lora: Mapping[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.shell = shell
        self.bits = bits
        self.group_size = group_size
        self.query_chunk = query_chunk
        self.lora = lora

    def timestep_embeddings(self, timestep):
        from minimax_h3_mlx.dit import timestep_embedding

        if self.config.pruned_adaln:
            # The pruned checkpoints look the timestep up in the coordinate table directly.
            return self.shell.time_embedder(timestep)
        return self.shell.time_embedder(timestep_embedding(timestep, self.config.timestep_input_dim))

    def precompute_adaln(self, timesteps, *, progress=None):
        import mlx.core as mx

        temb = self.timestep_embeddings(timesteps)
        mx.eval(temb)
        return precompute_adaln(
            self.store,
            self.config,
            temb,
            bits=self.bits,
            group_size=self.group_size,
            progress=progress,
            lora=self.lora,
        )

    def __call__(
        self,
        video_latents,
        audio_latents,
        text_embeds,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
        *,
        modulation_tables: Sequence[Sequence[Any]],
        mask=None,
        progress=None,
        memory_limit_bytes: int | None = None,
        return_hidden: bool = False,
    ):
        import mlx.core as mx
        from minimax_h3_mlx.config import MODALITY_NUM
        from minimax_h3_mlx.dit import param_dtype

        shell = self.shell
        cfg = self.config
        rotary = shell.rope(position_ids)
        video = shell.video_patch_proj(video_latents.astype(param_dtype(shell.video_patch_proj)))
        audio = shell.audio_patch_proj(audio_latents.astype(param_dtype(shell.audio_patch_proj)))
        text = shell.condition_proj(text_embeds.astype(param_dtype(shell.condition_proj)))
        text = refine_text(
            self.store, cfg, text, bits=self.bits, group_size=self.group_size, lora=self.lora
        )
        batch = text.shape[0]
        sequence = position_ids.shape[0]
        hidden = mx.zeros((batch, sequence, text.shape[-1]), dtype=text.dtype)
        hidden[:, text_indices] = text
        hidden[:, video_indices] = video.astype(text.dtype)
        hidden[:, audio_indices] = audio.astype(text.dtype)
        mx.eval(hidden)

        adaln_indices = timestep_indices * MODALITY_NUM + mx.maximum(token_tags, 0)
        hidden = run_streamed_blocks(
            self.store,
            cfg,
            hidden,
            modulation_tables,
            adaln_indices,
            rotary,
            mask=mask,
            bits=self.bits,
            group_size=self.group_size,
            query_chunk=self.query_chunk,
            progress=progress,
            memory_limit_bytes=memory_limit_bytes,
            lora=self.lora,
        )
        if return_hidden:
            # The DWD head decodes the video segment's *final hidden states*, before the
            # output norm and heads touch them.
            captured = hidden[:, video_indices]
            mx.eval(captured)
            captured = mx.stop_gradient(captured)
        else:
            captured = None
        temb = self.timestep_embeddings(timestep)
        hidden = shell.final_layer.norm_out(hidden, temb, timestep_indices)
        video_out = shell.final_layer.video_out(hidden.astype(param_dtype(shell.final_layer.video_out)))
        audio_out = shell.final_layer.audio_out(hidden.astype(param_dtype(shell.final_layer.audio_out)))
        mx.eval(video_out, audio_out)
        if return_hidden:
            return video_out[:, video_indices], audio_out[:, audio_indices], captured
        return video_out[:, video_indices], audio_out[:, audio_indices]


@contextmanager
def streamed_dit_lease(
    transformer_path: str,
    config: Any,
    *,
    bits: int = 4,
    group_size: int = 64,
    query_chunk: int | None = None,
    lora: Mapping[str, Any] | None = None,
) -> Iterator[StreamedDiT]:
    store = MLXTensorStore(transformer_path)
    shell = make_static_shell(config, bits=bits, group_size=group_size)
    names = _static_names(store)
    if config.pruned_adaln:
        # The pruned checkpoint has no time_embedder.* tensors; the timestep table is a
        # top-level key the shell's TimeTable expects under time_embedder.
        names = tuple(name for name in names if not name.startswith("time_embedder."))
        if "adaln_t_table" not in store.index:
            raise MLXWeightError("pruned_adaln config but the checkpoint has no adaln_t_table")
        names = names + ("adaln_t_table",)
    weights = store.load_group(names, evaluate=True)
    if config.pruned_adaln:
        weights["time_embedder.adaln_t_table"] = weights.pop("adaln_t_table")
    try:
        shell.update(tree_unflatten(list(weights.items())))
        if lora:
            from .lora import attach_lora

            attach_lora(shell, lora)
        yield StreamedDiT(
            store,
            config,
            shell,
            bits=bits,
            group_size=group_size,
            query_chunk=query_chunk,
            lora=lora,
        )
    finally:
        del shell
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


__all__ = [
    "STATIC_PREFIXES",
    "StreamedDiT",
    "make_quantized_refiner_block",
    "make_static_shell",
    "refine_text",
    "refiner_block_lease",
    "streamed_dit_lease",
]
