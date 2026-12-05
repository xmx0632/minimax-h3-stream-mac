"""The Qwen3-VL vision tower MiniMax-H3's FL2VA conditioning runs on, in MLX.

The tower is the 8B/32B Qwen3-VL visual encoder (27 blocks, hidden 1152, patch 16, temporal
patch 2, spatial merge 2) projecting into the conditioner's 5120 text dim. This port follows
mlx-vlm's ``qwen3_vl.vision`` (the implementation the repo's reference ``text_encoder.py``
used), whose constants and quirks come from upstream transformers' ``qwen3_vl``:

* blocks are LayerNorm (eps 1e-6, with bias) + fused-qkv attention + ``gelu(tanh)`` MLP;
* attention rope is a 2-axis (h, w) table over *unmerged* patch coordinates: 18 inverse
  frequencies per axis (``spatial_dim = head_dim // 2``), the two halves concatenated and
  duplicated to the full 72-channel head dim (``recomposition_frequencies`` upstream);
* the learned ``pos_embed`` lives on a 48x48 grid (2304 slots) and is bilinearly resampled to
  the request grid;
* the main merger normalizes *per token* (1152) before the 4-token shuffle, the three
  deepstack mergers normalize *after* the shuffle (4608) — the shapes in the checkpoint
  (``merger.norm`` 1152 vs ``deepstack_merger_list.i.norm`` 4608) pin this;
* both mergers use exact (erf) GELU, the block MLPs use the ``tanh`` approximation
  (``hidden_act = "gelu_pytorch_tanh"`` in the upstream vision config).

Weights arrive as plain BF16 ``visual.*`` tensors (see ``scripts/extract_vision_tower.py``);
``from_safetensors`` leases them, reshaping the 5-D torch conv weight into the matmul this
port uses (stride == kernel makes the Conv3d a linear map over flattened patches).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass(frozen=True, slots=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    depth: int = 27
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    in_channels: int = 3
    spatial_merge_size: int = 2
    out_hidden_size: int = 5120
    num_position_embeddings: int = 2304  # 48 x 48 learned grid
    deepstack_visual_indexes: tuple[int, ...] = (8, 16, 24)
    eps: float = 1e-6
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_row_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size


class _PatchProj(nn.Module):
    """The patch Conv3d with stride == kernel: a bias-add matmul over flattened patches.

    The stored torch weight ``(out, in, kt, kh, kw)`` is flattened to ``(out, in*kt*kh*kw)``
    at load time; the patch rows are laid out ``(c, t, ph, pw)`` by the image processor, which
    is exactly torch's conv flattening order.
    """

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.weight = mx.zeros((config.hidden_size, config.patch_row_dim), dtype=mx.bfloat16)
        self.bias = mx.zeros((config.hidden_size,), dtype=mx.bfloat16)

    def __call__(self, patches: mx.array) -> mx.array:
        return patches @ self.weight.T + self.bias


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate((-x[..., half:], x[..., :half]), axis=-1)


class _VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, spans: list[tuple[int, int]]) -> mx.array:
        seq = x.shape[0]
        qkv = self.qkv(x).reshape(seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (seq, heads, head_dim)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        q = q.transpose(1, 0, 2)[None]  # (1, heads, seq, head_dim)
        k = k.transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]
        outputs = []
        for lo, hi in spans:  # each image is its own attention document
            outputs.append(
                mx.fast.scaled_dot_product_attention(q[:, :, lo:hi], k[:, :, lo:hi], v[:, :, lo:hi], scale=self.scale)
            )
        attn = mx.concatenate(outputs, axis=2)[0].transpose(1, 0, 2).reshape(seq, -1)
        return self.proj(attn)


class _VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))


class _VisionBlock(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.eps)
        self.attn = _VisionAttention(config)
        self.mlp = _VisionMLP(config)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, spans) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin, spans)
        return x + self.mlp(self.norm2(x))


class _PatchMerger(nn.Module):
    def __init__(self, config: VisionConfig, *, postshuffle_norm: bool):
        super().__init__()
        self.merge_dim = config.hidden_size * config.spatial_merge_size**2
        self.postshuffle_norm = postshuffle_norm
        self.norm = nn.LayerNorm(self.merge_dim if postshuffle_norm else config.hidden_size, eps=config.eps)
        self.linear_fc1 = nn.Linear(self.merge_dim, self.merge_dim, bias=True)
        self.linear_fc2 = nn.Linear(self.merge_dim, config.out_hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        if self.postshuffle_norm:
            x = self.norm(x.reshape(-1, self.merge_dim))
        else:
            x = self.norm(x).reshape(-1, self.merge_dim)
        # Exact (erf) GELU, matching upstream's merger (the tanh form is block-MLP only).
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class VisionTower(nn.Module):
    def __init__(self, config: VisionConfig | None = None):
        super().__init__()
        self.config = config or VisionConfig()
        cfg = self.config
        self.patch_embed = nn.Module()
        self.patch_embed.proj = _PatchProj(cfg)
        self.pos_embed = nn.Embedding(cfg.num_position_embeddings, cfg.hidden_size)
        self.num_grid_per_side = int(cfg.num_position_embeddings**0.5)
        self.blocks = [_VisionBlock(cfg) for _ in range(cfg.depth)]
        self.merger = _PatchMerger(cfg, postshuffle_norm=False)
        self.deepstack_merger_list = [
            _PatchMerger(cfg, postshuffle_norm=True) for _ in cfg.deepstack_visual_indexes
        ]

    # -- rope table ---------------------------------------------------------------------------

    def rot_pos_emb(self, grid_thw: np.ndarray) -> tuple[mx.array, mx.array]:
        """cos/sin tables over (h, w) patch coordinates, per token, shape ``(seq, head_dim)``.

        Upstream axial 2-D rope: 18 inverse frequencies per axis (``arange(0, head_dim//2, 2)``
        over ``head_dim//2``), a table over ``max(h, w)`` unmerged coordinates looked up by
        each token's row/col. The 18+18 angles are concatenated and duplicated to the full
        head dim, so ``_rotate_half`` pairs every channel with an identical-angle twin.
        """
        merge = self.config.spatial_merge_size
        spatial_dim = self.config.head_dim // 2  # 36: one axis' worth of channels
        # Upstream: inv_freq = 1 / theta ** (arange(0, spatial_dim, 2) / spatial_dim).
        inv = mx.power(
            mx.array(self.config.rope_theta, dtype=mx.float32),
            -(mx.arange(0, spatial_dim, 2, dtype=mx.float32) / spatial_dim),
        )
        max_hw = int(max(max(t, h, w) for t, h, w in grid_thw.tolist()))
        table = mx.arange(max_hw, dtype=mx.float32)[:, None] * inv[None, :]  # (max_hw, 18)

        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        for t, h, w in grid_thw.tolist():
            mh, mw = int(h) // merge, int(w) // merge
            block_rows = np.arange(mh)
            block_cols = np.arange(mw)
            intra = np.arange(merge)
            row_idx = np.broadcast_to(
                block_rows[:, None, None, None] * merge + intra[None, None, :, None],
                (mh, mw, merge, merge),
            ).reshape(-1)
            col_idx = np.broadcast_to(
                block_cols[None, :, None, None] * merge + intra[None, None, None, :],
                (mh, mw, merge, merge),
            ).reshape(-1)
            rows.append(np.tile(row_idx, t))
            cols.append(np.tile(col_idx, t))
        rows = mx.array(np.concatenate(rows))
        cols = mx.array(np.concatenate(cols))
        angles = mx.concatenate((table[rows], table[cols]), axis=-1)  # (seq, 36)
        emb = mx.concatenate((angles, angles), axis=-1)  # duplicated to (seq, head_dim)
        cos = mx.cos(emb)[:, None, :]  # broadcast over heads in attention
        sin = mx.sin(emb)[:, None, :]
        return cos.astype(self._table_dtype()), sin.astype(self._table_dtype())

    def _table_dtype(self):
        # bf16 tables against bf16 activations, fp32 against fp32.
        return mx.bfloat16 if self.pos_embed.weight.dtype == mx.bfloat16 else mx.float32

    # -- learned position embedding -----------------------------------------------------------

    def fast_pos_embed_interpolate(self, grid_thw: np.ndarray) -> mx.array:
        """Bilinearly resample the 48x48 learned grid onto each request grid.

        Direct port of the upstream helper: float ``linspace(0, 47, grid)`` sampling positions,
        four-corner gather, weighted sum, then the merge-aware reorder into token order
        ``(hb, wb, hi, wi)``.
        """
        side = self.num_grid_per_side
        weight_table = self.pos_embed.weight
        pieces = []
        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            h_idx = np.linspace(0, side - 1, h, dtype=np.float64)
            w_idx = np.linspace(0, side - 1, w, dtype=np.float64)
            h_floor = h_idx.astype(np.int64)
            w_floor = w_idx.astype(np.int64)
            h_ceil = np.minimum(h_floor + 1, side - 1)
            w_ceil = np.minimum(w_floor + 1, side - 1)
            dh = (h_idx - h_floor).astype(np.float32)
            dw = (w_idx - w_floor).astype(np.float32)

            base_lo = h_floor * side
            base_hi = h_ceil * side
            corners = (
                (base_lo[:, None] + w_floor[None, :]).reshape(-1),
                (base_lo[:, None] + w_ceil[None, :]).reshape(-1),
                (base_hi[:, None] + w_floor[None, :]).reshape(-1),
                (base_hi[:, None] + w_ceil[None, :]).reshape(-1),
            )
            weights = (
                ((1 - dh)[:, None] * (1 - dw)[None, :]).reshape(-1),
                ((1 - dh)[:, None] * dw[None, :]).reshape(-1),
                (dh[:, None] * (1 - dw)[None, :]).reshape(-1),
                (dh[:, None] * dw[None, :]).reshape(-1),
            )
            pos = sum(
                weight_table[mx.array(index)] * mx.array(weight)[:, None].astype(weight_table.dtype)
                for index, weight in zip(corners, weights)
            )
            dim = pos.shape[-1]
            merge = self.config.spatial_merge_size
            pos = mx.broadcast_to(pos, (t * h * w, dim)).reshape(t, h, w, dim)
            pos = (
                pos.reshape(t, h // merge, merge, w // merge, merge, dim)
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, dim)
            )
            pieces.append(pos)
        return mx.concatenate(pieces)

    # -- forward ------------------------------------------------------------------------------

    def __call__(self, patches: mx.array, grid_thw: np.ndarray) -> tuple[mx.array, list[mx.array]]:
        """Run flattened ``patches`` (seq, 1536) with per-image ``grid_thw`` rows (t, h, w).

        Returns the merged embedding ``(merged_tokens, out_hidden)`` and the three deepstack
        features, all in the tower's dtype.
        """
        merge = self.config.spatial_merge_size
        spans: list[tuple[int, int]] = []
        cursor = 0
        for t, h, w in grid_thw.tolist():
            length = int(t) * int(h) * int(w)
            spans.append((cursor, cursor + length))
            cursor += length

        x = self.patch_embed.proj(patches)
        x = x + self.fast_pos_embed_interpolate(grid_thw)
        cos, sin = self.rot_pos_emb(grid_thw)

        deepstack: list[mx.array] = []
        for layer_num, block in enumerate(self.blocks):
            x = block(x, cos, sin, spans)
            if layer_num in self.config.deepstack_visual_indexes:
                deepstack.append(self.deepstack_merger_list[self.config.deepstack_visual_indexes.index(layer_num)](x))
        return self.merger(x), deepstack


def load_vision_tower(path: str, config: VisionConfig | None = None, *, dtype: mx.Dtype = mx.bfloat16) -> VisionTower:
    """Materialize the tower from an extracted ``vision_tower.safetensors``.

    The whole subtree is ~1.19 GB of BF16 — small enough to hold resident for the one forward
    a request needs; the caller frees it right after.
    """
    from mlx.utils import tree_flatten, tree_unflatten

    tower = VisionTower(config)
    expected = {k: v.shape for k, v in tree_flatten(tower.parameters())}
    raw = dict(mx.load(path))
    mapped: dict[str, mx.array] = {}
    for name, value in raw.items():
        rest = name[len("visual.") :] if name.startswith("visual.") else name
        if rest == "patch_embed.proj.weight":
            # torch conv (out, in, kt, kh, kw) -> the flattened matmul weight (out, in*kt*kh*kw).
            value = value.reshape(value.shape[0], -1)
        mapped[rest] = value.astype(dtype)
    missing = sorted(set(expected) - set(mapped))
    if missing:
        raise KeyError(f"vision tower checkpoint missing {len(missing)} tensors, e.g. {missing[:4]}")
    extra = sorted(set(mapped) - set(expected))
    if extra:
        raise KeyError(f"vision tower checkpoint carries unexpected tensors, e.g. {extra[:4]}")
    tower.update(tree_unflatten(list(mapped.items())))
    mx.eval(tower.parameters())
    return tower


__all__ = ["VisionConfig", "VisionTower", "load_vision_tower"]
