"""MLX port of the pi-H3 DWD pixel head (LakonLab ``SolH3DWDHead``).

The head is the last 8 layers of the Sol-H3-VAE ViT decoder, fed by a full-rank linear
expansion of the denoiser's final hidden states instead of a VAE latent: at the last
sampling step it predicts the video pixels directly, so the run skips the video VAE
decoder entirely (``Decoding Without a Decoder``).

Every DiT video token covers ``2x2`` latent voxels (``patch_size (1, 2, 2)``) and each
latent voxel is one Sol token covering a 16x16 pixel patch, so ``feature_expand`` maps
one 5376-wide denoiser row to ``2x2`` 2048-wide Sol tokens. Attention inside the head is
local (ComfyUI's ``NonCausalViT3DDecoder``):

* 16x16-token spatial windows over 5-latent temporal windows; odd layers shift both by
  half a window (spatial 8, temporal 2), with window-local rope ids in ``[-1, 1)``;
* 5 global tokens per native 5-latent block (4 registers + one zero row) that attend to
  their whole block and are visible to every window of that block;
* the first latent of every native block keeps one of its four pixel frames
  (``first_frame_proj_out``), the rest predict four each -- ``4T - 3*ceil(T/5)`` frames
  overall, the video VAE's ``17n + 5`` grid.

This port keeps ComfyUI's math but not its ring-buffer streaming: block segments are
held as a list and every attention is a batched gather over host-built index tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .video_vae import ViTFeedForward, ViTRotaryPosEmbed, _apply_vit_rotary

PATCH = 16
PATCH_T = 4
OUT_CH = 3
FRAMES_TO_TRIM = 3  # the first latent of every native block keeps 4 - 3 frames

# affine RGB color codec of Sol's ImageNet-normalized RGB output -> [-1, 1]
COLOR_MEAN = (-0.03, -0.088, -0.188)
COLOR_STD = (0.458, 0.448, 0.45)

WINDOW = 16  # spatial window, in tokens
TBLOCK = 5  # latents per native block
TIME_SHIFT = 2  # temporal window shift of odd layers, in latents
SPACE_SHIFT = WINDOW // 2
NUM_GLOBAL = 5  # 4 register tokens + one all-zero row, per native block


def _spans(n: int, shift: int, size: int) -> list[tuple[int, int]]:
    """``[lo, hi)`` spans of ``size``-wide windows over ``n``, shifted by ``shift``."""

    edges = (
        (max(i * size - shift, 0), min((i + 1) * size - shift, n))
        for i in range(-(-(n + shift) // size))
    )
    return [(lo, hi) for lo, hi in edges if hi > lo]


@dataclass
class DWDGeometry:
    """Host-side index tables of one latent shape, mirroring ComfyUI's ``_build_geometry``.

    Row space: every native block owns a contiguous segment of ``n_b*H*W + 5`` rows
    (its tokens in (t, y, x) order, then its 5 global rows). ``token_gather[b]`` maps the
    concatenated window outputs of a parity back onto block ``b``'s token rows.
    """

    T: int
    H: int
    W: int
    num_blocks: int
    seg_rows: list[int]
    token_offsets: list[int]
    rope_ids: list[mx.array]  # per parity: (total_rows, 3) window-local ids, globals at 0
    window_q: list[list[mx.array]]  # per parity: query tables, one per (lq, lk) group
    window_k: list[list[mx.array]]  # per parity: key/value tables, same grouping
    token_gather: list[list[mx.array]]  # per parity, per block: gather into concatenated outputs


def build_geometry(T: int, H: int, W: int) -> DWDGeometry:
    import numpy as np

    if T < 1 or H < 1 or W < 1:
        raise ValueError(f"degenerate latent shape {(T, H, W)}")
    nb = -(-T // TBLOCK)
    block_latents = [min(T, (b + 1) * TBLOCK) - b * TBLOCK for b in range(nb)]

    token_offsets: list[int] = []
    cursor = 0
    for n_b in block_latents:
        token_offsets.append(cursor)
        cursor += n_b * H * W + NUM_GLOBAL

    # Segment row of latent (t, y, x): the token grid is (t, y, x) row-major per block.
    token_rows = np.empty((T, H, W), dtype=np.int64)
    for t in range(T):
        b = t // TBLOCK
        base = token_offsets[b] + (t - b * TBLOCK) * H * W
        token_rows[t] = base + np.arange(H * W, dtype=np.int64).reshape(H, W)

    rope_ids: list[mx.array] = []
    window_tables: list[tuple[list[mx.array], list[mx.array]]] = []
    gathers: list[list[mx.array]] = []

    for t_shift, s_shift in ((0, 0), (TIME_SHIFT, SPACE_SHIFT)):
        # Window-local rope ids in [-1, 1); global rows stay at 0 (no rotation).
        ids = np.zeros((cursor, 3), dtype=np.float32)
        t_axis = ((np.arange(T) + t_shift) % TBLOCK + 0.5) / TBLOCK * 2 - 1
        y_axis = ((np.arange(H) + s_shift) % WINDOW + 0.5) / WINDOW * 2 - 1
        w_axis = ((np.arange(W) + s_shift) % WINDOW + 0.5) / WINDOW * 2 - 1
        grid = np.stack(np.meshgrid(t_axis, y_axis, w_axis, indexing="ij"), axis=-1)
        ids[token_rows.reshape(-1)] = grid.reshape(-1, 3)
        rope_ids.append(mx.array(ids))

        # Every window: (t, y, x) span. Queries are its tokens in (t, y, x) order; keys add
        # the global rows of each block the temporal span touches.
        windows = []
        for t_lo, t_hi in _spans(T, t_shift, TBLOCK):
            blocks = sorted({t_lo // TBLOCK, (t_hi - 1) // TBLOCK})
            global_rows = np.concatenate(
                [token_offsets[b] + block_latents[b] * H * W + np.arange(NUM_GLOBAL) for b in blocks]
            )
            for y_lo, y_hi in _spans(H, s_shift, WINDOW):
                for x_lo, x_hi in _spans(W, s_shift, WINDOW):
                    q = token_rows[t_lo:t_hi, y_lo:y_hi, x_lo:x_hi].reshape(-1)
                    windows.append((q, np.concatenate([q, global_rows])))

        # Batch windows by shape, remembering each query row's segment row so the outputs
        # can be gathered back into per-block segment order.
        groups: dict[tuple[int, int], list[int]] = {}
        for index, (q, k) in enumerate(windows):
            groups.setdefault((len(q), len(k)), []).append(index)

        q_tables: list[mx.array] = []
        k_tables: list[mx.array] = []
        seg_row_of_flat = np.empty(sum(len(q) for q, _k in windows), dtype=np.int64)
        offset = 0
        for (lq, _lk), members in sorted(groups.items()):
            q_np = np.stack([windows[i][0] for i in members])
            k_np = np.stack([windows[i][1] for i in members])
            q_tables.append(mx.array(q_np))
            k_tables.append(mx.array(k_np))
            seg_row_of_flat[offset : offset + lq * len(members)] = q_np.reshape(-1)
            offset += lq * len(members)

        # Each token row is one window's query exactly once per parity, so the inverse map
        # is a sort over the dense token index (globals interleave the segment rows but are
        # never window queries).
        flat_of_seg_row = np.argsort(seg_row_of_flat)
        dense_offsets: list[int] = []
        cursor_tokens = 0
        for n_b in block_latents:
            dense_offsets.append(cursor_tokens)
            cursor_tokens += n_b * H * W
        per_parity = [
            mx.array(flat_of_seg_row[dense_offsets[b] : dense_offsets[b] + block_latents[b] * H * W])
            for b in range(nb)
        ]
        gathers.append(per_parity)
        window_tables.append((q_tables, k_tables))

    return DWDGeometry(
        T=T,
        H=H,
        W=W,
        num_blocks=nb,
        seg_rows=[n_b * H * W + NUM_GLOBAL for n_b in block_latents],
        token_offsets=token_offsets,
        rope_ids=rope_ids,
        window_q=[tables[0] for tables in window_tables],
        window_k=[tables[1] for tables in window_tables],
        token_gather=gathers,
    )


def _rms_norm_f32(x: mx.array, weight: mx.array | None, eps: float) -> mx.array:
    """Unaffine (or affine) RMSNorm evaluated in float32 like the reference."""

    x32 = x.astype(mx.float32)
    normed = x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    if weight is not None:
        normed = normed * weight.astype(mx.float32)
    return normed.astype(x.dtype)


class DWDAttention(nn.Module):
    """Full self-attention with unaffine Q/K RMSNorm; checkpoint names under ``attn.``."""

    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-5):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.eps = eps
        self.scale = head_dim**-0.5
        self.to_qkv = nn.Linear(dim, 3 * heads * head_dim, bias=True)
        self.to_out = nn.Linear(heads * head_dim, dim, bias=True)

    def project(self, x: mx.array):
        """``(rows, dim) -> (q, k, v)`` each ``(rows, heads, head_dim)``, per-head interleaved."""

        rows = x.shape[0]
        qkv = self.to_qkv(x).reshape(rows, self.heads, 3, self.head_dim)
        return qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]


class DWDBlock(nn.Module):
    """Pre-norm block with learned per-channel output scales (``scale1`` / ``scale2``)."""

    def __init__(self, dim: int, heads: int, head_dim: int, ffn_mult: int = 4, eps: float = 1e-5):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.attn = DWDAttention(dim, heads, head_dim, eps=eps)
        self.scale1 = mx.zeros((dim,))
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.ff = ViTFeedForward(dim, ffn_mult, bias=True)
        self.scale2 = mx.zeros((dim,))

    def qkv(self, x: mx.array):
        h = _rms_norm_f32(x, self.norm1.weight, self.norm1.eps)
        return self.attn.project(h)

    def post_attention(self, out: mx.array, x: mx.array) -> mx.array:
        x = x + self.attn.to_out(out) * self.scale1.astype(x.dtype)
        h = _rms_norm_f32(x, self.norm2.weight, self.norm2.eps)
        return x + self.ff(h) * self.scale2.astype(x.dtype)


class DWDNormOut(nn.Module):
    """The DWD output norm: affine-free LayerNorm modulated by ``linear(silu(t_emb))``."""

    def __init__(self, hidden: int, t_dim: int, eps: float = 1e-5):
        super().__init__()
        self.hidden = hidden
        self.eps = eps
        self.linear = nn.Linear(t_dim, 2 * hidden, bias=True)

    def __call__(self, x: mx.array, t_emb: mx.array) -> mx.array:
        h = self.linear(nn.silu(t_emb.astype(mx.float32)).astype(self.linear.weight.dtype))
        # ComfyUI's MiniMaxH3DWDNormOut chunks scale first, shift second -- the opposite
        # of the DiT final layer's shift-then-scale.
        scale, shift = h[..., : self.hidden], h[..., self.hidden :]
        x32 = x.astype(mx.float32)
        normed = mx.fast.layer_norm(x32, None, None, self.eps)
        return (normed * (1.0 + scale.astype(mx.float32)) + shift.astype(mx.float32)).astype(x.dtype)


class DWDHead(nn.Module):
    """The full DWD pixel head: output norm, expansion, 8 refiner layers, pixel projections."""

    def __init__(self, in_dim: int = 5376, dim: int = 2048, heads: int = 32, head_dim: int = 64,
                 num_layers: int = 8, ffn_mult: int = 4, eps: float = 1e-5, adaln_rank: int = 8):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = head_dim
        self.eps = eps
        self.dwd_norm_out = DWDNormOut(in_dim, adaln_rank, eps=eps)
        self.feature_expand = nn.Linear(in_dim, dim * 2 * 2, bias=True)
        self.register_tokens = mx.zeros((1, 4, dim))
        self.blocks = [DWDBlock(dim, heads, head_dim, ffn_mult, eps) for _ in range(num_layers)]
        self.norm_out = nn.LayerNorm(dim, eps=eps)
        self.proj_out = nn.Linear(dim, OUT_CH * PATCH_T * PATCH * PATCH, bias=True)
        self.first_frame_proj_out = nn.Linear(dim, OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH, bias=True)
        self.rope = ViTRotaryPosEmbed(int(head_dim * 0.75), theta=100.0, num_axes=3)
        self._geometry: DWDGeometry | None = None

    # -- geometry ----------------------------------------------------------------------

    def geometry(self, T: int, H: int, W: int) -> DWDGeometry:
        key = (T, H, W)
        if self._geometry is None or (self._geometry.T, self._geometry.H, self._geometry.W) != key:
            self._geometry = build_geometry(T, H, W)
        return self._geometry

    # -- forward -----------------------------------------------------------------------

    def __call__(self, features: mx.array, t_emb: mx.array, T: int, H2: int, W2: int) -> mx.array:
        """Decode pixels from the denoiser's final video-segment hidden states.

        Args:
            features: ``(rows, in_dim)`` hidden states of the target video rows, in packed
                order -- ``(T, H2, W2)`` DiT tokens, frame-major then row-major.
            t_emb: ``(adaln_rank,)`` timestep coordinates of the video schedule row.
            T, H2, W2: the DiT token grid; the Sol token grid is ``(T, 2*H2, 2*W2)``.

        Returns:
            ``(frames, H, W, 3)`` float32 pixels in ``[0, 1]``.
        """

        H, W = 2 * H2, 2 * W2  # the Sol token grid is twice the DiT token grid per axis
        geo = self.geometry(T, H, W)
        h2w2 = H2 * W2

        features = self.dwd_norm_out(features, t_emb)

        # Expansion: one denoiser row -> 2x2 Sol tokens, (t, y', x') = (t, y*2+dy, x*2+dx).
        frames = features.reshape(T, h2w2, -1)
        registers = self.register_tokens.astype(features.dtype)[0]  # (4, dim)
        zero_row = mx.zeros((1, self.dim), dtype=features.dtype)
        globals_block = mx.concatenate([registers, zero_row], axis=0)  # (5, dim)

        segments: list[mx.array] = []
        for b in range(geo.num_blocks):
            n_b = min(T, (b + 1) * TBLOCK) - b * TBLOCK
            f = frames[b * TBLOCK : b * TBLOCK + n_b]
            expanded = self.feature_expand(f).reshape(n_b, H2, W2, 2, 2, self.dim)
            expanded = expanded.transpose(0, 1, 3, 2, 4, 5).reshape(n_b * H * W, self.dim)
            segments.append(mx.concatenate([expanded, mx.broadcast_to(globals_block, (NUM_GLOBAL, self.dim)).astype(expanded.dtype)], axis=0))

        # Every block's rows, concatenated: the row space the index tables address.
        scale = self.head_dim**-0.5
        for layer, block in enumerate(self.blocks):
            parity = layer % 2
            q_all = []
            k_all = []
            v_all = []
            for segment in segments:
                q, k, v = block.qkv(segment)
                q_all.append(q)
                k_all.append(k)
                v_all.append(v)
            q_all = mx.concatenate(q_all, axis=0)  # (rows, heads, dh)
            k_all = mx.concatenate(k_all, axis=0)
            v_all = mx.concatenate(v_all, axis=0)

            # Unaffine q/k RMSNorm in float32, then window-local rope.
            q_all = _rms_norm_f32(q_all, None, block.attn.eps)
            k_all = _rms_norm_f32(k_all, None, block.attn.eps)
            cos, sin = self.rope(geo.rope_ids[parity][None])
            q_all = _apply_vit_rotary(q_all.transpose(0, 1, 2)[None], cos, sin)[0].transpose(0, 1, 2)
            k_all = _apply_vit_rotary(k_all.transpose(0, 1, 2)[None], cos, sin)[0].transpose(0, 1, 2)

            # Batched window attention.
            outputs = []
            for q_table, k_table in zip(geo.window_q[parity], geo.window_k[parity]):
                q_win = q_all[q_table]  # (n_win, lq, heads, dh)
                k_win = k_all[k_table]
                v_win = v_all[k_table]
                q_win = q_win.transpose(0, 2, 1, 3)  # (n_win, heads, lq, dh)
                k_win = k_win.transpose(0, 2, 1, 3)
                v_win = v_win.transpose(0, 2, 1, 3)
                out = mx.fast.scaled_dot_product_attention(q_win, k_win, v_win, scale=scale)
                outputs.append(out.transpose(0, 2, 1, 3).reshape(-1, self.heads * self.head_dim))
            window_out = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=0)

            # Global rows attend to their whole block.
            new_segments = []
            for b, segment in enumerate(segments):
                rows = segment.shape[0]
                gq = q_all[geo.token_offsets[b] + rows - NUM_GLOBAL : geo.token_offsets[b] + rows]
                gq = gq.transpose(1, 0, 2)[None]  # (1, heads, 5, dh)
                gk = k_all[geo.token_offsets[b] : geo.token_offsets[b] + rows].transpose(1, 0, 2)[None]
                gv = v_all[geo.token_offsets[b] : geo.token_offsets[b] + rows].transpose(1, 0, 2)[None]
                gout = mx.fast.scaled_dot_product_attention(gq, gk, gv, scale=scale)
                gout = gout[0].transpose(1, 0, 2).reshape(NUM_GLOBAL, self.heads * self.head_dim)

                token_out = window_out[geo.token_gather[parity][b]]
                out_rows = mx.concatenate([token_out, gout], axis=0)
                new_segments.append(block.post_attention(out_rows, segment))
            segments = new_segments
            for segment in segments:
                mx.eval(segment)
            del q_all, k_all, v_all, window_out

        # Pixel projections: first latent of each block keeps one frame, others predict four.
        pieces = []
        for b, segment in enumerate(segments):
            n_b = min(T, (b + 1) * TBLOCK) - b * TBLOCK
            y = self.norm_out(segment[: n_b * H * W]).reshape(n_b, H, W, self.dim)
            first = self.first_frame_proj_out(y[:1]).reshape(H, W, OUT_CH, PATCH_T - FRAMES_TO_TRIM, PATCH, PATCH)
            first = first.transpose(3, 2, 0, 4, 1, 5).reshape(PATCH_T - FRAMES_TO_TRIM, OUT_CH, H * PATCH, W * PATCH)
            block_frames = [first]
            if n_b > 1:
                rest = self.proj_out(y[1:]).reshape(n_b - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH)
                rest = rest.transpose(0, 4, 3, 1, 5, 2, 6).reshape((n_b - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH)
                block_frames.append(rest)
            pieces.append(mx.concatenate(block_frames, axis=0))

        pixels = mx.concatenate(pieces, axis=0).astype(mx.float32)  # (F, 3, 16H, 16W)
        mean = mx.array(COLOR_MEAN).reshape(1, -1, 1, 1)
        std = mx.array(COLOR_STD).reshape(1, -1, 1, 1)
        pixels = mx.clip(pixels * std + mean, -1.0, 1.0)
        pixels = (pixels + 1.0) * 0.5  # -> [0, 1]
        return pixels.transpose(0, 2, 3, 1)  # (F, H_px, W_px, 3)


def head_from_store_weights(weights: dict) -> "DWDHead":
    """Build a head from checkpoint-named tensors (``dwd_norm_out.*`` / ``dwd_pixel_refiner.*``)."""

    from mlx.utils import tree_unflatten

    stripped = {}
    for name, value in weights.items():
        if name.startswith("dwd_pixel_refiner."):
            stripped[name[len("dwd_pixel_refiner."):]] = value
        elif name.startswith("dwd_norm_out."):
            stripped[name] = value
        else:
            raise ValueError(f"unexpected DWD tensor name: {name}")
    head = DWDHead()
    head.update(tree_unflatten(list(stripped.items())))
    return head


__all__ = [
    "COLOR_MEAN",
    "COLOR_STD",
    "DWDGeometry",
    "DWDHead",
    "build_geometry",
    "head_from_store_weights",
]
