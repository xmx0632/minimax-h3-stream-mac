#!/usr/bin/env python
"""Torch reference evaluation of the Qwen3-VL vision tower for cross-checking the MLX port.

Runs in the ComfyUI venv (torch available; the adapter file is read read-only). Plain-torch
transliteration of the tower as served: comfy/text_encoders/qwen35.py's ``Qwen35VisionModel``
plus qwen3vl.py's DeepStack pieces, equivalently upstream transformers' ``qwen3_vl`` vision —
patch Conv3d as a matmul, the bilinear 48x48 learned ``pos_embed`` resample, the axial 2-D rope
(18 freqs per axis, duplicated split-half), LayerNorm(eps 1e-6) blocks with fused-qkv attention
per image document, ``gelu(tanh)`` block MLPs, exact-gelu mergers (main = pre-norm on 1152,
deepstack = postshuffle norm on 4608).

Weights come straight from the serving nvfp4/awq text encoder's BF16 ``visual.*`` subtree and
are computed in float32, matching how the serving path runs the tower. Writes the random input
and every output to an .npz for the MLX side to compare against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

HIDDEN, HEADS = 1152, 16
DEPTH = 27
INTERMEDIATE = 4304
PATCH, TEMPORAL, MERGE = 16, 2, 2
OUT_HIDDEN = 5120
NUM_POS_EMBEDS = 2304
GRID_SIDE = int(NUM_POS_EMBEDS**0.5)
DEEPSTACK_INDEXES = (8, 16, 24)
EPS = 1e-6
HEAD_DIM = HIDDEN // HEADS
SPATIAL_DIM = HEAD_DIM // 2  # 36 channels per axis; 18 freqs each

NP_OF = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I8": np.int8, "U8": np.uint8}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


class Reader:
    def __init__(self, path):
        self.header, self.data_start = read_header(path)
        self.map = np.memmap(path, dtype=np.uint8, mode="r")

    def np_of(self, name):
        info = self.header[name]
        lo, hi = info["data_offsets"]
        raw = np.asarray(self.map[self.data_start + lo : self.data_start + hi])
        array = raw.view(NP_OF[info["dtype"]]).reshape(info["shape"])
        if info["dtype"] == "BF16":
            # BF16 bits are the top half of float32.
            return (array.astype(np.uint32) << 16).view(np.float32)
        return array.astype(np.float32)

    def t_of(self, name):
        return torch.from_numpy(self.np_of(name))


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def gelu_tanh(x):
    return torch.nn.functional.gelu(x, approximate="tanh")


def rope_tables(grid_thw):
    inv = 1.0 / (10000.0 ** (torch.arange(0, SPATIAL_DIM, 2, dtype=torch.float32) / SPATIAL_DIM))
    max_hw = max(max(t, h, w) for t, h, w in grid_thw)
    table = torch.arange(max_hw, dtype=torch.float32)[:, None] * inv[None, :]

    rows, cols = [], []
    for t, h, w in grid_thw:
        mh, mw = h // MERGE, w // MERGE
        block_rows = torch.arange(mh)
        block_cols = torch.arange(mw)
        intra = torch.arange(MERGE)
        row_idx = (
            block_rows[:, None, None, None] * MERGE + intra[None, None, :, None]
        ).expand(mh, mw, MERGE, MERGE).reshape(-1)
        col_idx = (
            block_cols[None, :, None, None] * MERGE + intra[None, None, None, :]
        ).expand(mh, mw, MERGE, MERGE).reshape(-1)
        rows.append(row_idx.repeat(t))
        cols.append(col_idx.repeat(t))
    angles = torch.cat([table[torch.cat(rows)], table[torch.cat(cols)]], dim=-1)
    emb = torch.cat((angles, angles), dim=-1)  # duplicated split-half to the full head dim
    return emb.cos(), emb.sin()


def pos_embed_interpolate(pos_embed_weight, grid_thw):
    pieces = []
    for t, h, w in grid_thw:
        h_idxs = torch.linspace(0, GRID_SIDE - 1, h)
        w_idxs = torch.linspace(0, GRID_SIDE - 1, w)
        h_floor, w_floor = h_idxs.int(), w_idxs.int()
        h_ceil = (h_idxs.int() + 1).clamp(max=GRID_SIDE - 1)
        w_ceil = (w_idxs.int() + 1).clamp(max=GRID_SIDE - 1)
        dh, dw = h_idxs - h_floor, w_idxs - w_floor
        base_h, base_h_ceil = h_floor * GRID_SIDE, h_ceil * GRID_SIDE
        indices = [
            (base_h[None].T + w_floor[None]).flatten(),
            (base_h[None].T + w_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_floor[None]).flatten(),
            (base_h_ceil[None].T + w_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        pos = sum(pos_embed_weight[idx] * wgt[:, None] for idx, wgt in zip(indices, weights))
        dim = pos.shape[-1]
        pos = pos.repeat(t, 1).reshape(t, h, w, dim)
        pos = pos.reshape(t, h // MERGE, MERGE, w // MERGE, MERGE, dim).permute(0, 1, 3, 2, 4, 5).reshape(-1, dim)
        pieces.append(pos)
    return torch.cat(pieces)


def layer_norm(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, EPS)


def attention(x, qkv_w, qkv_b, proj_w, proj_b, cos, sin, spans):
    seq = x.shape[0]
    qkv = torch.nn.functional.linear(x, qkv_w, qkv_b).reshape(seq, 3, HEADS, HEAD_DIM)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    cos_h, sin_h = cos[:, None, :], sin[:, None, :]
    q = q * cos_h + rotate_half(q) * sin_h
    k = k * cos_h + rotate_half(k) * sin_h
    outputs = []
    for lo, hi in spans:
        qd = q[lo:hi].transpose(0, 1).unsqueeze(0)
        kd = k[lo:hi].transpose(0, 1).unsqueeze(0)
        vd = v[lo:hi].transpose(0, 1).unsqueeze(0)
        out = torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, scale=HEAD_DIM**-0.5)
        outputs.append(out.squeeze(0).transpose(0, 1))
    attn = torch.cat(outputs, dim=0).reshape(seq, -1)
    return torch.nn.functional.linear(attn, proj_w, proj_b)


def merger(x, prefix, reader, postshuffle_norm):
    norm_dim = HIDDEN * MERGE * MERGE if postshuffle_norm else HIDDEN
    if postshuffle_norm:
        x = layer_norm(x.reshape(-1, norm_dim), reader.t_of(f"{prefix}.norm.weight"), reader.t_of(f"{prefix}.norm.bias"))
    else:
        x = layer_norm(x, reader.t_of(f"{prefix}.norm.weight"), reader.t_of(f"{prefix}.norm.bias")).reshape(-1, HIDDEN * MERGE * MERGE)
    x = torch.nn.functional.linear(x, reader.t_of(f"{prefix}.linear_fc1.weight"), reader.t_of(f"{prefix}.linear_fc1.bias"))
    x = torch.nn.functional.gelu(x)  # exact erf gelu, as upstream's merger
    return torch.nn.functional.linear(x, reader.t_of(f"{prefix}.linear_fc2.weight"), reader.t_of(f"{prefix}.linear_fc2.bias"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "/Volumes/macextpro/llm-model/h3-flex-verify/ComfyUI/models/text_encoders/"
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        ),
    )
    parser.add_argument("--grids", type=int, nargs=3, action="append", default=[(1, 24, 40), (1, 8, 8)],
                        help="patch grids as 't h w'; repeat for several images")
    parser.add_argument("--seed", type=int, default=4321)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    reader = Reader(args.source)
    grids = [tuple(g) for g in args.grids]

    spans, cursor = [], 0
    for t, h, w in grids:
        spans.append((cursor, cursor + t * h * w))
        cursor += t * h * w
    seq = cursor

    patches = torch.randn(seq, 3 * TEMPORAL * PATCH * PATCH, generator=torch.Generator().manual_seed(args.seed)) * 0.5

    # patch embed: the Conv3d with stride == kernel as a matmul over flattened patches
    weight = reader.t_of("visual.patch_embed.proj.weight").reshape(HIDDEN, -1)
    x = patches @ weight.T + reader.t_of("visual.patch_embed.proj.bias")
    x = x + pos_embed_interpolate(reader.t_of("visual.pos_embed.weight"), grids)
    cos, sin = rope_tables(grids)

    deepstack_outputs = []
    for layer in range(DEPTH):
        prefix = f"visual.blocks.{layer}"
        normed = layer_norm(x, reader.t_of(f"{prefix}.norm1.weight"), reader.t_of(f"{prefix}.norm1.bias"))
        attn = attention(
            normed,
            reader.t_of(f"{prefix}.attn.qkv.weight"), reader.t_of(f"{prefix}.attn.qkv.bias"),
            reader.t_of(f"{prefix}.attn.proj.weight"), reader.t_of(f"{prefix}.attn.proj.bias"),
            cos, sin, spans,
        )
        x = x + attn
        normed = layer_norm(x, reader.t_of(f"{prefix}.norm2.weight"), reader.t_of(f"{prefix}.norm2.bias"))
        mlp = torch.nn.functional.linear(
            gelu_tanh(torch.nn.functional.linear(normed, reader.t_of(f"{prefix}.mlp.linear_fc1.weight"),
                                                 reader.t_of(f"{prefix}.mlp.linear_fc1.bias"))),
            reader.t_of(f"{prefix}.mlp.linear_fc2.weight"), reader.t_of(f"{prefix}.mlp.linear_fc2.bias"),
        )
        x = x + mlp
        if layer in DEEPSTACK_INDEXES:
            deepstack_outputs.append(merger(x, f"visual.deepstack_merger_list.{DEEPSTACK_INDEXES.index(layer)}", reader, True))

    merged = merger(x, "visual.merger", reader, False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"patches": patches.numpy(), "merged": merged.numpy(),
               "grids": np.array(grids, dtype=np.int64)}
    for index, feature in enumerate(deepstack_outputs):
        payload[f"deepstack_{index}"] = feature.numpy()
    np.savez_compressed(args.output, **payload)
    print(f"reference written: {args.output}")
    print(f"  seq {seq}, merged {tuple(merged.shape)} range [{merged.min():.3f}, {merged.max():.3f}]")


if __name__ == "__main__":
    sys.exit(main())
