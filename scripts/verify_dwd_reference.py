#!/usr/bin/env python
"""Torch reference evaluation of the pi-H3 DWD head for cross-checking the MLX port.

Runs in the ComfyUI venv (torch available; reads the adapter read-only). Transliterates
ComfyUI-piFlow's ``NonCausalViT3DDecoder._build_geometry`` + ``SolH3DWDHead`` +
``MiniMaxH3DWD.decode`` with plain torch ops: same window tiling, same window-local rope,
same block-global attention, same output framing. The int8 + ConvRot weights are
dequantized with the verified formula (per-channel scale, then the regular Hadamard).

Writes features + t_emb + output pixels to an .npz for the MLX side to compare against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

PATCH, PATCH_T, OUT_CH = 16, 4, 3
FRAMES_TO_TRIM = 3
COLOR_MEAN = (-0.03, -0.088, -0.188)
COLOR_STD = (0.458, 0.448, 0.45)
WINDOW, TBLOCK, TIME_SHIFT = 16, 5, 2
NUM_GLOBAL = 5
EPS = 1e-5


def build_hadamard256():
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h, size = h4, 4
    while size < 256:
        h = torch.kron(h, h4)
        size *= 4
    return (h / size**0.5).float()


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


NP_OF = {"F32": np.float32, "F16": np.float16, "I8": np.int8, "U8": np.uint8}


class Reader:
    def __init__(self, path):
        self.path = path
        self.header, self.data_start = read_header(path)
        self.map = np.memmap(path, dtype=np.uint8, mode="r")

    def has(self, name):
        return name in self.header

    def np_of(self, name):
        info = self.header[name]
        lo, hi = info["data_offsets"]
        start = self.data_start + lo
        return np.asarray(self.map[start : self.data_start + hi]).view(NP_OF[info["dtype"]]).reshape(info["shape"]).copy()

    def t_of(self, name):
        return torch.from_numpy(self.np_of(name))

    def dequant(self, name, H):
        w = self.t_of(f"{name}.weight").float() * self.t_of(f"{name}.weight_scale").float()
        out_f, in_f = w.shape
        w = w.reshape(out_f, in_f // 256, 256) @ H
        return w.reshape(out_f, in_f)


def spans(n, shift, size):
    edges = ((max(i * size - shift, 0), min((i + 1) * size - shift, n)) for i in range(-(-(n + shift) // size)))
    return [(lo, hi) for lo, hi in edges if hi > lo]


def rms_unaffine(x, eps=EPS):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def rms_affine(x, weight, eps=EPS):
    return rms_unaffine(x, eps) * weight.to(x.dtype)


def rope_cos_sin(ids, theta=100.0):
    # ids: [rows, 3] in [-1, 1]; 8 freqs per axis, split-half duplicated -> 48 channels
    dim = 48
    inv = 1.0 / theta ** torch.arange(0, 1, 2 * 3 / dim, dtype=torch.float32)
    angles = 2 * torch.pi * ids.float()[..., None] * inv
    angles = torch.cat([angles.reshape(-1, 3 * 8), angles.reshape(-1, 3 * 8)], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: [rows, heads, dh]; rotate first 48 channels, split-half
    rotary = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary], x[..., rotary:]
    half = rotary // 2
    a, b = x_rot[..., :half], x_rot[..., half:]
    rot = torch.cat([-b, a], dim=-1)
    out = x_rot * cos[:, None, :].to(x.dtype) + rot * sin[:, None, :].to(x.dtype)
    return torch.cat([out, x_pass], dim=-1) if x_pass.shape[-1] else out


def attention(q, k, v, heads):
    # q: [rows, heads, dh]; k/v the same; returns [rows, heads * dh]
    rows = q.shape[0]
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return out.transpose(0, 1).reshape(rows, -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--T", type=int, default=6)
    parser.add_argument("--H2", type=int, default=3)  # DiT token grid; Sol grid is doubled
    parser.add_argument("--W2", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    reader = Reader(args.adapter)
    H = build_hadamard256()
    T, H2, W2 = args.T, args.H2, args.W2
    H_, W_ = 2 * H2, 2 * W2
    dim, heads, dh = 2048, 32, 64

    weights = {}
    weights["dwd_norm_out.linear.weight"] = reader.t_of("dwd_norm_out.linear.weight").float()
    weights["dwd_norm_out.linear.bias"] = reader.t_of("dwd_norm_out.linear.bias").float()
    weights["feature_expand.weight"] = reader.t_of("dwd_pixel_refiner.feature_expand.weight").float()
    weights["feature_expand.bias"] = reader.t_of("dwd_pixel_refiner.feature_expand.bias").float()
    weights["register_tokens"] = reader.t_of("dwd_pixel_refiner.register_tokens").float()
    weights["first_frame_proj_out.weight"] = reader.t_of("dwd_pixel_refiner.first_frame_proj_out.weight").float()
    weights["first_frame_proj_out.bias"] = reader.t_of("dwd_pixel_refiner.first_frame_proj_out.bias").float()
    weights["proj_out.weight"] = reader.t_of("dwd_pixel_refiner.proj_out.weight").float()
    weights["proj_out.bias"] = reader.t_of("dwd_pixel_refiner.proj_out.bias").float()
    weights["norm_out.weight"] = reader.t_of("dwd_pixel_refiner.norm_out.weight").float()
    weights["norm_out.bias"] = reader.t_of("dwd_pixel_refiner.norm_out.bias").float()
    for b in range(8):
        p = f"dwd_pixel_refiner.blocks.{b}"
        weights[f"blocks.{b}.norm1.weight"] = reader.t_of(f"{p}.norm1.weight").float()
        weights[f"blocks.{b}.norm2.weight"] = reader.t_of(f"{p}.norm2.weight").float()
        weights[f"blocks.{b}.scale1"] = reader.t_of(f"{p}.scale1").float()
        weights[f"blocks.{b}.scale2"] = reader.t_of(f"{p}.scale2").float()
        for part in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"):
            weights[f"blocks.{b}.{part}.weight"] = reader.dequant(f"{p}.{part}", H)
            weights[f"blocks.{b}.{part}.bias"] = reader.t_of(f"{p}.{part}.bias").float()

    # random inputs, recorded for the MLX side
    features = torch.randn(T * H2 * W2, 5376, generator=torch.Generator().manual_seed(args.seed)) * 0.5
    t_emb = torch.randn(8, generator=torch.Generator().manual_seed(args.seed + 1)) * 0.5

    # dwd_norm_out: affine-free layer norm modulated by linear(silu(t_emb))
    h = torch.nn.functional.linear(torch.nn.functional.silu(t_emb), weights["dwd_norm_out.linear.weight"],
                                   weights["dwd_norm_out.linear.bias"])
    scale, shift = h[..., :5376], h[..., 5376:]
    x = features.float()
    x = torch.nn.functional.layer_norm(x, (5376,), eps=EPS) * (1 + scale) + shift

    # geometry
    nb = -(-T // TBLOCK)
    block_latents = [min(T, (b + 1) * TBLOCK) - b * TBLOCK for b in range(nb)]
    token_offsets, cursor = [], 0
    for n_b in block_latents:
        token_offsets.append(cursor)
        cursor += n_b * H_ * W_ + NUM_GLOBAL
    token_rows = np.empty((T, H_, W_), dtype=np.int64)
    for t in range(T):
        b = t // TBLOCK
        token_rows[t] = token_offsets[b] + (t - b * TBLOCK) * H_ * W_ + np.arange(H_ * W_).reshape(H_, W_)
    global_rows = np.array([token_offsets[b] + block_latents[b] * H_ * W_ + np.arange(NUM_GLOBAL) for b in range(nb)])

    dump = {"x_normout": x.numpy(), "h_lin": h.detach().numpy(), "t_emb_used": t_emb.numpy(),
            "normonly": torch.nn.functional.layer_norm(features.float(), (5376,), eps=EPS).numpy(),
            "W_dwd": weights["dwd_norm_out.linear.weight"].numpy(),
            "silu_dwd": torch.nn.functional.silu(t_emb).numpy()}
    frames = x.reshape(T, H2 * W2, -1)
    segments = []
    for b in range(nb):
        n_b = block_latents[b]
        f = frames[b * TBLOCK : b * TBLOCK + n_b]
        e = torch.nn.functional.linear(f, weights["feature_expand.weight"], weights["feature_expand.bias"])
        e = e.reshape(n_b, H2, W2, 2, 2, dim).permute(0, 1, 3, 2, 4, 5).reshape(n_b * H_ * W_, dim)
        g = torch.cat([weights["register_tokens"][0], torch.zeros(1, dim)], 0)
        segments.append(torch.cat([e, g], 0))

    dump["seg_expand"] = np.stack([s_.numpy()[:5] for s_ in segments])
    for layer in range(8):
        parity = layer % 2
        t_shift, s_shift = (0, 0) if parity == 0 else (TIME_SHIFT, WINDOW // 2)
        ids = np.zeros((cursor, 3), dtype=np.float32)
        t_axis = ((np.arange(T) + t_shift) % TBLOCK + 0.5) / TBLOCK * 2 - 1
        y_axis = ((np.arange(H_) + s_shift) % WINDOW + 0.5) / WINDOW * 2 - 1
        w_axis = ((np.arange(W_) + s_shift) % WINDOW + 0.5) / WINDOW * 2 - 1
        grid = np.stack(np.meshgrid(t_axis, y_axis, w_axis, indexing="ij"), -1)
        ids[token_rows.reshape(-1)] = grid.reshape(-1, 3)
        cos, sin = rope_cos_sin(torch.from_numpy(ids))

        q_all, k_all, v_all = [], [], []
        for b, segment in enumerate(segments):
            normed = rms_affine(segment, weights[f"blocks.{layer}.norm1.weight"])
            qkv = torch.nn.functional.linear(normed, weights[f"blocks.{layer}.attn.to_qkv.weight"],
                                             weights[f"blocks.{layer}.attn.to_qkv.bias"])
            qkv = qkv.reshape(-1, heads, 3, dh)
            q_all.append(qkv[:, :, 0]); k_all.append(qkv[:, :, 1]); v_all.append(qkv[:, :, 2])
        q_all = apply_rope(rms_unaffine(torch.cat(q_all)), cos, sin)
        k_all = apply_rope(rms_unaffine(torch.cat(k_all)), cos, sin)
        v_all = torch.cat(v_all)
        if layer == 0:
            dump["q_rope_l0"] = q_all[:5].numpy()
            dump["v_l0"] = v_all[:5].numpy()

        outs = [torch.zeros(seg.shape[0], dim) for seg in segments]
        segment_starts = np.cumsum([0] + [s.shape[0] for s in segments])
        for t_lo, t_hi in spans(T, t_shift, TBLOCK):
            blocks = sorted({t_lo // TBLOCK, (t_hi - 1) // TBLOCK})
            gk = np.concatenate([global_rows[b] for b in blocks])
            for y_lo, y_hi in spans(H_, s_shift, WINDOW):
                for x_lo, x_hi in spans(W_, s_shift, WINDOW):
                    q_rows = token_rows[t_lo:t_hi, y_lo:y_hi, x_lo:x_hi].reshape(-1)
                    k_rows = np.concatenate([q_rows, gk])
                    out = attention(q_all[q_rows], k_all[k_rows], v_all[k_rows], heads)
                    for i, row in enumerate(q_rows.tolist()):
                        seg_index = int(np.searchsorted(segment_starts, row, side="right")) - 1
                        outs[seg_index][row - token_offsets[seg_index]] = out[i]
        # global rows: attend to their whole block
        for b, segment in enumerate(segments):
            rows = segment.shape[0]
            start = token_offsets[b]
            gq = q_all[start + rows - NUM_GLOBAL : start + rows]
            gout = attention(gq, k_all[start : start + rows], v_all[start : start + rows], heads)
            outs[b][rows - NUM_GLOBAL :] = gout

        new_segments = []
        for b, segment in enumerate(segments):
            o = torch.nn.functional.linear(outs[b], weights[f"blocks.{layer}.attn.to_out.weight"],
                                           weights[f"blocks.{layer}.attn.to_out.bias"])
            x2 = segment + o * weights[f"blocks.{layer}.scale1"]
            h2 = rms_affine(x2, weights[f"blocks.{layer}.norm2.weight"])
            ff = torch.nn.functional.linear(h2, weights[f"blocks.{layer}.ff.w1.weight"], weights[f"blocks.{layer}.ff.w1.bias"])
            gate, up = ff[..., :ff.shape[-1] // 2], ff[..., ff.shape[-1] // 2 :]
            inner = torch.nn.functional.silu(gate) * up
            o2 = torch.nn.functional.linear(inner, weights[f"blocks.{layer}.ff.w2.weight"], weights[f"blocks.{layer}.ff.w2.bias"])
            new_segments.append(x2 + o2 * weights[f"blocks.{layer}.scale2"])
        segments = new_segments
        dump[f"seg_l{layer}"] = np.stack([s_.numpy()[:5] for s_ in segments])

    pieces = []
    for b, segment in enumerate(segments):
        n_b = block_latents[b]
        y = torch.nn.functional.layer_norm(segment[: n_b * H_ * W_], (dim,),
                                           weights["norm_out.weight"], weights["norm_out.bias"], EPS)
        y = y.reshape(n_b, H_, W_, dim)
        first = torch.nn.functional.linear(y[:1], weights["first_frame_proj_out.weight"], weights["first_frame_proj_out.bias"])
        first = first.reshape(H_, W_, OUT_CH, PATCH_T - FRAMES_TO_TRIM, PATCH, PATCH).permute(3, 2, 0, 4, 1, 5).reshape(PATCH_T - FRAMES_TO_TRIM, OUT_CH, H_ * PATCH, W_ * PATCH)
        block_pieces = [first]
        if n_b > 1:
            rest = torch.nn.functional.linear(y[1:], weights["proj_out.weight"], weights["proj_out.bias"])
            rest = rest.reshape(n_b - 1, H_, W_, OUT_CH, PATCH_T, PATCH, PATCH).permute(0, 4, 3, 1, 5, 2, 6).reshape((n_b - 1) * PATCH_T, OUT_CH, H_ * PATCH, W_ * PATCH)
            block_pieces.append(rest)
        pieces.append(torch.cat(block_pieces))

    pixels = torch.cat(pieces)
    mean = torch.tensor(COLOR_MEAN).view(1, -1, 1, 1)
    std = torch.tensor(COLOR_STD).view(1, -1, 1, 1)
    pixels = (pixels * std + mean).clamp(-1, 1)
    pixels01 = ((pixels + 1) * 0.5).permute(0, 2, 3, 1).numpy()  # (F, Hp, Wp, 3)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        features=features.numpy(),
        t_emb=t_emb.numpy(),
        pixels=pixels01,
        **dump,
        T=np.int64(T), H2=np.int64(H2), W2=np.int64(W2),
    )
    print(f"reference written: {args.output}  pixels {pixels01.shape} range [{pixels01.min():.3f}, {pixels01.max():.3f}]")


if __name__ == "__main__":
    sys.exit(main())
