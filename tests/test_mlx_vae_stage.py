from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten

from h3stream.mlx_vae_stage import audio_decoder_lease, video_decoder_lease
from minimax_h3_mlx.audio_vae import AudioVAE, AudioVAEConfig
from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig


def test_video_decoder_axis_conversion(tmp_path: Path):
    cfg = VideoVAEConfig(
        latent_channels=4,
        block_out_channels=(32,),
        layers_per_block=1,
        spatial_downsample_factors=(2,),
        temporal_downsample_factors=(1,),
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_num_register_tokens=1,
        decoder_ffn_mult=2,
        clip_length=5,
        token_drop=0,
    )
    reference = VideoVAE(cfg)
    params = dict(tree_flatten(reference.parameters()))
    source = {"latents_mean": mx.zeros((4,), dtype=mx.float16), "latents_std": mx.ones((4,), dtype=mx.float16)}
    for name, value in params.items():
        if not (name.startswith("decoder.") or name.startswith("post_quant_conv.")):
            continue
        source[name] = value.transpose(0, 4, 1, 2, 3) if value.ndim == 5 else value
    source["decoder.mask_token"] = mx.zeros((1, 1, cfg.decoder_dim))
    path = tmp_path / "video.safetensors"
    mx.save_safetensors(str(path), source)
    with video_decoder_lease(str(path), config=cfg) as loaded:
        got = dict(tree_flatten(loaded.parameters()))
        for name, want in params.items():
            if name in source and name != "decoder.mask_token":
                mx.eval(got[name], want)
                assert float(mx.max(mx.abs(got[name] - want)).item()) == 0.0


def test_audio_decoder_axis_conversion(tmp_path: Path):
    cfg = AudioVAEConfig(
        encoder_dim=8,
        encoder_rates=(2,),
        latent_dim=32,
        latent_channels=4,
        num_attention_heads=2,
        decoder_dim=32,
        decoder_rates=(2,),
        decoder_kernel_sizes=(4,),
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1,),),
    )
    reference = AudioVAE(cfg)
    params = dict(tree_flatten(reference.parameters()))
    source = {"latents_mean": mx.zeros((4,), dtype=mx.float32), "latents_std": mx.ones((4,), dtype=mx.float32)}
    for name, value in params.items():
        if not (name.startswith("decoder.") or name.startswith("dec_in_proj.")):
            continue
        if name.endswith(".weight") and value.ndim == 3:
            value = value.transpose(2, 0, 1) if ".ups." in name else value.transpose(0, 2, 1)
        elif name.endswith(".alpha") and value.ndim == 3:
            value = value.transpose(0, 2, 1)
        source[name] = value
    path = tmp_path / "audio.safetensors"
    mx.save_safetensors(str(path), source)
    with audio_decoder_lease(str(path), config=cfg) as loaded:
        got = dict(tree_flatten(loaded.parameters()))
        for name, want in params.items():
            if name in source:
                mx.eval(got[name], want)
                assert float(mx.max(mx.abs(got[name] - want)).item()) == 0.0

