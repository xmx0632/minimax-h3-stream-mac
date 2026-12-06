---
name: h3-video-generate
description: Generate videos with the H3 streaming toolkit in any mode - plain T2V, first-frame I2V, first+last keyframes, reference images (Ref2VA), reference audio, turbo LoRA, 768p. Includes flag combinations, token budgets, and long-run etiquette. Triggers: 生成视频, 出片, generate video, 文生视频, 首帧, 尾帧, 参考图, 音频参考, image to video, i2v, ref2va, turbo, 768p, 480p.
---

# H3 streaming video: generation modes

All modes run through one CLI, `.venv/bin/h3stream generate`. Ready-to-run wrappers per
scenario live in `examples/` (see its README); this skill is the flag map.

## Mode table

| Mode | Key flags | Base checkpoint (`--transformer`) | `--text-tokens` | Wall time* |
|---|---|---|---|---|
| T2V | (none) | `pih3_transformer_mlx_q4.safetensors` | 256 | 0.13 h |
| First frame | `--first-frame IMG` | same | 384 | 0.14 h |
| First + last | `--first-frame A --last-frame B` | same | 640 | 0.15 h |
| Reference images | `--reference-image R` (repeatable) | `pih3_ref2va_mlx_q4.safetensors` | ~450/image | 0.28 h @864×480 |
| Reference audio | `--reference-audio A.wav` (repeatable) | `pih3_transformer_mlx_q4...` | 384 | 0.14 h |
| Refs image+audio | both of the above | `pih3_ref2va_mlx_q4...` | ~640 | 0.28 h |
| Turbo 4-step | `--schedule uniform --steps 4 --lora models/turbo_lora_v4_600_ema.safetensors` (NO --dwd) | pinned base | 256 | ~0.5 h |
| 768p any mode | `--width 1344 --height 768` | as above | as above +0 | ~1.1 h |

*640×384 unless noted, 2-step `--schedule piflow --dwd --audio --seed 21`; full measured table
in `BENCHMARKS.md`.

## Rules and budgets

- 2-step DWD path needs all three: `--schedule piflow --dwd --transformer <pih3 base>`.
- Each reference/keyframe image adds `(height/32)*(width/32)+16` text tokens — raise
  `--text-tokens` accordingly or the run refuses to start (clear error message).
- Reference flags (`--reference-*`) cannot be combined with keyframe flags (`--first-frame`/
  `--last-frame`). Reference images and reference audios combine freely.
- Always end the command with `--i-understand-experimental`.

## Long-run etiquette (learned the hard way)

- Detach long runs: `nohup caffeinate -is <command> > run.log 2>&1 &` — keeps the Mac awake.
- Use a FRESH `--run-dir` for every new request; a failed attempt leaves `state.json` that
  rejects a different request in the same dir ("existing run state belongs to a different
  request"). To retry identically, re-run the exact same command (resume is automatic).
- Progress hides in stdout buffering: poll the run dir (`text_condition*.npz` = text phase
  done; `latents-step-XXXX.npz` per completed step) instead of trusting the log tail.
- Keep the machine quiet during DiT steps; one generation at a time on 16 GB.
- Verify the output: `ffprobe -v error -show_entries format=duration:stream=codec_type,width,height output.mp4`.

## Six-segment prompt convention (best reference fidelity)

For character work: subject_definitions → summary → retention_analysis → detailed_description
→ overall_soundscape → non_diegetic_music, dialogue as `<d>[中文] 台词。</d>`. Plain prompts work
everywhere; this convention is what the Ref2VA partition was tuned for.
