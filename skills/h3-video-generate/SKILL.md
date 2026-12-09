---
name: h3-video-generate
description: "Generate videos with the H3 streaming toolkit in any mode - plain T2V, first-frame I2V, first+last keyframes, reference images (Ref2VA), reference audio, turbo LoRA, 768p. Includes flag combinations, token budgets, long-run etiquette, and keeping speech-free shots free of whispered voices. Triggers: 生成视频, 出片, generate video, 文生视频, 首帧, 尾帧, 参考图, 音频参考, image to video, i2v, ref2va, turbo, 768p, 480p, 耳语, whisper."
---

# H3 streaming video: generation modes

All modes run through one CLI, `.venv/bin/h3stream generate`. Ready-to-run wrappers per
scenario live in `examples/` (see its README); this skill is the flag map.

## Mode table

| Mode | Key flags | Base checkpoint (`--transformer`) | `auto` budget* | Wall time** |
|---|---|---|---|---|
| T2V | (none) | `pih3_transformer_mlx_q4.safetensors` | 256 | 0.13 h |
| First frame | `--first-frame IMG` | same | 320 | 0.14 h |
| First + last | `--first-frame A --last-frame B` | same | 512 | 0.15 h |
| Reference images | `--reference-image R` (repeatable) | `pih3_ref2va_mlx_q4.safetensors` | 448 for one 864×480 image (about 414 rows more per extra image) | 0.28 h @864×480 |
| Reference audio | `--reference-audio A.wav` (repeatable) | `pih3_transformer_mlx_q4...` | 256 | 0.14 h |
| Refs image+audio | both of the above | `pih3_ref2va_mlx_q4...` | 448 | 0.28 h |
| Turbo 4-step | `--schedule uniform --steps 4 --lora models/turbo_lora_v4_600_ema.safetensors` (NO --dwd) | pinned base | 256 | ~0.5 h |
| 768p any mode | `--width 1344 --height 768` | as above | same as the mode (canvas size does not count) | ~1.1 h |

*What `--text-tokens auto` picks for the `examples/` inputs (12–19-token prompts, an 864×480
reference image); a longer prompt or a larger image raises it. See "Token budgets" below.
**640×384 unless noted, 2-step `--schedule piflow --dwd --audio --seed 21`; full measured table
in `BENCHMARKS.md`.

## Rules and budgets

- 2-step DWD path needs all three: `--schedule piflow --dwd --transformer <pih3 base>`.
- Leave `--text-tokens` at `auto`. Every keyframe or reference image adds text-encoder rows on
  top of the prompt, and `auto` counts them (next section).
- Reference flags (`--reference-*`) cannot be combined with keyframe flags (`--first-frame`/
  `--last-frame`). Reference images and reference audios combine freely.
- Always end the command with `--i-understand-experimental`.

## Token budgets (`--text-tokens auto` by default)

- The budget caps the text-encoder rows a run may emit: the prompt's own tokens, plus for each
  keyframe/reference image a `<Picture n>:` label (6 tokens) and `(resized height/32) *
  (resized width/32)` vision tokens (243 rows for 640×384, 408 for 864×480), plus a 5-token
  `<Audio n>:` label per reference audio.
- `auto` counts all of that before anything loads, then sets the budget to the next multiple of
  64, never below 256 or above 2048. A long prompt or more references needs no flag.
- Check what it decided in the log line `文字预算（--text-tokens auto）：实际需要 N token …
  预算设为 B`, or ahead of time with `h3stream plan --model-dir models <flags> --json`
  (the `text_tokens` object).
- An explicit integer (`--text-tokens 384`) is a strict cap: a request that needs more is
  refused before the text encoder starts. Pass one only to enforce a cap. Before `auto` existed
  a 302-token recitation prompt (the seven-element cinematography wording plus a spoken line and
  an audio description) was refused against the 256 default in an unattended run and needed a
  manual fix. Prompts of that kind run about 280–300 tokens, so never hardcode a budget around
  one.
- Above 2048 rows (huge or many references) the run refuses to start, and the error names the
  largest size each image can keep at its aspect ratio. Use smaller images, fewer references or
  a shorter prompt; no flag raises the cap.
- Reference images dominate the count: a 1672×941 image is 1,511 rows. Two of them plus a
  six-segment prompt (measured 410–640 tokens) need about 3,650, far past the cap, so size
  references before the run. With a 600-token prompt two 16:9 references fit up to about
  1088×608 each; one fits at 1672×941. The old 256 default never fit a Ref2VA run at all.
- `plan` and `prepare` work without models: if `tokenizer.json` is missing they keep 256 and say
  so. Pass `--model-dir` to get the real number.
- The resolved budget is part of the saved request. To resume a run started with an explicit
  `--text-tokens N`, re-run that exact command; `auto` may pick a different number and the run
  dir then rejects it as a different request.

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

## Native-audio whisper hallucination (speech-free shots)

- A shot whose audio should be ambience only can still come out with breathy whispering under
  it. A single `no speech` in the audio line does not prevent this.
- Prevent it with an explicit enumeration in the audio description: `no speech, no whispering,
  no voices, no murmuring, no human vocal sounds of any kind`.
- Verify instead of assuming: transcribe the segment with faster-whisper. Any transcribed text in
  a speech-free shot means whispering is present (seen: a whole whispered phrase on one seed, a
  two-character fragment on another).
- Cure by regenerating that shot with the enumeration and a new seed, then transcribing again.
  Judge any remaining near-silent fragment by ear before re-rolling once more.
