# Agent guide

This repo is the disk-light MiniMax-H3 streaming video toolkit (Apple Silicon / MLX).
Before doing anything, read the skill that matches the task — they are the operational
manuals, kept current with the verified flag combinations:

- `skills/h3-video-setup/SKILL.md` — build the environment and fetch every model
  (one-shot `scripts/setup_models.sh`, mirror variable, verification)
- `skills/h3-video-generate/SKILL.md` — all generation modes, flag map, token budgets,
  long-run etiquette (fresh run dirs, detached runs, resume)
- `skills/h3-video-verify/SKILL.md` — output verification, fidelity metrics, resource
  deltas, the T2V byte-identity regression

Conventions: work inside a checkout with `.venv` from `scripts/install.command`; models live
under `--model-dir` (default `models/`, never committed); `runs/` holds resumable state.
Measured baselines: `BENCHMARKS.md`. Human docs: `README.md` / `README.zh-CN.md`.
