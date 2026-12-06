---
name: h3-video
description: Umbrella skill for the MiniMax-H3 streaming video toolkit - routes to the detailed setup, generation, and verification skills in skills/. Triggers: 生成视频, 搭建环境, 验证, h3 video, video generation, setup models.
---

# H3 video toolkit (router)

The full operational manuals are maintained in the repo's `skills/` directory — read the one
that matches the task and follow it verbatim:

- Setup (install + all model downloads + mirror): `skills/h3-video-setup/SKILL.md`
- Generation (every mode's flags, budgets, run etiquette): `skills/h3-video-generate/SKILL.md`
- Verification (ffprobe, PSNR, marker signatures, regressions): `skills/h3-video-verify/SKILL.md`

Quick orientation: `examples/` has runnable per-scenario scripts, `BENCHMARKS.md` holds the
measured cost of every mode, and `AGENTS.md` states the repo conventions.
