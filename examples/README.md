# Scenario examples

Runnable one-scenario-per-script wrappers around `h3stream generate`, carrying the validated
flag combinations from this machine's runs (see `BENCHMARKS.md`). All scripts take the model
directory as the first argument (default `models`) and run into `runs/<scenario>-<timestamp>`.

| Script | Scenario | Base |
|---|---|---|
| `01-t2v-640.zsh` | plain text-to-video | pi-H3 2-step + DWD |
| `02-first-frame.zsh` | FL2VA first-frame I2V | pi-H3 2-step + DWD |
| `03-first-last.zsh` | first + last keyframes | pi-H3 2-step + DWD |
| `04-reference-images.zsh` | 1–N reference images (Ref2VA rows) | Ref2VA partition base |
| `05-reference-audio.zsh` | reference audio (clean rows, t=1.0) | pi-H3 2-step + DWD |
| `06-refs-image-plus-audio.zsh` | reference images + audio together | Ref2VA partition base |
| `07-turbo-4step.zsh` | Turbo 4-step LoRA, uniform schedule | pinned base |
| `08-reference-768p.zsh` | reference image at 1344×768 | Ref2VA partition base |

Image/audio arguments are required where the scenario needs them. The scripts leave
`--text-tokens` at its default `auto`, which counts the prompt and every conditioning image
before the run and sizes the budget to fit — so lengthening a prompt or adding references needs
no edit. The earlier presets (384 / 512 / 640) only gated whether a run could start; the budget
is part of the saved request but never enters the computation, so the measured results in
`BENCHMARKS.md` are unaffected.
