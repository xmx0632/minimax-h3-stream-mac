# Contributing

English | [简体中文](CONTRIBUTING.zh-CN.md)

Thank you for your interest in MiniMax H3 Stream Mac.

## Development setup

```bash
git clone https://github.com/AIXF666/minimax-h3-stream-mac.git
cd minimax-h3-stream-mac
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
```

## Contribution rules

- Do not commit model weights, generated videos, run checkpoints, or personal environment files.
- Do not commit API keys, access tokens, cookies, or other secrets.
- Add regression tests when changing inference math, tensor layouts, frame geometry, or media muxing.
- Performance claims must identify the chip, unified memory, resolution, frame count, step count, and
  relevant software versions.
- Do not present measurements from one device as a guarantee for every Mac.

## Pull requests

A pull request should explain:

- What changed
- Why the change is needed
- User-facing and compatibility impact
- Automated and real-weight validation performed
- Whether the change affects MiniMax H3, PipeNetwork, or another third-party license

## Models and licenses

The project code is MIT-licensed, but MiniMax H3 weights use a separate Community License
Agreement. Contributions must not add model weights to this repository or remove third-party
copyright notices, NOTICE files, or modification records.
