#!/bin/zsh
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
echo "安装完成。没有下载模型权重。"
echo "如需可选的 PyTorch MPS 基准，再运行：.venv/bin/python -m pip install -e '.[probe]'"
read -k 1 "?按任意键退出..."
