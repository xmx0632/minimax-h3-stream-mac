#!/bin/zsh
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "尚未安装环境。先运行：${PROJECT_DIR}/scripts/install.command"
  read -k 1 "?按任意键退出..."
  exit 1
fi
cd "${PROJECT_DIR}"
"${PYTHON_BIN}" -m h3stream doctor --model-dir "${PROJECT_DIR}/models"
echo
"${PYTHON_BIN}" -m h3stream plan
echo
read -k 1 "?检查完成，按任意键退出..."

