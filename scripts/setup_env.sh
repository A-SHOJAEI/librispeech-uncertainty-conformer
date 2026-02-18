#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"
GET_PIP_PATH="${ROOT_DIR}/.tmp-get-pip.py"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON_BIN} is not available." >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[setup] Creating virtualenv without pip at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "ERROR: virtualenv python missing: ${VENV_DIR}/bin/python" >&2
  exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  echo "[setup] Installing pip into virtualenv via get-pip.py"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "${GET_PIP_URL}" -o "${GET_PIP_PATH}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "${GET_PIP_URL}" -O "${GET_PIP_PATH}"
  else
    echo "ERROR: curl or wget is required to download get-pip.py" >&2
    exit 1
  fi

  "${VENV_DIR}/bin/python" "${GET_PIP_PATH}"
  rm -f "${GET_PIP_PATH}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip setuptools wheel
"${VENV_DIR}/bin/pip" install -r "${ROOT_DIR}/requirements.txt"

echo "[setup] Environment is ready at ${VENV_DIR}"
