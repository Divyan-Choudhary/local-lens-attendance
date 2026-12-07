#!/bin/zsh
set -eu
cd "${0:A:h}"
"../LocalLens/backend/.venv/bin/python" app.py
