#!/bin/zsh
set -eu
cd -- "${0:A:h}/../../.."
# Берём только локальные пакеты. Не используем профили, токены и хранилище основного приложения.
unset PYTHONHOME NODE_OPTIONS NODE_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/scripts"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:${PATH}"
demo_python=''
for candidate in "$PWD/tmp/review-ui/venv/bin/python" "$PWD/.venv/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python" python3.13; do
  if "$candidate" -c 'import sys, uvicorn, fastapi, onnx, scipy, pyarrow, onnxruntime; assert sys.version_info[:2] == (3, 13)' 2>/dev/null; then
    demo_python=$candidate
    break
  fi
done
if [[ -z "$demo_python" ]]; then
  print -u2 'Нужен Python 3.13 с зависимостями requirements.lock. См. README.md в папке демонстрации.'
  exit 1
fi
export NODE=node
if ! command -v node >/dev/null || ! node -e 'require("playwright")' 2>/dev/null; then
  print -u2 'Нужны Node.js, Playwright и Google Chrome. Открой README.md в папке демонстрации.'
  exit 1
fi
exec "$demo_python" -u -B docs/evidence/24-review-ui/demo.py "$@"
