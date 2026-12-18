#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [[ -z "$VIRTUAL_ENV" && -d "$HOME/.local/share/yeast-talk/ysci" ]]; then
  export PYTHONPATH="$HOME/.local/share/yeast-talk/ysci:${PYTHONPATH:-}"
fi
echo 'Open http://127.0.0.1:8765/'
exec python3 present.py
