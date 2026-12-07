#!/bin/sh
# Use an existing environment. Do not install packages or create a cache.
set -eu
case ${1:-} in
    history_inputs.py|build_history.py|verify_history.py) script=$1; shift ;;
    *) echo "Usage: sh history_python.sh {history_inputs.py|build_history.py|verify_history.py} [args...]" >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [ -n "${HISTORY_PYTHON:-}" ]; then
    py=$HISTORY_PYTHON
else
    cache="$HOME/.cache/uv/archive-v0"
    py="$cache/oxDqDilhsr5W6hDpiEH8b/bin/python"
    export PYTHONPATH="$cache/UwZpeJd_AkLmHdAM5ZDFJ:$cache/DA53hLiuIYZjllRu:$cache/rG8YXmDAWr5vPdht"
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$py" -B "$root/$script" "$@"
