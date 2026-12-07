#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
export UV_CACHE_DIR="$PWD/.uv-cache" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
mode="${1:-verify}"
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  fetch) script=fetch_inputs.py ;;
  build) script=build_lineage.py ;;
  verify) script=verify_lineage.py ;;
  *) echo "Usage: $0 [fetch|build|verify] [arguments]" >&2; exit 2 ;;
esac
exec uv run --no-project --python 3.13 --with duckdb==2.0.1 python "$script" "$@"
