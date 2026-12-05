#!/usr/bin/env bash
# Rebuild from the qualified inventory when supplied, then audit the committed lock.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
lock="$here/pylock.toml"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if (($# > 1)); then
	echo "usage: $0 [runtime-inventory.json]" >&2
	exit 2
fi
if (($# == 1)); then
	printf '%s  %s\n' "$(jq -er '.qualified.inventory_sha256' "$here/evidence.json")" "$1" |
		shasum -a 256 -c -
	jq -er '"Qualified image: \(.image), Python \(.python), \(.platform)/\(.machine)"' "$1"
	jq -e --slurpfile evidence "$here/evidence.json" '
		.distributions as $installed | $evidence[0] as $e |
		all($e.packages | to_entries[]; .key as $name | $installed[$name] as $d |
			.value.qualified_record_sha256 == $d.record_sha256 and
			(if $name == "setuptools" then $e.qualified.original_setuptools else .value end)
			.metadata_sha256 == $d.metadata_sha256)' "$1" >/dev/null || {
		echo "Qualified METADATA or RECORD digest differs from the receipt." >&2
		exit 1
	}
	# Constraints only restrict packages reached from the three requirements.
	jq -r '.distributions | to_entries[] | select(.key != "setuptools") |
		"\(.key)==\(.value.version)"' "$1" >"$tmp/constraints"
	echo 'setuptools==84.1.0' >>"$tmp/constraints"
	uv --no-config pip compile "$here/requirements.in" -c "$tmp/constraints" \
		--python-platform x86_64-manylinux_2_28 --python-version 3.12.1 \
		--only-binary :all: --default-index https://pypi.org/simple \
		--format pylock.toml --no-header --quiet -o "$tmp/pylock.toml"
	cmp "$tmp/pylock.toml" "$lock"
fi

# Read the repository's license policy so a changed gate also changes this check.
allowlist=$(sed -n 's/^add "license-check" ".* --licenses=\([^"]*\)"$/\1/p' "$here/../../run-gates.sh")
if [[ -z "$allowlist" ]]; then
	echo "Cannot read the license allowlist from run-gates.sh." >&2
	exit 2
fi
status=0
osv-scanner scan source -L "$lock" --licenses="$allowlist" --all-packages \
	--format=json --output-file "$tmp/osv.json" || status=$?
python3.12 -I "$here/../check_trainer_lock.py" --osv-report "$tmp/osv.json"
exit "$status"
