"""Check OSV coverage or attest the isolated Arm A interpreter before GPU submission."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import re
import sys
import sysconfig
import tomllib
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

_LOCK_DIR = Path(__file__).with_name("arm-a-trainer")


def _check_package_list(expected: list[str], actual: list[str]) -> None:
    wanted, found = Counter(expected), Counter(actual)
    if wanted != found:
        missing = sorted((wanted - found).elements())
        extra = sorted((found - wanted).elements())
        message = f"Package list differs: missing={missing}, unexpected={extra}."
        raise ValueError(message)


def _scan_findings(pins: dict[str, str], report: Path) -> dict[str, Any]:
    packages = [p for r in json.loads(report.read_bytes())["results"] for p in r["packages"]]
    _check_package_list(
        [f"PyPI {name}=={version}" for name, version in pins.items()],
        [
            f"{p['package']['ecosystem']} {p['package']['name']}=={p['package']['version']}"
            for p in packages
        ],
    )
    if any(not p.get("licenses") for p in packages):
        message = "The OSV report is missing license data."
        raise ValueError(message)
    return {
        "scanned": len(packages),
        "advisories": {
            p["package"]["name"]: [v["id"] for v in p["vulnerabilities"]]
            for p in packages
            if p.get("vulnerabilities")
        },
        "license_violations": {
            p["package"]["name"]: p["license_violations"]
            for p in packages
            if p.get("license_violations")
        },
    }


def _check_installed_metadata(
    pins: dict[str, str],
    metadata_hashes: dict[str, str],
    installed: Iterable[metadata.Distribution],
) -> None:
    actual = []
    for dist in installed:
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        actual.append(f"{name}=={dist.version}")
        if name in metadata_hashes:
            text = dist.read_text("METADATA")
            if text is None or hashlib.sha256(text.encode()).hexdigest() != metadata_hashes[name]:
                message = f"{name} has different wheel metadata."
                raise ValueError(message)
    _check_package_list(list(pins), list(metadata_hashes))
    _check_package_list([f"{name}=={v}" for name, v in pins.items()], actual)


def site_packages_sha256(directory: Path) -> str:
    """Hash installed paths and file bytes; an installer's RECORD contains machine-local paths."""
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            message = f"Unexpected symbolic link in the training environment: {path}"
            raise ValueError(message)
        if not path.is_file():
            continue
        relative = path.relative_to(directory)
        if path.parent.parent == directory and relative.match("*.dist-info/RECORD"):
            continue
        digest.update(relative.as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _verify_trainer_files(
    site: Path,
    pins: dict[str, str],
    evidence: dict[str, Any],
    installed: Iterable[metadata.Distribution],
) -> str:
    _check_installed_metadata(
        pins, {n: p["metadata_sha256"] for n, p in evidence["packages"].items()}, installed
    )
    site_sha256 = site_packages_sha256(site)
    if site_sha256 != evidence["site_packages_sha256"]:
        message = "Installed trainer file bytes differ from the hash-verified wheels."
        raise ValueError(message)
    return site_sha256


def _runtime_receipt(pins: dict[str, str], evidence: dict[str, Any]) -> dict[str, str]:
    qualified = evidence["qualified"]
    if (sys.platform, platform.machine(), platform.python_version(), sys.implementation.name) != (
        "linux",
        "x86_64",
        qualified["python"],
        "cpython",
    ):
        message = "Use the locked x86_64 Linux CPython interpreter."
        raise ValueError(message)
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.prefix == sys.base_prefix:
        message = "Run the trainer virtual environment's python with -I -B."
        raise ValueError(message)
    cfg = (Path(sys.prefix) / "pyvenv.cfg").read_text().lower().splitlines()
    if "include-system-site-packages = false" not in cfg:
        message = "The trainer virtual environment must exclude system packages."
        raise ValueError(message)
    site = Path(sysconfig.get_path("purelib"))
    if site != Path(sysconfig.get_path("platlib")) or not site.is_relative_to(sys.prefix):
        message = "The trainer packages must share one virtual environment directory."
        raise ValueError(message)
    site_sha256 = _verify_trainer_files(site, pins, evidence, metadata.distributions())
    torch = importlib.import_module("torch")
    if (torch.__version__, torch.version.cuda) != (qualified["torch_runtime"], "13.0"):
        message = f"Unexpected Torch build: {torch.__version__}, CUDA {torch.version.cuda}."
        raise ValueError(message)
    tensors = importlib.import_module("safetensors.torch")
    if tensors.load(tensors.save({"x": torch.tensor([1])}))["x"].numpy().item() != 1:
        message = "CPU tensor round trip through safetensors and NumPy failed."
        raise ValueError(message)
    return {
        "check": "runtime",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "cuda_build": str(torch.version.cuda),
        "site_packages_sha256": site_sha256,
    }


def main() -> None:
    """Compare an OSV report, staged wheel files, or the live interpreter with the trainer lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--osv-report", type=Path)
    mode.add_argument("--staged-site", type=Path)
    mode.add_argument("--runtime", action="store_true")
    args = parser.parse_args()
    lock = (_LOCK_DIR / "pylock.toml").read_bytes()
    digest = hashlib.sha256(lock).hexdigest()
    evidence = json.loads((_LOCK_DIR / "evidence.json").read_bytes())
    if digest != evidence["lock_sha256"]:
        parser.exit(1, "Lock digest differs from the recorded wheel evidence.\n")
    pins = {p["name"]: p["version"] for p in tomllib.loads(lock.decode())["packages"]}
    if args.runtime:
        result: dict[str, Any] = _runtime_receipt(pins, evidence)
    elif args.staged_site is not None:
        site = args.staged_site
        staged = metadata.distributions(path=[str(site)])
        result = {
            "check": "staged_wheel_files",
            "site_packages_sha256": _verify_trainer_files(site, pins, evidence, staged),
        }
    else:
        result = _scan_findings(pins, args.osv_report)
    sys.stdout.write(json.dumps({"lock_sha256": digest, **result}, indent=2, sort_keys=True) + "\n")
    if result.get("license_violations") or result.get("advisories"):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
