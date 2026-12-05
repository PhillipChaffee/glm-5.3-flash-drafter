# Arm A trainer wheel lock

The license check blocks H200 training and validation. On December 5, 2026,
OSV-Scanner 2.5.1 checked all 31 package versions in [the lock](pylock.toml).
It reported no known advisories and 20 license violations. The [audit receipt](evidence.json)
lists each finding and the package that requires each wheel.

The [native reader](../modal_workers/native_capture.py) uses safetensors and
PyTorch. The [trainer and evaluator](../modal_workers/stage3_train.py) use
PyTorch for the drafter. The [checkpoint](../modal_workers/stage3_checkpoint.py)
and [shared initialization](../modal_workers/stage3_runtime.py) use NumPy to
hash tensor bytes. On x86_64 Linux, these three packages require 28 others.
That count includes the CUDA libraries that `torch` requests through
`cuda-toolkit` extras.

## Why the qualified image does not pass

The CPU preflight recorded 231 distributions on the image identified by the
inventory digest in the receipt.
It ran CPython 3.12.1. The installed `torch==2.14.0` metadata matches the
Linux wheel from the [PyPI release](https://pypi.org/project/torch/2.14.0/).
The imported module reported `2.14.0+cu130`. The wheel identifies CUDA 13.0
in `torch/version.py`.

For all 31 original versions, the SHA-256 of the published wheel's `METADATA`
matched the installed metadata. The original `setuptools==80.10.2` failed two
advisory groups: `GHSA-h35f-9h28-mq5c` and `GHSA-xmj3-9gf7-h52w`.
The lock changes only `setuptools`, to `84.1.0`. The receipt preserves the
original inventory digest and each installed `RECORD` digest. Those digests
identify the preflight records. They do not verify the original image's file bytes.
The other 200 distributions in the capture image were outside this audit.

| License finding | Evidence in the locked wheels |
| --- | --- |
| PyTorch | Its license expression includes `BSL-1.0` and `Apache-2.0 WITH LLVM-exception`. The repository allowlist has neither. |
| 14 NVIDIA distributions | All 14 declare proprietary terms in `License` or `License-Expression`. The cuBLAS wheel includes the CUDA end user license agreement. The cuDNN and cuSPARSELt wheels include NVIDIA SDK agreements. NCCL declares proprietary terms but ships a BSD-style notice. Its binary needs a license determination. |
| NumPy | The Linux wheel's `numpy-2.3.5.dist-info/LICENSE.txt` includes `Zlib`, `BSD-3-Clause-Open-MPI`, `GPL-3.0-or-later WITH GCC-exception-3.1` and `LGPL-2.1-or-later`. |
| `cuda-toolkit` | This wheel contains dependency metadata. It supplies no license file or license declaration. OSV reports `UNKNOWN`. |
| Jinja2, safetensors and SymPy | OSV reports `non-standard`. Their wheel notices include BSD-3-Clause, Apache-2.0, and BSD/MIT terms, respectively. |

An isolated install still contains these wheels. Production needs a license
determination for the unresolved binaries and terms, or different wheels that
pass the existing policy. The package scans do not separately audit the
interpreter, base operating system, driver, or libraries bundled inside wheels.

## Reproduce the audit

From the repository root, run:

```sh
./gpu/arm-a-trainer/audit.sh
```

To reproduce the lock as well, pass the qualified `runtime-inventory.json` as
the only argument. The script checks the inventory digest, resolves the three
roots with uv 0.11.3, and compares the result byte for byte. It uses the
license allowlist from `run-gates.sh`. Either a finding or an incomplete scan
returns a nonzero exit code. To run the advisory check alone:

```sh
osv-scanner scan source -L gpu/arm-a-trainer/pylock.toml
```

## Bind a passing lock before submission

Keep GPU submission on hold while the audit exits nonzero. Once it passes,
build a fresh CPU image from a pinned x86_64 Linux CPython 3.12.1 base with
glibc 2.28 or newer. Keep the provider SDK, capture tools and their library
paths outside the trainer process. The controller owns volume commits. Copy
the verified project source and lock into the image.

Use uv 0.11.3 outside the trainer environment. From the repository root:

```sh
python3.12 -m venv --without-pip /opt/arm-a-trainer
uv --no-config pip sync --python /opt/arm-a-trainer/bin/python \
  --link-mode copy --require-hashes --only-binary :all: --strict \
  gpu/arm-a-trainer/pylock.toml
/opt/arm-a-trainer/bin/python -I -B gpu/check_trainer_lock.py --runtime
```

`--runtime` checks every installed distribution and hashes the bytes and paths
in `site-packages`. It skips only top-level distribution `RECORD` files, which
contain installer-specific paths. It checks the Torch build and round-trips a
CPU tensor through safetensors and NumPy. Use `-I -B` to keep user packages,
`PYTHONPATH`, and new bytecode out of that check.

Save the successful audit, CPU runtime receipt, immutable image ID, lock digest,
and source revision together. Submit that image ID only. Use the same isolated
interpreter for training and validation, with the approved project source on
its import path. A different image or interpreter needs its own readback.

Local verification unpacked and hash-checked all 31 Linux wheels on macOS.
`--staged-site PATH` on the same check reproduced the installed file digest
without importing Linux binaries. No Linux runtime receipt or H200 result
exists for this lock.
