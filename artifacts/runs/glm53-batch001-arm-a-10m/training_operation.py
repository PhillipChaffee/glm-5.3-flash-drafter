"""Run the native trainer against three read-only inputs and a separate output volume."""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

CORPUS = Path("/corpus")
OUTPUT = Path("/output")
META = Path("/root/first-10m")
MODEL = Path("/weights/weights/target")
MANIFEST = "7f21901883af5ea8faa372e18e8e0c877bc19f32dcef314d2eef59a18a938aab"
EXPOSURES = 10_000_000
CAPTURE_IDS = {"v2": "14e29974-14f0-4815-94e6-314ed29bdeaf", "tail": "6197618c-01f3-43e3-9674-17434e52eaa6",
               "wave": "e2fb38b6-07a1-4ccf-a389-b2f72ead2a81"}
FROZEN = {
    "model.language_model.embed_tokens.weight": "4f7aecd51589ce7879d0ae48a5a1ed25750e4e94d2abe2d14c9526e5ce5641d6",
    "lm_head.weight": "aa21c427970f64edd82669db3a8fb46613084e8bc271a3728784a52eb3f25ab4",
    "model.language_model.norm.weight": "aeae580add5eb1328bd06dbf47a218b316e01d7ecf857fb4ab8e987973f7ed22",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_storage_headroom(extra_bytes):
    existing=sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file())
    check(existing+extra_bytes <= 32*2**30, "This write would exceed the run's 32-GiB storage allowance")
    return existing


def save(path, value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial")
    with temp.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def open_run(ticket):
    import modal

    grant = read(META / "operator-approval.json")
    check(ticket["approval_sha256"] == sha(META / "operator-approval.json") and grant["manifest_sha256"] == MANIFEST
          and grant["exposures"] == EXPOSURES and grant["incremental_cap_usd"] == 200, "Invalid run authority")
    remaining = int(ticket["expires"] - time.time())
    check(0 < remaining <= ticket["timeout"] + ticket["startup"], "Expired execution window")
    watchdog = threading.Timer(remaining, lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    volume = modal.Volume.from_name(ticket["out_name"], environment_name="main", create_if_missing=False, version=2)
    volume.hydrate()
    check(volume.object_id == ticket["out_id"], "Wrong checkpoint volume")
    handoff = read(META / "handoff.json")
    for _, (name, expected) in handoff["volume_names_and_ids"].items():
        mount = modal.Volume.from_name(name, environment_name="main", create_if_missing=False, version=2)
        mount.hydrate()
        check(mount.object_id == expected, "Changed capture volume")
    check(handoff["manifest_sha256"] == MANIFEST and read(CORPUS/"native-capture.json")["manifest_sha256"] == MANIFEST, "Changed handoff")
    return volume, handoff


def check_frozen():
    import torch
    from glm_flash_drafter.target_adapter import load_frozen_target_tensors

    tensors = load_frozen_target_tensors(MODEL, MODEL / "model.safetensors.index.json")
    actual = {k:hashlib.sha256(memoryview(v.detach().contiguous().reshape(-1).view(torch.uint8).numpy())).hexdigest() for k,v in tensors.items()}
    check(actual == FROZEN, "Mounted target tensors differ from qualification")
    return actual


def mounted_reader(root, feature_set):
    from dataclasses import replace
    from gpu.modal_workers.native_capture import NativeCaptureReader, read_native_sample

    check(root == CORPUS, "Unexpected native capture root")
    mount_roots = {k:(root/k).resolve(strict=True) for k in CAPTURE_IDS}
    check(len(set(mount_roots.values())) == len(CAPTURE_IDS), "Two logical origins share a mounted root")
    for k, mount in mount_roots.items():
        check(read(mount/"capture/calibration-run.json")["capture_id"] == CAPTURE_IDS[k], "Mounted capture ID differs: "+k)
    class MountedNativeReader(NativeCaptureReader):
        def read_sample(self, index):
            check(not self._closed and type(index) is int and 0 <= index < len(self._records), "Invalid mounted-sample index")
            record = self._records[index]
            alias, relative = record.file.split("/",1)
            # Only the known volume mount itself may be an alias. The original reader checks
            # every path component below the resolved mount, the byte digest and the tensor.
            return read_native_sample(mount_roots[alias], replace(record,file=relative), index)
    return MountedNativeReader(root,feature_set)


def runtime_inventory():
    import importlib.metadata as md
    import platform
    import sys
    from packaging.utils import canonicalize_name
    distributions = {}
    for dist in md.distributions():
        name = dist.metadata.get("Name")
        if not name:
            continue
        key = canonicalize_name(name)
        metadata = dist.read_text("METADATA") or ""
        record = dist.read_text("RECORD") or ""
        distributions[key] = {"name":name,"version":dist.version,"requires":list(dist.requires or []),
             "license_expression":dist.metadata.get("License-Expression"),"license_classifiers":[x for x in (dist.metadata.get_all("Classifier") or ()) if x.startswith("License ::")],
             "metadata_sha256":hashlib.sha256(metadata.encode()).hexdigest(),"record_sha256":hashlib.sha256(record.encode()).hexdigest()}
    return {"image":"im-fCBjQGbNaxANP6uXkwNCfE","python":sys.version.split()[0],"machine":platform.machine(),
            "platform":sys.platform,"distributions":distributions}


def preflight(ticket):
    import modal
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from glm_flash_drafter.features import CANONICAL_ARMS
    from gpu.modal_workers import stage3_train as trainer
    from gpu.modal_workers import stage3_checkpoint as ckpt

    volume, plan = open_run(ticket)
    check(ticket["stage"] == "preflight" and not torch.cuda.is_available(), "Preflight must use CPU")
    save(OUTPUT/"control/runtime-inventory.json",runtime_inventory())
    volume.commit()
    reader = mounted_reader(CORPUS, CANONICAL_ARMS["A"])
    check(reader.manifest_sha256 == MANIFEST, "Trainer rejected combined index")
    records = read(CORPUS / "native-capture.json")["records"]
    def check_file(r):
        path = CORPUS / r["file"]
        rows = r["prompt_len"] + r["output_len"] - 1
        size = path.stat().st_size
        check(path.is_file() and not path.is_symlink() and 0 < size - rows * 24584 <= 16384, "Invalid connector size or path: "+r["file"])
        return size
    with ThreadPoolExecutor(max_workers=12) as thread:
        total_bytes = sum(thread.map(check_file,records))
    probes = []
    for group, i in plan["probes"].items():
        r, s = records[i], reader.read_sample(i)
        blocks = trainer._extract_anchor_blocks(s)
        valid = sum(sum(b.valid_mask) for b in blocks)
        check(s.loss_mask == (0,)*r["prompt_len"]+(1,)*r["output_len"] and valid == r["output_len"]
              and s.token_ids[-1] == r["terminal_label"], "Real trainer mask mismatch")
        probes.append({"group":group, "id":s.record_id, "verified_positions":valid, "file_sha256":r["file_sha256"]})
    reader.close()
    frozen = check_frozen()
    device_fs = OUTPUT / "control"
    device_fs.mkdir(exist_ok=True, parents=True)
    ckpt._sync_directory(device_fs)
    result = {"status":"trainer_input_verified", "manifest_sha256":MANIFEST, "accepted_records":len(records),
              "positions":sum(r["output_len"] for r in records), "accessible_tensor_bytes":total_bytes, "probes":probes,
              "frozen_sha256":frozen, "torch":str(torch.__version__), "call_id":modal.current_function_call_id(), "utc_unix":time.time()}
    save(device_fs/"input-verified.json",result)
    volume.commit()
    return result
