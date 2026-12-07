"""Freeze the existing 96 serving slots and a disjoint prefix of the validation queue."""

import hashlib
import json
from collections import Counter

import duckdb
from prepare_input import RUN, digest, load, publish, verify

ROOT = RUN.parents[2]
BATCH = ROOT / "artifacts/datasets/open-perfectblend/batch-001"
BASE = ROOT / "artifacts/datasets/open-perfectblend/af60f3c-family-audit-v1/evidence/history"
EXPECTED = {"code":"8bfb6e7285d8bb593b6fb11c017d4d01a0329cfdd43ab565e3ca93d2bd5e2333",
            "chat":"0deecf93e579704cf8f51de5ea455c972124a09eaa946e6c1f547458375cde85",
            "long_context_4k_48k":"37f7c0fb61d452cb7b8184ee42d4ea20466868d4191d6d824230ba8ad9e818bb",
            "batch001_validation":"27bd0c5a9e2b95f660d98cd261f11f1f3e8962481b28b64e51bd18615eb1a47c"}


def prepare():
    release = load(BATCH/"release.json")
    filename = "data/validation/heldout.parquet"
    verify(digest(BATCH/filename) == release["payloads"][filename]["sha256"], "Changed validation release")
    with duckdb.connect() as db:
        data = db.execute("select family_id,domain,queue_order,offline_opening_ids from read_parquet(?) "
                          "where split='val' and user_ordinal=0 order by queue_order", [str(BATCH/filename)]).fetchall()
    ids = {r["family"] for r in load(RUN/"inputs/native-capture.json")["records"]}
    verify(len({r[0] for r in data})==len(data)==600 and not ids.intersection(r[0] for r in data), "Validation overlaps training")
    chosen=data[:32]
    val=b"".join(json.dumps({"prompt_token_ids":r[3]},separators=(",",":")).encode()+b"\n" for r in chosen)
    dest=RUN/"bench-inputs";dest.mkdir(exist_ok=True)
    for bucket,expected in EXPECTED.items():
        raw=val if bucket=="batch001_validation" else (BASE/(bucket+".jsonl")).read_bytes()
        verify(hashlib.sha256(raw).hexdigest()==expected and len(raw.splitlines())==32, "Different benchmark input: "+bucket)
        file=dest/(bucket+".jsonl")
        if file.exists():verify(file.read_bytes()==raw,"Would replace benchmark")
        else:
            with file.open("xb") as out:out.write(raw)
    publish(dest/"benchmarks.json",{"buckets":EXPECTED,"slots_per_bucket":32,"concurrencies":[1,4,16,32],
        "rounds":[["target_only","native_mtp","A"],["A","native_mtp","target_only"]],
        "max_new_tokens":64,"temperature":0,"top_p":1,"metrics":["generated_tokens/elapsed_seconds","accepted/proposed","accepted/draft_cycle","greedy_output_agreement"],
        "validation_domain_by_slot":[r[1] for r in chosen],"validation_family_by_slot":[r[0] for r in chosen],
        "validation_domain_counts":dict(Counter(r[1] for r in chosen)),"validation_train_family_overlap":0,
        "historical_slots":96,"test_requests":0})
    print("Frozen: 96 historical serving slots + 32 independent batch-001 validation openers; 600 validation families disjoint from training")


if __name__=="__main__":
    prepare()
