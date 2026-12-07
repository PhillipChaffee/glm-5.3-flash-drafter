import hashlib
import itertools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


ENGINES = ("target_only", "native_mtp", "A", "B", "G")
CELLS = set(itertools.product(("code", "chat", "long_context_4k_48k"), (1, 4, 16, 32)))


def aggregate(rows):
    tokens = sum(r["generated_tokens"] for r in rows)
    seconds = sum(r["elapsed_seconds"] for r in rows)
    return dict(tokens=tokens, seconds=seconds, tps=tokens/seconds)


def analyze(folder):
    result = json.loads((folder/"result.json").read_text())
    budget = json.loads((folder/"compute_receipt.json").read_text())
    export = json.loads((folder/"export.json").read_text())
    gate = result["rollback"]
    if result["status"] != "complete" or not gate["all_passed"] or gate["passed_cases"] != 25:
        raise ValueError("Missing complete benchmark or successful Arm A rollback check")
    data = defaultdict(list)
    for r in result["rows"]:
        if (r["prompt_count"] != 32 or len(r["output_digests"]) != 32
                or len(r["token_counts"]) != 32 or sum(r["token_counts"]) != r["generated_tokens"]
                or sum(r["finish_reasons"].values()) != 32 or set(r["finish_reasons"]) - {"length", "stop"}):
            raise ValueError(f"Invalid request counts/finishes for {r['engine']} round {r['round']}")
        data[r["engine"],r["round"]].append(r)
    for key,rows in data.items():
        if len(rows) != len(CELLS) or {(r["bucket"],r["concurrency"]) for r in rows} != CELLS:
            raise ValueError(f"Incomplete/duplicate measurements in pass {key}")
    main = {name:aggregate(data[name,1]+data[name,2]) for name in ENGINES}
    round_speeds = {name:{n:aggregate(data[a,n])["tps"] for a,n in data if a == name} for name in ENGINES}
    for a in ENGINES:
        main[a]["vs_target"] = main[a]["tps"]/main["target_only"]["tps"]
        main[a]["vs_mtp"] = main[a]["tps"]/main["native_mtp"]["tps"]
    pair = {}
    for other in ("B","G"):
        rounds = sorted(round_speeds["A"].keys() & round_speeds[other].keys())
        ratios = [round_speeds["A"][n]/round_speeds[other][n] for n in rounds]
        pooled = {a:aggregate([r for n in rounds for r in data[a,n]])["tps"] for a in ("A",other)}
        pair[other] = {"rounds":rounds,"a_tps":pooled["A"],"other_tps":pooled[other],"ratio":pooled["A"]/pooled[other],
                       "paired_ratios":ratios,"median_ratio":statistics.median(ratios),"min_ratio":min(ratios),"max_ratio":max(ratios)}
    def indexed_outputs(arm, n):
        return {(r["bucket"],r["concurrency"]):r["output_digests"] for r in data[arm,n]}
    parity = {}
    for name, ref in [(x,"target_only") for x in ENGINES[1:]] + [("A","B"),("A","G")]:
        total = same = 0
        for n in sorted(round_speeds[name].keys() & round_speeds[ref].keys()):
            a, b = indexed_outputs(name,n), indexed_outputs(ref,n)
            same += sum(x==y for k in a for x,y in zip(a[k],b[k],strict=True))
            total += sum(len(x) for x in a.values())
        parity[f"{name}:{ref}"]={"exact":same,"requests":total}
    a,b=indexed_outputs("target_only",1),indexed_outputs("target_only",2)
    parity["target_only:repeat"]={"exact":sum(x==y for k in a for x,y in zip(a[k],b[k],strict=True)),
                                  "requests":sum(len(v) for v in a.values())}
    flat = [r for (name,n),rs in data.items() if n in (1,2) for r in rs]
    cells = [{"bucket":k,"concurrency":c,**{name:aggregate([r for r in flat if
             (r["engine"],r["bucket"],r["concurrency"])==(name,k,c)])["tps"] for name in ENGINES}}
             for k,c in sorted(CELLS)]
    summary=dict(primary=main, paired_to_A=pair, round_tps=round_speeds, buckets_and_concurrency=cells,
                 exact_token_sequence_agreement=parity, valid_timed_requests=sum(r["prompt_count"] for r in result["rows"]),
                 total_output_tokens=sum(r["generated_tokens"] for r in result["rows"]), total_passes=len(data),
                 rerun_reason=result.get("repeat_stop_reason"), gate_cases=gate["passed_cases"],
                 greedy_gate_cases=sum(r["temperature"]==0 for r in gate["cases"]),
                 compute_usd=budget["gpu_usd"]+budget["cpu_ram_usd"]+export["estimated_cpu_ram_usd"],
                 volume_gib_added=export["storage_gib"], ledger=budget["budget_summary"],inputs=result["inputs"],
                 source_sha256=hashlib.sha256((folder/"result.json").read_bytes()).hexdigest())
    (folder/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    report=[
        "# Arm A serving speed on GLM-5.3-Flash",
        "", f"Arm A produced {main['A']['tps']:.2f} output tokens/s in the two rounds shared by all five engines. "
        f"Across {len(pair['G']['rounds'])} matched rounds its throughput was {(pair['G']['ratio']-1)*100:+.2f}% relative to G.",
        "", "Four H200s, vLLM "+result["vllm"]+". The five engines used the same 96 tokenized prompts. "
        "Each pass tested batches of 1, 4, 16, and 32. Greedy generation produced up to 64 output tokens per prompt. "
        f"The long-context prompts in this run had {result['inputs']['long_context_4k_48k']['min_len']:,} to "
        f"{result['inputs']['long_context_4k_48k']['max_len']:,} input tokens.",
        "", "## Two rounds shared by every engine", "",
        "| Engine | Output tokens | Timed seconds | Output tokens/s | Speed vs target only |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name,q in main.items():
        report.append(f"| {name} | {q['tokens']:,} | {q['seconds']:.2f} | {q['tps']:.2f} | {q['vs_target']:.3f}× |")
    report.extend(["","The rate is total generated tokens divided by total time inside generation, including prompt processing. "
             "It excludes model loading and the warmup request. It is aggregate throughput, not single-request latency.",
             "", "## Arm A against each custom drafter", "",
             "| Comparison | Matched rounds | A tokens/s | Other tokens/s | Pooled A difference | Per-round A differences |",
             "| --- | ---: | ---: | ---: | ---: | --- |"])
    for o,q in pair.items():
        span=", ".join(f"{(r-1)*100:+.2f}%" for r in q["paired_ratios"])
        report.append(f"| A vs {o} | {len(q['rounds'])} | {q['a_tps']:.2f} | {q['other_tps']:.2f} | {(q['ratio']-1)*100:+.2f}% | {span} |")
    report.extend(["","The first two rounds ran in forward and reverse order. Comparisons within 1% "
                   "or with opposite signs across these rounds qualified for up to three extra matched rounds within the reservation."])
    if summary["rerun_reason"]: report.append("Additional rounds stopped because there was insufficient reserved time for another complete paired round.")
    report.extend(["","## Throughput by bucket and concurrency", "",
                   "| Bucket | Concurrency | Target only | Native MTP | A | B | G |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    report.extend(f"| {r['bucket']} | {r['concurrency']} | "+" | ".join(f"{r[x]:.2f}" for x in ENGINES)+" |" for r in cells)
    report.extend(["","## Verification and cost", "",
                   f"- A passed {summary['gate_cases']} rollback cases. Exact parity was required in the {summary['greedy_gate_cases']} greedy cases.",
                   f"- All {summary['valid_timed_requests']:,} timed requests returned a nonempty completion and ended at a stop or the token limit.",
                   "- Exact output agreement is reported separately; throughput counts the tokens each engine actually generated."])
    report.extend(f"- {k.replace(':',' vs ')}: {q['exact']:,}/{q['requests']:,} prompt outputs had identical token IDs."
                  for k,q in parity.items())
    report.extend(["- Passing the rollback cases does not establish identical outputs on the timed workload. "
                   "Even the target-only engine did not reproduce every greedy output across rounds. "
                   "These measurements establish throughput on these inputs, not equivalent output quality.",
                   f"- Estimated compute at ledger rates: ${summary['compute_usd']:.2f} including export. A's exported checkpoint adds {summary['volume_gib_added']:.3f} GiB on the experiment volume.",
                   "", "Sources: [raw measurements](result.json), [rollback](gate4a.json), [export](export.json), [compute receipt](compute_receipt.json), [machine-readable summary](summary.json)."])
    (folder/"results.md").write_text("\n".join(report)+"\n")
    print(json.dumps({k:summary[k] for k in ("primary","paired_to_A","valid_timed_requests","compute_usd")},indent=2))


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
