"""
analyze_memory_v2.py
====================
Measures what the ReasoningBank v2 memory (LLM-distilled items) actually does.
Reads files on disk only; no LLM calls.

The v1 ablation could not separate "memory" from "self-consistency": the
memory was injected into <4% of prompts. This script answers, for one v2 run:

  1. coverage      share of questions whose prompt received >=1 memory item
                   (and >=1 item distilled from the SAME database)
  2. overall       EX of the run vs a reference run (paired exact McNemar)
  3. covered only  EX vs reference on the questions that received memory —
                   the subset where the memory can act at all
  4. by item type  covered questions split by success-only / any-caution items
  5. within-DB     EX by "k-th question of its database in processing order"
                   (k=1 can never use same-DB memory; later k can) vs reference
  6. distillation  item kinds, failures, LLM calls per question
  7. hardness      EX per Spider level, run vs reference

Usage (pilot, first 200 questions in original order):
    python scripts/analyze_memory_v2.py \\
        --run results/ablation_v2/spider/online/reasoning_bank --seed none \\
        --ref results/ablation/spider/online/template_only --ref_seed none \\
        --ref2 results/ablation/spider/online/reasoning_bank --ref2_seed none

--ref   : usually template_only (no memory, no self-consistency)
--ref2  : optional, the v1 run of the same configuration. In v1 >96% of
          prompts had no strategy, so v1 ~ "template + self-consistency":
          v2 - ref2 isolates the effect of the memory content.
Only questions present in BOTH run and reference are compared (so a --limit
pilot is compared on the same questions).
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import run_artifacts as ra  # noqa: E402

LEVELS = ["easy", "medium", "hard", "extra"]
K_BUCKETS = [(1, 1), (2, 5), (6, 15), (16, 10 ** 9)]


def mcnemar_exact(a, b):
    """Two-sided exact McNemar on paired 0/1 lists. Returns (only_b, only_a, p)
    where only_b = #(a=0,b=1) and only_a = #(a=1,b=0)."""
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return b01, b10, min(1.0, p)


def load(cfg_dir, seed, variant="greedy"):
    cfg_dir = Path(cfg_dir)
    suffix = ".majority_vote" if variant == "majority_vote" else ""
    per_item = cfg_dir / "eval" / f"seed-{seed}{suffix}.per_item.jsonl"
    if not per_item.exists():
        sys.exit(f"missing {per_item} (run the evaluation step of run_ablation.py first)")
    items = {int(r["idx"]): r for r in ra.read_jsonl(per_item)}
    trace = ra.read_trace(str(cfg_dir / f"seed-{seed}.trace.jsonl"))
    return items, trace


def ex_of(row):
    v = row.get("ex")
    return int(bool(v)) if v is not None else 0


def pct(x, n):
    return f"{100 * x / n:.1f}" if n else "-"


def compare(label, idxs, run, ref, ref_name):
    a = [ex_of(ref[i]) for i in idxs]
    b = [ex_of(run[i]) for i in idxs]
    only_run, only_ref, p = mcnemar_exact(a, b)
    n = len(idxs)
    return (f"| {label} | {n} | {pct(sum(a), n)} | {pct(sum(b), n)} | "
            f"{(100 * (sum(b) - sum(a)) / n) if n else 0:+.1f} | {only_run} / {only_ref} | {p:.3f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="v2 configuration dir (contains eval/ and seed-*.trace.jsonl)")
    ap.add_argument("--seed", default="none")
    ap.add_argument("--ref", required=True, help="reference configuration dir, e.g. template_only")
    ap.add_argument("--ref_seed", default="none")
    ap.add_argument("--ref2", default=None, help="optional second reference (v1 run of the same config)")
    ap.add_argument("--ref2_seed", default="none")
    ap.add_argument("--variant", default="greedy", choices=["greedy", "majority_vote"])
    ap.add_argument("--out", default=None, help="markdown report path (default: <run>/analysis_v2_seed-<s>.md)")
    args = ap.parse_args()

    run, trace = load(args.run, args.seed, args.variant)
    refs = [("ref", Path(args.ref).name, *load(args.ref, args.ref_seed))]
    if args.ref2:
        refs.append(("ref2", Path(args.ref2).name + " (v1)", *load(args.ref2, args.ref2_seed)))

    common = sorted(set(run) & set(trace) & set.intersection(*[set(r[2]) for r in refs]))
    if not common:
        sys.exit("no question index shared by run, trace and reference(s)")
    order = sorted(common, key=lambda i: trace[i].get("step", i))

    # memory usage per question
    covered, same_db, has_caution = set(), set(), set()
    for i in common:
        meta = trace[i].get("strategies_meta") or []
        if trace[i].get("strategies"):
            covered.add(i)
        db = trace[i].get("db_id")
        if any(m.get("db") == db for m in meta):
            same_db.add(i)
        if any(m.get("type") == "caution" for m in meta):
            has_caution.add(i)

    # k-th question of its database in processing order
    seen_db = Counter()
    kth = {}
    for i in order:
        db = trace[i].get("db_id")
        seen_db[db] += 1
        kth[i] = seen_db[db]

    n = len(common)
    L = [f"# ReasoningBank v2 memory analysis — {Path(args.run).name}, seed {args.seed}, {args.variant}", "",
         f"Questions compared: {n}", "",
         "## 1. Coverage", "",
         f"- prompts with >=1 memory item: **{len(covered)} ({pct(len(covered), n)}%)**",
         f"- prompts with >=1 item from the SAME database: {len(same_db)} ({pct(len(same_db), n)}%)",
         f"- prompts with >=1 caution item: {len(has_caution)} ({pct(len(has_caution), n)}%)", ""]

    head = "| subset | n | EX ref | EX run | Δ (pt) | only run / only ref | McNemar p |"
    sep = "|---|---|---|---|---|---|---|"
    for key, name, ref_items, _ in refs:
        L += [f"## 2–4. EX vs {name}", "", head, sep,
              compare("all", common, run, ref_items, name),
              compare("covered (memory in prompt)", sorted(covered), run, ref_items, name),
              compare("not covered", sorted(set(common) - covered), run, ref_items, name),
              compare("covered, same-DB item", sorted(same_db), run, ref_items, name),
              compare("covered, success items only", sorted(covered - has_caution), run, ref_items, name),
              compare("covered, with caution item", sorted(has_caution), run, ref_items, name),
              ""]
        L += [f"### 5. Within-database position vs {name}", "", head.replace("subset", "k-th question of its DB"), sep]
        for lo, hi in K_BUCKETS:
            sel = [i for i in common if lo <= kth[i] <= hi]
            lab = f"k = {lo}" if lo == hi else (f"k = {lo}–{hi}" if hi < 10 ** 9 else f"k >= {lo}")
            if sel:
                L.append(compare(lab, sel, run, ref_items, name))
        L.append("")
        if any("hardness" in run[i] for i in common):
            L += [f"### 7. Per hardness vs {name}", "", head.replace("subset", "level"), sep]
            for lvl in LEVELS:
                sel = [i for i in common if run[i].get("hardness") == lvl]
                if sel:
                    L.append(compare(lvl, sel, run, ref_items, name))
            L.append("")

    # distillation statistics
    kinds = Counter()
    stored = 0
    errors = 0
    calls = []
    for i in common:
        m = trace[i].get("llm_memory")
        if m is not None:
            kinds[m.get("kind") or "none"] += 1
            stored += len(m.get("stored") or [])
            errors += int("error" in m)
        llm = trace[i].get("llm") or {}
        if "calls" in llm:
            calls.append(llm["calls"])
    L += ["## 6. Distillation", "",
          f"- distillation kind per question: {dict(kinds)}",
          f"- items stored: {stored}  (errors: {errors})",
          f"- LLM calls per question: {sum(calls) / len(calls):.2f}" if calls else "- LLM calls: n/a", ""]

    out = Path(args.out) if args.out else Path(args.run) / f"analysis_v2_seed-{args.seed}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n→ written to {out}")


if __name__ == "__main__":
    main()