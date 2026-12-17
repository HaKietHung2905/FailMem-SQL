"""
compare_with_baselines.py
Compare one ablation configuration (default: full) with baseline systems,
using per-item files from scripts/official_spider_eval.py. No LLM calls.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_ablation import mcnemar_exact  # noqa: E402

LEVELS = ["easy", "medium", "hard", "extra", "all"]


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return {int(r["idx"]): r for r in rows}


def acc(items, key, lvl):
    sel = [r[key] for r in items.values() if lvl == "all" or r["hardness"] == lvl]
    return 100 * sum(sel) / len(sel), len(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation_dir", required=True)
    ap.add_argument("--config", default="full")
    ap.add_argument("--baseline", action="append", required=True, help="NAME=path/to/per_item.jsonl")
    args = ap.parse_args()

    evald = Path(args.ablation_dir) / args.config / "eval"
    runs = {f.name[len("seed-"):-len(".per_item.jsonl")]: load(f)
            for f in sorted(evald.glob("seed-*.per_item.jsonl")) if ".majority_vote" not in f.name}
    if not runs:
        sys.exit(f"No seed-*.per_item.jsonl in {evald}")
    baselines = {}
    for spec in args.baseline:
        name, path = spec.split("=", 1)
        baselines[name] = load(path)

    print(f"== {args.config}: EM / EX per level (orders: {', '.join(runs)}) ==")
    print(f"{'level':<8}{'n':>6}" + "".join(f"{'EM ' + s:>12}{'EX ' + s:>12}" for s in runs)
          + f"{'EM mean':>10}{'EX mean':>10}")
    for lvl in LEVELS:
        cells, ems, exs, n = "", [], [], 0
        for items in runs.values():
            em, n = acc(items, "em", lvl)
            ex, _ = acc(items, "ex", lvl)
            ems.append(em)
            exs.append(ex)
            cells += f"{em:12.1f}{ex:12.1f}"
        print(f"{lvl:<8}{n:>6}{cells}{statistics.mean(ems):10.1f}{statistics.mean(exs):10.1f}")

    print("\n== Baselines: EM / EX per level ==")
    for name, items in baselines.items():
        print(name + ": " + "  ".join(f"{lvl} {acc(items, 'em', lvl)[0]:.1f}/{acc(items, 'ex', lvl)[0]:.1f}"
                                      for lvl in LEVELS))

    print(f"\n== Exact McNemar: {args.config} vs baseline ==")
    print(f"{'order':<8}{'baseline':<11}{'metric':<7}{'only cfg':>9}{'only base':>10}{'p':>12}")
    for seed, items in runs.items():
        for name, base in baselines.items():
            ids = sorted(set(items) & set(base))
            if len(ids) != len(items):
                print(f"  warning: {name} covers {len(ids)}/{len(items)} questions")
            for key in ("ex", "em"):
                a = [base[i][key] for i in ids]
                b = [items[i][key] for i in ids]
                only_cfg, only_base, p = mcnemar_exact(a, b)
                print(f"{seed:<8}{name:<11}{key.upper():<7}{only_cfg:>9}{only_base:>10}{p:>12.2e}")


if __name__ == "__main__":
    main()
