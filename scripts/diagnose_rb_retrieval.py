#!/usr/bin/env python3
"""
Offline replay of ReasoningBank retrieval on an existing run (no LLM calls).

Replays the ONLINE protocol from a finished run's trace.jsonl:
  * questions are processed in the run's order;
  * a question becomes memory experience if its self-consistency outcome was
    'consensus' (the pseudo-label used for distillation);
  * every --consolidation_frequency questions the memory is re-distilled with
    the real StrategyDistillation code (one strategy per SQL pattern of the
    predicted SQL, >= min_samples successes, example questions attached);
  * before each question, strategies are scored with the real MemoryRetrieval
    under both similarity modes:
        knn      : k-NN vote over the strategies' example questions (default)
        max      : best single example question per strategy
        template : new question vs the strategy's template text

Reported per mode and threshold:
  coverage   share of questions whose best similarity >= t (>=1 strategy)
  prec@1     among covered questions, share whose top-1 strategy pattern equals
             the pattern of the GOLD SQL (gold is used only here, for
             diagnosis — never at inference)
  jacc@1     mean Jaccard overlap of pattern components (top-1 vs gold)
plus a baseline that always returns the strategy with the most examples.

Use it to choose memory_retrieval.filters.min_similarity.

Example:
  python scripts/diagnose_rb_retrieval.py \
      --trace results/ablation_pre_fix/spider/online/reasoning_bank/seed-none.trace.jsonl \
      --questions data/raw/spider/dev.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.reasoning.strategy_distillation import StrategyDistillation  # noqa: E402
from src.reasoning.self_judgment import SuccessType  # noqa: E402
from src.reasoning.memory_retrieval import MemoryRetrieval, RetrievalContext  # noqa: E402

THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
# report name -> (similarity_mode, example_aggregation)
MODES = {"knn": ("examples", "knn"), "max": ("examples", "max"), "template": ("template", "knn")}


class _ListStore:
    """Minimal in-memory stand-in for ReasoningMemoryStore."""
    strategy_collection = None

    def __init__(self):
        self.strategies = []

    def get_all_strategies(self, active_only=True, min_success_rate=0.0):
        return list(self.strategies)

    def get_strategies_by_pattern(self, pattern):
        return [s for s in self.strategies if s.pattern == pattern]

    def search_strategies(self, query, n_results=5, min_success_rate=0.0):
        return []


def _parts(pattern):
    return {p for p in (pattern or "").split("_") if p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="<run>.trace.jsonl of a ReasoningBank run")
    ap.add_argument("--questions", default="data/raw/spider/dev.json", help="gold file (for precision only)")
    ap.add_argument("--consolidation_frequency", type=int, default=50)
    ap.add_argument("--min_samples", type=int, default=3)
    ap.add_argument("--show", type=int, default=10, help="example retrievals to print")
    ap.add_argument("--knn_k", type=int, default=5)
    args = ap.parse_args()

    gold = json.load(open(args.questions, encoding="utf-8"))
    rows = {}
    for line in open(args.trace, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            if "idx" in r:
                rows[int(r["idx"])] = r          # later lines win (resume-safe)
    rows = sorted(rows.values(), key=lambda r: r.get("step", r["idx"]))
    if not rows:
        sys.exit("empty trace")

    distill = StrategyDistillation(min_samples=args.min_samples)
    store = _ListStore()
    retr = MemoryRetrieval(store, config={"filters": {"min_similarity": 0.0, "min_success_rate": 0.0},
                                          "knn_k": args.knn_k})

    # memoise embeddings by text (questions recur as examples in every cycle)
    enc, cache = retr.embedding_gen.encode, {}

    def cached_encode(text, *a, **k):
        if isinstance(text, str):
            if text not in cache:
                cache[text] = enc(text)
            return cache[text]
        return enc(text, *a, **k)
    retr.embedding_gen.encode = cached_encode

    success = SimpleNamespace(success_type=SuccessType.COMPLETE_SUCCESS)
    experience = []                       # (trajectory-like, judgment) of consensus questions
    records = []                          # per question: dict(mode -> (best_sim, top1_pattern)), gold pattern
    n_mem_sizes = []

    for i, r in enumerate(rows):
        q = r.get("enhanced_question") or r.get("question", "")
        gsql = gold[int(r["idx"])].get("query", gold[int(r["idx"])].get("sql", ""))
        gold_pat = distill._identify_pattern(SimpleNamespace(generated_sql=gsql or ""))

        rec = {"q": q, "gold": gold_pat, "memory": len(store.strategies)}
        if store.strategies:
            ctx = RetrievalContext(query=q, database=r.get("db_id", ""), schema={})
            embs = retr._query_embeddings(ctx)
            for mode in MODES:
                sim_mode, agg = MODES[mode]
                retr.config["similarity_mode"], retr.config["example_aggregation"] = sim_mode, agg
                e = dict(embs)
                if sim_mode == "examples" and agg == "knn":
                    e["knn"] = retr._knn_scores(store.strategies, e.get("question"))
                scored = [(retr._calculate_similarity(s, ctx, query_embs=e), s) for s in store.strategies]
                best_sim, best = max(scored, key=lambda x: x[0])
                rec[mode] = (best_sim, best.pattern)
            biggest = max(store.strategies,
                          key=lambda s: len((s.applicability or {}).get("example_questions", [])))
            rec["majority"] = (1.0, biggest.pattern)
        records.append(rec)

        sc = r.get("self_consistency") or {}
        if sc.get("outcome") == "consensus":
            experience.append((SimpleNamespace(question=q, generated_sql=r.get("sql", "") or ""), success))
        if (i + 1) % args.consolidation_frequency == 0 and len(experience) >= 3:
            store.strategies = distill.distill_strategies([t for t, _ in experience],
                                                          [j for _, j in experience])
            n_mem_sizes.append(len(store.strategies))

    scored_recs = [x for x in records if "knn" in x]
    print(f"\nReplayed {len(records)} questions; {len(scored_recs)} had a non-empty memory "
          f"(first consolidation after {args.consolidation_frequency}). "
          f"Memory size per cycle: min={min(n_mem_sizes, default=0)} max={max(n_mem_sizes, default=0)} "
          f"(one strategy per pattern)")
    print(f"Gold-pattern distribution (top 5): "
          + ", ".join(f"{p}={c}" for p, c in Counter(x['gold'] for x in scored_recs).most_common(5)))

    def report(mode, thresholds):
        out = []
        for t in thresholds:
            cov = [x for x in scored_recs if x[mode][0] >= t]
            if not cov:
                out.append((t, 0.0, None, None))
                continue
            p1 = np.mean([x[mode][1] == x["gold"] for x in cov])
            jac = np.mean([len(_parts(x[mode][1]) & _parts(x["gold"])) /
                           max(1, len(_parts(x[mode][1]) | _parts(x["gold"]))) for x in cov])
            out.append((t, len(cov) / len(scored_recs), p1, jac))
        return out

    print(f"\n{'mode':10s} {'thr':>5s} {'coverage':>9s} {'prec@1':>8s} {'jacc@1':>8s}")
    for mode in MODES:
        sims = np.array([x[mode][0] for x in scored_recs])
        for t, cov, p1, jac in report(mode, THRESHOLDS):
            p1s = f"{p1 * 100:7.1f}%" if p1 is not None else "      -"
            js = f"{jac:8.2f}" if jac is not None else "       -"
            print(f"{mode:10s} {t:5.2f} {cov * 100:8.1f}% {p1s} {js}")
        print(f"{'':10s} best-sim median={np.median(sims):.2f} p25={np.percentile(sims, 25):.2f} "
              f"p75={np.percentile(sims, 75):.2f}")
    (_, _, p1, jac), = report("majority", [0.0])
    print(f"{'majority':10s} {'-':>5s} {100.0:8.1f}% {p1 * 100:7.1f}% {jac:8.2f}   "
          f"(always the strategy with most examples)")

    print(f"\nExamples (knn top-1 | gold pattern):")
    for x in scored_recs[:: max(1, len(scored_recs) // max(1, args.show))][:args.show]:
        s, p = x["knn"]
        mark = "✓" if p == x["gold"] else "✗"
        print(f"  {mark} {x['q'][:58]:58s} | {p} ({s:.2f}) | gold {x['gold']}")


if __name__ == "__main__":
    main()
