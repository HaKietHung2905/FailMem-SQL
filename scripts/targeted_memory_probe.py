"""
targeted_memory_probe.py
========================
Fast, targeted test of the ReasoningBank v2 memory on the questions where it
can matter: the ones the v1 run got WRONG — plus a random sample of questions
v1 got right, to measure harm.

Why this is cheaper and sharper than a 200-question online run
--------------------------------------------------------------
* The v1 run already stored, for every question, the 5 self-consistency
  candidates (trace -> self_consistency.candidates). They are re-EXECUTED
  locally (no LLM) to rebuild the pseudo-labels, so the memory is distilled
  from exactly the same evidence an online v2 run would have seen.
* Memory is built ONLINE in the v1 processing order, per database: before a
  target question is answered, the memory only holds items distilled from
  questions processed EARLIER (no look-ahead, no gold).
* For every target the SAME prompt is generated twice, back to back:
      no_memory   : template prompt, no strategy block
      with_memory : template prompt + retrieved v2 memory items
  Both are fresh generations, so the comparison is paired and NOT biased by
  selecting v1 failures (a fresh no-memory run on v1 failures also "recovers"
  some of them by chance; only the with-vs-without difference is credited to
  the memory). Exact McNemar on the paired outcomes.

LLM calls: 1 distillation per processed question of the selected databases
+ 2 generations per target. With --max_dbs 6 that is roughly 600-800 calls,
a fraction of a full v2 run (~6 calls/question).

Usage
-----
python scripts/targeted_memory_probe.py \\
    --v1_dir results/ablation/spider/online/reasoning_bank --seed none \\
    --questions data/raw/spider/dev.json --db data/raw/spider/database \\
    --reasoning_config configs/reasoning_config_v2.yaml \\
    --max_dbs 6 --n_correct 60 --out results/memory_probe

Re-running the same command resumes (finished steps are skipped).
EX here is execution match against gold computed locally with the project's
exec_evaluator (same semantics as the self-consistency clustering); use it to
decide, then confirm with the official evaluator on the full run.
"""
import argparse
import asyncio
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import run_artifacts as ra  # noqa: E402
from src.evaluation.exec_evaluator import exec_on_db, result_eq, postprocess  # noqa: E402
from src.reasoning.self_consistency import ConsistencyCandidate  # noqa: E402


def mcnemar_exact(a, b):
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    return b01, b10, min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2)


def execute(db_path, sql):
    try:
        flag, res = asyncio.run(exec_on_db(db_path, postprocess(sql or "")))
        return (flag != "exception"), res
    except Exception:
        return False, None


def ex_match(db_path, pred, gold):
    ok_g, rg = execute(db_path, gold)
    ok_p, rp = execute(db_path, pred)
    if not (ok_g and ok_p):
        return 0
    try:
        return int(result_eq(rg, rp, order_matters="order by" in gold.lower()))
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1_dir", required=True, help="v1 reasoning_bank config dir (trace + eval/per_item)")
    ap.add_argument("--seed", default="none")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--reasoning_config", default="configs/reasoning_config_v2.yaml")
    ap.add_argument("--max_dbs", type=int, default=6, help="databases with the most v1 failures")
    ap.add_argument("--dbs", nargs="*", default=None, help="explicit db_id list (overrides --max_dbs)")
    ap.add_argument("--n_correct", type=int, default=60, help="random v1-correct questions (harm check)")
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--max_wrong", type=int, default=None,
                    help="quick test: only the first N v1-wrong questions that have at least "
                         "--min_prior earlier questions of the same database (memory available)")
    ap.add_argument("--min_prior", type=int, default=5)
    ap.add_argument("--out", default="results/memory_probe")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "probe_log.jsonl"
    done = {(r["kind"], r["idx"]): r for r in ra.read_jsonl(log_path)}

    gold_items = json.load(open(args.questions, encoding="utf-8"))
    v1_dir = Path(args.v1_dir)
    trace = ra.read_trace(str(v1_dir / f"seed-{args.seed}.trace.jsonl"))
    per_item = {int(r["idx"]): r for r in ra.read_jsonl(v1_dir / "eval" / f"seed-{args.seed}.per_item.jsonl")}
    if not trace or not per_item:
        sys.exit("v1 trace or per_item file not found")

    # ── choose databases and targets ──────────────────────────────────────
    fails_by_db = Counter(trace[i]["db_id"] for i, r in per_item.items()
                          if i in trace and not r.get("ex"))
    dbs = args.dbs or [db for db, _ in fails_by_db.most_common(args.max_dbs)]
    order = sorted((i for i in trace if trace[i].get("db_id") in dbs and i in per_item),
                   key=lambda i: trace[i].get("step", i))
    prior = {}
    seen_db = Counter()
    for i in order:
        prior[i] = seen_db[trace[i]["db_id"]]
        seen_db[trace[i]["db_id"]] += 1
    wrong = [i for i in order if not per_item[i].get("ex")]
    right = [i for i in order if per_item[i].get("ex")]
    if args.max_wrong:
        wrong = [i for i in wrong if prior[i] >= args.min_prior][: args.max_wrong]
        # harm-check sample only from the stretch of each DB we process anyway
        last_by_db = {}
        for i in wrong:
            last_by_db[trace[i]["db_id"]] = order.index(i)
        right = [i for i in right if prior[i] >= args.min_prior
                 and order.index(i) <= last_by_db.get(trace[i]["db_id"], -1)]
    rng = random.Random(args.sample_seed)
    right_sample = set(rng.sample(right, min(args.n_correct, len(right))))
    targets = set(wrong) | right_sample
    # per-database cutoff: nothing after the last target of a DB is needed
    last_target_by_db = {}
    for i in targets:
        db = trace[i]["db_id"]
        last_target_by_db[db] = max(last_target_by_db.get(db, -1), order.index(i))
    order = [i for pos, i in enumerate(order)
             if pos <= last_target_by_db.get(trace[i]["db_id"], -1)]
    last_target_pos = len(order) - 1
    print(f"questions to distill (memory building): {len(order) - len(targets)} | "
          f"estimated LLM calls: ~{len(order) + 2 * len(targets)}")
    print(f"databases: {dbs}")
    print(f"questions in order: {len(order)} | targets: {len(wrong)} v1-wrong + {len(right_sample)} v1-right")

    # ── components (lazy imports: need GCP credentials) ───────────────────
    from src.generation.sql_generator import SQLGenerator
    from src.reasoning.reasoning_pipeline import ReasoningBankPipeline
    from src.reasoning.self_consistency import ExecutionSelfConsistency

    import yaml
    cfg = yaml.safe_load(open(args.reasoning_config, encoding="utf-8")) or {}
    if not (cfg.get("llm_memory") or {}).get("enabled"):
        sys.exit("reasoning_config must have llm_memory.enabled: true")
    mem_dir = out / "memory"
    mem_dir.mkdir(exist_ok=True)
    rb = ReasoningBankPipeline(db_path=str(mem_dir / "reasoning_bank.db"),
                               chromadb_path=str(mem_dir / "chromadb"), config=cfg)
    gen = SQLGenerator()
    sc = rb.self_consistency
    llm_text_fn = lambda prompt, system: gen.model.generate(  # noqa: E731
        prompt, temperature=0.0, max_output_tokens=700, prefill=None, system=system)

    with open(log_path, "a", encoding="utf-8") as log:
        for pos, i in enumerate(order):
            if pos > last_target_pos:
                break
            t = trace[i]
            db_id, question = t["db_id"], t.get("enhanced_question") or t["question"]
            db_path = str(Path(args.db) / db_id / f"{db_id}.sqlite")

            # 1) target: answer with the memory as it is BEFORE this question
            if i in targets and ("target", i) not in done:
                strategies = rb._retrieve_strategies(question, db_id, {}, None)
                hints = rb._format_strategies_as_hints(strategies, db_id) if strategies else None
                sql_no = gen.generate(question, db_path)
                sql_mem = gen.generate(question, db_path, strategy_hints=hints) if hints else sql_no
                g = gold_items[i]["query"]
                rec = {"kind": "target", "idx": i, "db_id": db_id, "question": question,
                       "v1_ex": int(bool(per_item[i].get("ex"))),
                       "hardness": per_item[i].get("hardness"),
                       "n_memory": len(strategies),
                       "same_db_memory": sum(db_id in ((s.applicability or {}).get("databases") or [])
                                             for s in strategies),
                       "hints": hints, "sql_no_memory": sql_no, "sql_memory": sql_mem,
                       "ex_no_memory": ex_match(db_path, sql_no, g),
                       "ex_memory": ex_match(db_path, sql_mem, g)}
                log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
                done[("target", i)] = rec
                print(f"[target {i}] mem={rec['n_memory']} no_mem={rec['ex_no_memory']} "
                      f"mem={rec['ex_memory']} (v1={rec['v1_ex']})")

            # 2) learn from this question exactly as the online v2 run would:
            #    re-execute the v1 self-consistency candidates (no LLM), distill
            if ("distill", i) not in done:
                scm = t.get("self_consistency") or {}
                cands = [ConsistencyCandidate(sql=c.get("sql") or "", temperature=c.get("temperature", 0.0),
                                              error=None if c.get("sql") else "empty")
                         for c in scm.get("candidates") or []]
                info = {"kind": None, "stored": []}
                if cands:
                    sc_result = sc.label_candidates(cands, db_path)
                    info = rb._distill_llm_memory(
                        question=question, db_id=db_id, sc_result=sc_result,
                        llm_text_fn=llm_text_fn,
                        schema_text_fn=lambda p=db_path: gen._get_schema_string(p),
                        db_path=db_path)
                rec = {"kind": "distill", "idx": i, "db_id": db_id, "info": info}
                log.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); log.flush()
                done[("distill", i)] = rec

    # ── report ─────────────────────────────────────────────────────────────
    recs = [r for (k, _), r in done.items() if k == "target"]
    L = ["# Targeted memory probe (ReasoningBank v2)", "",
         f"Databases: {', '.join(dbs)}", "",
         "| subset | n | memory in prompt | SQL changed by memory | EX no-memory | EX with memory | Δ (pt) | gained / lost | McNemar p |",
         "|---|---|---|---|---|---|---|---|---|"]

    def row(label, rs):
        if not rs:
            return f"| {label} | 0 | | | | | | | |"
        a = [r["ex_no_memory"] for r in rs]
        b = [r["ex_memory"] for r in rs]
        g, l_, p = mcnemar_exact(a, b)
        n = len(rs)
        cov = sum(1 for r in rs if r["n_memory"]) / n
        changed = sum(1 for r in rs if (r["sql_memory"] or "").strip().lower()
                      != (r["sql_no_memory"] or "").strip().lower()) / n
        return (f"| {label} | {n} | {100 * cov:.0f}% | {100 * changed:.0f}% | {100 * sum(a) / n:.1f} | "
                f"{100 * sum(b) / n:.1f} | {100 * (sum(b) - sum(a)) / n:+.1f} | {g} / {l_} | {p:.3f} |")

    covered = [r for r in recs if r["n_memory"]]
    L += [row("all targets", recs),
          row("v1-wrong", [r for r in recs if not r["v1_ex"]]),
          row("v1-right (harm check)", [r for r in recs if r["v1_ex"]]),
          row("covered only", covered),
          row("covered, v1-wrong", [r for r in covered if not r["v1_ex"]]),
          row("covered, same-DB memory", [r for r in covered if r["same_db_memory"]])]
    for lvl in ("easy", "medium", "hard", "extra"):
        L.append(row(f"hardness = {lvl}", [r for r in recs if r.get("hardness") == lvl]))
    st = rb.llm_distiller.stats if rb.llm_distiller else {}
    L += ["", f"Distillation: {st}",
          f"Drops: generic={rb.stats.get('llm_memory_dropped_generic', 0)}, "
          f"near-duplicate={rb.stats.get('llm_memory_dropped_near_duplicate', 0)} (this session)", "",
          "Gained = wrong without memory, right with memory; lost = the reverse.",
          f"Per-question details (prompts' memory block, both SQLs): {log_path}"]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()