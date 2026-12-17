"""Majority vote with a 'simplest query' tie-break inside the winning cluster.

Same vote as utils/run_artifacts.write_majority_vote_tsv (largest execution
cluster of the self-consistency candidates; ties -> the primary's cluster,
else the lowest temperature), but instead of returning the lowest-temperature
member of that cluster it returns the SIMPLEST member: fewest SELECTs
(subqueries), then fewest JOINs, then fewest tokens. All members of a cluster
return the same rows on the dev database, so the choice changes how the
answer is written, not what it returns there.

No LLM calls. Usage (repo root):
  python scripts/simplest_in_majority.py --run results/ablation_v2c/spider/online/full \
      --db data/raw/spider/database
writes <run>/seed-none.majority_simplest.tsv
"""
import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path


def run_sql(db_path, sql, timeout=10.0):
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
        con.text_factory = lambda b: b.decode(errors="ignore")
        cur = con.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(5000)
        con.close()
        return True, rows
    except Exception:
        return False, None


def result_key(sql, rows):
    norm = [tuple(str(v) for v in r) for r in rows]
    if re.search(r"\border\s+by\b", sql, re.I):
        return ("ordered", tuple(norm))
    return ("bag", tuple(sorted(norm)))


def simplicity(sql):
    u = sql.upper()
    return (u.count("SELECT"), len(re.findall(r"\bJOIN\b", u)), len(sql.split()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--seed", default="none")
    a = ap.parse_args()
    run = Path(a.run)
    pred_lines = [l.rstrip("\n") for l in open(run / f"seed-{a.seed}.tsv", encoding="utf-8") if l.strip()]
    trace = {}
    for l in open(run / f"seed-{a.seed}.trace.jsonl", encoding="utf-8"):
        l = l.strip()
        if l:
            try:
                t = json.loads(l)
                trace[int(t["idx"])] = t
            except Exception:
                pass
    out, stats = [], defaultdict(int)
    for i, line in enumerate(pred_lines):
        primary, _, db_id = line.partition("\t")
        cands = ((trace.get(i) or {}).get("self_consistency") or {}).get("candidates") or []
        cands = [c for c in cands if (c.get("sql") or "").strip()]
        if not cands:
            stats["no_candidates"] += 1
            out.append(line)
            continue
        db_path = Path(a.db) / db_id / f"{db_id}.sqlite"
        clusters = defaultdict(list)
        p_ok, p_rows = run_sql(db_path, primary)
        p_key = result_key(primary, p_rows) if p_ok else None
        for c in cands:
            ok, rows = run_sql(db_path, c["sql"])
            if ok:
                clusters[result_key(c["sql"], rows)].append(c)
        if not clusters:
            stats["all_failed"] += 1
            out.append(line)
            continue
        big = max(len(v) for v in clusters.values())
        largest = [k for k, v in clusters.items() if len(v) == big]
        if p_key in largest:
            key = p_key
        else:
            key = min(largest, key=lambda k: min(c.get("temperature", 0.0) for c in clusters[k]))
        members = clusters[key]
        best = min(members, key=lambda c: (simplicity(c["sql"]), c.get("temperature", 0.0)))
        default = min(members, key=lambda c: c.get("temperature", 0.0))
        stats["changed_vs_majority"] += int(" ".join(best["sql"].split()) != " ".join(default["sql"].split()))
        out.append(f"{' '.join(best['sql'].split())}\t{db_id}")
    dst = run / f"seed-{a.seed}.majority_simplest.tsv"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(dict(stats), "->", dst)


if __name__ == "__main__":
    main()