"""Exemplar-guided choice inside the majority cluster (no LLM calls).

Majority vote over the self-consistency candidates exactly as
utils/run_artifacts.write_majority_vote_tsv does (largest execution cluster;
ties -> the primary's cluster, else the lowest temperature). Inside the
winning cluster every member returns the same rows, so EX is unchanged on the
dev DB; we pick the member whose SQL *structure* is closest to the gold SQL of
the TRAINING examples the RAG step already retrieved for this question
(trace["rag"], split == train). Only training-set SQL is used: no dev gold.

Usage (repo root):
  python scripts/exemplar_rerank.py --run results/ablation_v2c/spider/online/full \
      --db data/raw/spider/database --spider_dir data/raw/spider
writes <run>/seed-none.majority_exemplar.tsv
"""
import argparse
import difflib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

KW = {"select", "from", "where", "group", "by", "having", "order", "limit", "join", "on", "as",
      "and", "or", "not", "in", "like", "between", "is", "null", "distinct", "count", "sum",
      "avg", "min", "max", "asc", "desc", "union", "intersect", "except", "exists",
      "=", "!=", "<>", ">", "<", ">=", "<=", "(", ")", ","}


def skeleton(sql):
    s = re.sub(r"'[^']*'|\"[^\"]*\"", " v ", sql.lower())
    s = re.sub(r"\b\d+(\.\d+)?\b", " v ", s)
    s = re.sub(r"\bt\d+\.", "", s)                       # alias prefixes
    s = re.sub(r"\bas\s+t\d+\b", " ", s)                  # alias definitions
    toks = re.findall(r"[a-z_]+|!=|<>|>=|<=|[=<>(),*]", s)
    out = []
    for t in toks:
        if t in KW or t == "*":
            out.append(t)
        elif t == "v":
            out.append("v")
        else:
            out.append("c")                                # any column / table name
    return out


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def run_sql(db_path, sql):
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
        con.text_factory = lambda b: b.decode(errors="ignore")
        rows = con.execute(sql).fetchmany(5000)
        con.close()
        return True, rows
    except Exception:
        return False, None


def result_key(sql, rows):
    norm = [tuple(str(v) for v in r) for r in rows]
    return ("ordered", tuple(norm)) if re.search(r"\border\s+by\b", sql, re.I) else ("bag", tuple(sorted(norm)))


def norm_q(q):
    return " ".join((q or "").lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--spider_dir", default="data/raw/spider")
    ap.add_argument("--seed", default="none")
    a = ap.parse_args()

    train_sql = {}
    for name in ("train_spider.json", "train_others.json"):
        p = Path(a.spider_dir) / name
        if p.exists():
            for ex in json.load(open(p, encoding="utf-8")):
                train_sql.setdefault(norm_q(ex["question"]), ex["query"])
    dev_q = {norm_q(ex["question"]) for ex in json.load(open(Path(a.spider_dir) / "dev.json", encoding="utf-8"))}
    print(f"train questions indexed: {len(train_sql)}")

    run = Path(a.run)
    lines = [l.rstrip("\n") for l in open(run / f"seed-{a.seed}.tsv", encoding="utf-8") if l.strip()]
    trace = {}
    for l in open(run / f"seed-{a.seed}.trace.jsonl", encoding="utf-8"):
        try:
            t = json.loads(l)
            trace[int(t["idx"])] = t
        except Exception:
            pass

    out, st = [], defaultdict(int)
    for i, line in enumerate(lines):
        primary, _, db_id = line.partition("\t")
        t = trace.get(i) or {}
        cands = [c for c in ((t.get("self_consistency") or {}).get("candidates") or []) if (c.get("sql") or "").strip()]
        if not cands:
            st["no_candidates"] += 1
            out.append(line)
            continue
        dbp = Path(a.db) / db_id / f"{db_id}.sqlite"
        clusters = defaultdict(list)
        ok, rows = run_sql(dbp, primary)
        pkey = result_key(primary, rows) if ok else None
        for c in cands:
            ok, rows = run_sql(dbp, c["sql"])
            if ok:
                clusters[result_key(c["sql"], rows)].append(c)
        if not clusters:
            st["all_failed"] += 1
            out.append(line)
            continue
        big = max(len(v) for v in clusters.values())
        largest = [k for k, v in clusters.items() if len(v) == big]
        key = pkey if pkey in largest else min(largest, key=lambda k: min(c.get("temperature", 0.0) for c in clusters[k]))
        members = clusters[key]
        default = min(members, key=lambda c: c.get("temperature", 0.0))

        ex_sql = []
        for e in t.get("rag") or []:
            q = norm_q(e.get("question"))
            if (e.get("split") in (None, "train")) and q in train_sql and q not in dev_q:
                ex_sql.append(skeleton(train_sql[q]))
        if not ex_sql:
            st["no_train_exemplar"] += 1
            best = default
        else:
            st["with_exemplar"] += 1
            score = lambda c: max(sim(skeleton(c["sql"]), s) for s in ex_sql)
            best = max(members, key=lambda c: (round(score(c), 6), -c.get("temperature", 0.0)))
        if " ".join(best["sql"].split()) != " ".join(default["sql"].split()):
            st["changed_vs_majority"] += 1
        out.append(f"{' '.join(best['sql'].split())}\t{db_id}")

    dst = run / f"seed-{a.seed}.majority_exemplar.tsv"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(dict(st), "->", dst)


if __name__ == "__main__":
    main()