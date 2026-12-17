"""
EvoRobust_SQL — Streamlit demo
==============================
Run from the repo root:
    pip install "streamlit>=1.36,<1.50" pandas
    streamlit run demo/app.py

Four tabs:
  1. Text→SQL          question → SQL → executed on the Spider DB, vs gold
  2. Noise attack      perturb the question with a NoiseProfile, compare SQL/result
  3. 4 configurations  baseline / +Semantic RAG / +ReasoningBank / both (live + saved reports)
  4. EA results        winning NoiseProfile + per-generation fitness history

The pipeline code is reused unmodified (same calls as scripts/generate_predictions.py,
Semantic Layer off — matching src/robustness/compare_configs.py). ReasoningBank runs
FROZEN on a temporary copy of a saved memory, so the demo never changes a memory
used by the experiments and costs 1 LLM call per question (no self-consistency).
"""
import difflib
import html
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
load_dotenv(ROOT / ".env")

from src.robustness.genome import NoiseProfile, apply_profile_to_text  # noqa: E402
from src.robustness.noise_operators import ALL_OPERATOR_NAMES  # noqa: E402

st.set_page_config(page_title="EvoRobust_SQL demo", page_icon="🧬", layout="wide")

CONFIGS = {
    "baseline":                        {"rag": False, "rb": False, "label": "Baseline"},
    "semantic_rag":                    {"rag": True,  "rb": False, "label": "+ Semantic RAG"},
    "reasoning_bank":                  {"rag": False, "rb": True,  "label": "+ ReasoningBank"},
    "semantic_rag_and_reasoning_bank": {"rag": True,  "rb": True,  "label": "+ RAG + ReasoningBank"},
}
DEFAULT_PROFILE = {
    "intensity": 0.3,
    "operator_weights": {op: 1.0 for op in ALL_OPERATOR_NAMES},
    "ops_per_word": 1,
}

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar: paths + environment
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Cấu hình")
    spider_dir = st.text_input("Thư mục Spider", "data/raw/spider")
    dev_path = st.text_input("File câu hỏi", f"{spider_dir}/dev.json")
    db_dir = st.text_input("Thư mục database", f"{spider_dir}/database")
    chroma_dir = st.text_input("ChromaDB (Semantic RAG)", "./data/embeddings/chroma_db")
    rb_cfg_path = st.text_input("ReasoningBank config", "./configs/reasoning_config.yaml")
    rb_memory_src = st.text_input("Memory ReasoningBank (chỉ đọc)",
                                  "results/demo_memory/memory")
    robust_dir = st.text_input("Output EvoRobust", "output/robustness")
    top_k = st.slider("Semantic RAG top-k", 1, 5, 3)
    delay = st.slider("Delay giữa các lần gọi LLM (s)", 0.0, 3.0, 1.0, 0.5)
    sample_all = st.toggle(
        "Sample values cho mọi cột không phải số", value=False,
        help="Bật SAMPLE_ALL_NONNUMERIC: prompt có thêm giá trị mẫu của các cột kiểu "
             "bool/date/... (vd Is_male: 'F','T'). Tắt = đúng prompt của paper.")
    os.environ["SAMPLE_ALL_NONNUMERIC"] = "1" if sample_all else "0"
    st.caption("ReasoningBank retrieval (chỉ áp dụng trong demo)")
    rb_agg = st.radio("Cách tính similarity", ["knn", "max"], horizontal=True,
                      help="knn: điểm = tổng sim của các câu ví dụ thuộc strategy trong top-k "
                           "câu gần nhất, chia k (cấu hình paper). max: sim của câu ví dụ "
                           "gần nhất của strategy.")
    rb_min_sim = st.slider("Ngưỡng min_similarity", 0.0, 1.0, 0.4, 0.05)

    st.divider()
    st.caption("Môi trường")
    st.code(f"project : {os.getenv('GOOGLE_CLOUD_PROJECT')}\n"
            f"region  : {os.getenv('VERTEX_AI_LOCATION', 'us-east5')}\n"
            f"model   : {os.getenv('MODEL_NAME')}", language=None)

# ─────────────────────────────────────────────────────────────────────────────
# Cached resources
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_dev(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Khởi tạo SQLGenerator…")
def get_generator():
    from src.generation.sql_generator import SQLGenerator
    return SQLGenerator()


@st.cache_resource(show_spinner="Nạp ChromaDB (Semantic RAG)…")
def get_retriever(persist_dir):
    from src.retrieval.retriever import SpiderRetriever
    return SpiderRetriever(persist_dir=persist_dir, collection_prefix="spider")


@st.cache_resource(show_spinner="Nạp ReasoningBank (frozen copy)…")
def get_reasoning_bank(memory_src, cfg_path):
    import yaml
    from src.reasoning.reasoning_pipeline import ReasoningBankPipeline
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) if Path(cfg_path).exists() else {}
    tmp = Path(tempfile.mkdtemp(prefix="evorobust_demo_mem_"))
    if Path(memory_src).exists():
        shutil.copytree(memory_src, tmp, dirs_exist_ok=True)
    rb = ReasoningBankPipeline(db_path=str(tmp / "reasoning_bank.db"),
                               chromadb_path=str(tmp / "chromadb"), config=cfg)
    rb.config.update({  # same switches as --rb_frozen
        "allow_gold_sql": False,
        "enable_self_consistency_judging": False,
        "enable_distillation": False,
        "enable_consolidation": False,
        "consolidation_frequency": 10 ** 9,
    })
    return rb


def load_profile_file():
    p = Path(robust_dir) / "ea_search" / "winning_noise_profile.json"
    if p.exists():
        return json.load(open(p, encoding="utf-8")), p
    return None, p


# ─────────────────────────────────────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────
def db_file(db_id):
    return os.path.join(db_dir, db_id, f"{db_id}.sqlite")


def run_config(question, db_id, cfg_name):
    """Wrapper: show the API's error body instead of a bare traceback."""
    import requests
    try:
        # A 403 "eligible paid billing account" can be intermittent right after a
        # billing upgrade (the change reaches Google's servers gradually): retry a few times.
        for attempt in range(4):
            try:
                return _run_config(question, db_id, cfg_name)
            except requests.HTTPError as e:
                r = e.response
                transient = r is not None and r.status_code == 403 and "billing" in r.text
                if not transient or attempt == 3:
                    raise
                st.toast(f"403 billing, thử lại lần {attempt + 2}/4…")
                time.sleep(3 * (attempt + 1))
    except requests.HTTPError as e:
        r = e.response
        body = r.text if r is not None else str(e)
        try:
            err = json.loads(body)
            err = err[0] if isinstance(err, list) else err
            msg = err.get("error", {})
            body = f"{msg.get('status')}: {msg.get('message')}"
        except Exception:
            pass
        code = r.status_code if r is not None else "?"
        hints = {
            401: "Token hết hạn hoặc sai. Chạy `gcloud auth login` rồi khởi động lại app.",
            403: "Kiểm tra billing (đã Upgrade chưa), role Vertex AI User, và account gcloud đang active.",
            404: "Sai model ID hoặc region.",
            429: "Hết quota. Đợi 1 phút hoặc tăng delay.",
        }
        st.error(f"**Vertex AI trả về {code}**\n\n`{body}`\n\n{hints.get(code, '')}")
        st.stop()


def rb_diagnostics(rb, question):
    """Explain a retrieval: every active strategy with its k-NN similarity to the
    question (the score ReasoningBank gates on) vs the min_similarity threshold.
    Read-only; uses the same MemoryRetrieval methods as retrieve_strategies()."""
    d = {"error": None, "rows": []}
    try:
        mr = rb.memory_retrieval
        cfg = mr.config
        d.update({
            "memory_db": getattr(rb.memory_store, "db_path", "?"),
            "min_similarity": cfg.get("min_similarity"),
            "min_success_rate": cfg.get("min_success_rate"),
            "mode": f"{cfg.get('similarity_mode')}/{cfg.get('example_aggregation')}"
                    f" (k={cfg.get('knn_k')})",
        })
        cands = rb.memory_store.get_all_strategies(active_only=True)
        d["n_strategies"] = len(cands)
        d["n_examples"] = sum(len(mr._example_questions(s)) for s in cands)
        q = mr._embed(question)
        knn = (mr._knn_scores(cands, q) if q is not None
               and cfg.get("example_aggregation") == "knn" else {})
        if q is None:
            d["error"] = "Không tạo được embedding cho câu hỏi"
        ctx = None
        for s in cands:
            sim = knn.get(s.strategy_id)
            if sim is None:  # no example questions -> template similarity path
                if ctx is None:
                    from src.reasoning.memory_retrieval import RetrievalContext
                    ctx = RetrievalContext(query=question, database="", schema={})
                sim = mr._calculate_similarity(s, ctx, query_embs={"question": q, "search": q})
            ex = mr._example_questions(s)
            best = ""
            if ex and q is not None:
                m = mr._example_matrix(s)
                qv = np.asarray(q, dtype=float); qv = qv / (np.linalg.norm(qv) or 1)
                i = int(np.argmax(m @ qv)); best = f"{float((m @ qv)[i]):.2f} · {ex[i][:70]}"
            d["rows"].append({
                "Strategy": s.name, "Similarity": round(float(sim), 3),
                "Success rate": round(float(s.success_rate), 2), "Số ví dụ": len(ex),
                "Câu ví dụ gần nhất": best,
                "Qua ngưỡng": "✅" if (sim >= cfg.get("min_similarity", 0)
                                      and s.success_rate >= cfg.get("min_success_rate", 0)) else "❌",
            })
        d["rows"].sort(key=lambda r: r["Similarity"], reverse=True)
    except Exception as e:
        d["error"] = f"{type(e).__name__}: {e}"
    return d


def _run_config(question, db_id, cfg_name):
    """Same flow as scripts/generate_predictions.py for one question."""
    from src.models.google_genai import LLM_USAGE
    from utils.sql_schema import load_full_db_context

    cfg = CONFIGS[cfg_name]
    # Load (cached) resources BEFORE starting the timer: the first call loads
    # ChromaDB + embedding models + copies the memory, which is one-off
    # start-up cost, not inference time.
    gen = get_generator()
    retriever = get_retriever(chroma_dir) if cfg["rag"] else None
    rb = get_reasoning_bank(rb_memory_src, rb_cfg_path) if cfg["rb"] else None
    if rb:
        rb.memory_retrieval.config.update({"example_aggregation": rb_agg,
                                           "min_similarity": float(rb_min_sim)})
    db_path = db_file(db_id)
    before = LLM_USAGE.snapshot()
    t0 = time.time()
    out = {"rag": [], "strategies": [], "rb_fallback": False}

    few_shot = None
    if retriever:
        res = retriever.retrieve_similar_questions(question, n_results=top_k)
        few_shot = res.get("results")
        out["rag"] = few_shot or []

    sql = ""
    if rb:
        ctx = load_full_db_context(db_id, db_dir)
        r = rb.generate_with_reasoning(
            question=question, db_id=db_id, schema=ctx.get("schema", {}),
            gold_sql=None, db_path=None,  # frozen: no self-consistency labelling
            sql_generator=lambda q, strategy_hints=None, temperature=0.0: gen.generate(
                q, db_path, few_shot_examples=few_shot,
                strategy_hints=strategy_hints, temperature=temperature))
        sql = r.get("sql", "") or ""
        out["strategies"] = r.get("strategies_used", []) or []
        out["rb_diag"] = rb_diagnostics(rb, question)

    if not sql or sql.strip().upper() == "SELECT 1":
        out["rb_fallback"] = cfg["rb"]
        sql = gen.generate(question, db_path, few_shot_examples=few_shot)

    out["sql"] = " ".join((sql or "SELECT 1").split())
    d = LLM_USAGE.delta(LLM_USAGE.snapshot(), before)
    out["seconds"] = round(time.time() - t0, 2)
    out["llm_seconds"] = round(d["latency_s"], 2)
    out["llm_calls"] = d["http_requests"]
    return out


def execute(db_id, sql, max_rows=500, timeout_s=10):
    """Execute read-only on the Spider DB. Returns (df, rows, error)."""
    try:
        con = sqlite3.connect(f"file:{db_file(db_id)}?mode=ro", uri=True)
        con.text_factory = lambda b: b.decode(errors="ignore")
        deadline = time.time() + timeout_s
        con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows)
        cols = [d[0] for d in cur.description] if cur.description else []
        con.close()
        return pd.DataFrame(rows, columns=cols), rows, None
    except Exception as e:
        return None, None, str(e)


def _norm(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, str):
        return v.strip().lower()
    return v


def ex_match(pred_rows, gold_rows, gold_sql):
    """Execution match (demo version): ordered if gold has ORDER BY, else multiset."""
    if pred_rows is None or gold_rows is None:
        return False
    p = [tuple(_norm(v) for v in r) for r in pred_rows]
    g = [tuple(_norm(v) for v in r) for r in gold_rows]
    if "order by" in gold_sql.lower():
        return p == g
    return Counter(p) == Counter(g)


def diff_html(clean, noisy):
    a, b = clean.split(), noisy.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if op == "equal":
            out.append(html.escape(" ".join(b[j1:j2])))
        else:
            if i2 > i1:
                out.append(f"<span style='color:#9aa0a6;text-decoration:line-through'>"
                           f"{html.escape(' '.join(a[i1:i2]))}</span>")
            if j2 > j1:
                out.append(f"<span style='background:#f8d7da;color:#842029;border-radius:4px;"
                           f"padding:0 3px'>{html.escape(' '.join(b[j1:j2]))}</span>")
    return " ".join(out)


def verdict(ok):
    return "✅ đúng" if ok else "❌ sai"


def show_sql_result(title, res, db_id, gold_rows=None, gold_sql=None, ref_rows=None):
    """Shows SQL + result. Verdict vs gold if there is one, else vs a reference result
    (e.g. the clean question's result in a noise test), else no verdict."""
    st.markdown(f"**{title}**")
    st.code(res["sql"], language="sql")
    df, rows, err = execute(db_id, res["sql"])
    ok = None
    c1, c2, c3, c4 = st.columns(4)
    if gold_sql:
        ok = ex_match(rows, gold_rows, gold_sql)
        c1.metric("Execution match (gold)", verdict(ok))
    elif ref_rows is not None:
        ok = rows is not None and Counter(map(tuple, rows)) == Counter(map(tuple, ref_rows))
        c1.metric("Kết quả giống câu gốc", "✅ giống" if ok else "❌ khác")
    else:
        c1.metric("Số dòng kết quả", "lỗi" if err else len(rows))
    c2.metric("LLM calls", res["llm_calls"])
    c3.metric("Thời gian LLM", f"{res['llm_seconds']} s")
    c4.metric("Tổng thời gian", f"{res['seconds']} s",
              help="Tổng = LLM + truy xuất RAG/ReasoningBank + nạp schema")
    if err:
        st.error(f"Lỗi khi chạy SQL: {err}")
    else:
        st.dataframe(df, use_container_width=True, height=180)
    return ok, rows


@st.cache_data(show_spinner=False)
def read_schema(sqlite_path):
    """Tables -> columns (type, PK, FK) + row count, read directly from the SQLite file."""
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    schema = {}
    for t in tables:
        fks = {r[3]: f"{r[2]}.{r[4]}" for r in con.execute(f'PRAGMA foreign_key_list("{t}")')}
        cols = [{"Cột": c[1], "Kiểu": c[2] or "", "PK": "🔑" if c[5] else "",
                 "FK →": fks.get(c[1], "")}
                for c in con.execute(f'PRAGMA table_info("{t}")')]
        n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        schema[t] = {"columns": cols, "rows": n}
    con.close()
    return schema


def show_schema(db_id, sample_rows=0):
    path = db_file(db_id)
    if not os.path.exists(path):
        st.warning(f"Không tìm thấy {path}")
        return
    schema = read_schema(path)
    n_cols = sum(len(v["columns"]) for v in schema.values())
    st.caption(f"**{db_id}**: {len(schema)} bảng, {n_cols} cột")
    for t, info in schema.items():
        st.markdown(f"**`{t}`** · {info['rows']} dòng")
        st.dataframe(pd.DataFrame(info["columns"]), use_container_width=True, hide_index=True)
        if sample_rows:
            df, _, err = execute(db_id, f'SELECT * FROM "{t}" LIMIT {int(sample_rows)}')
            if df is not None and not df.empty:
                st.dataframe(df, use_container_width=True, hide_index=True)


def question_picker(key):
    """Returns (db_id, question, gold_sql). gold_sql is None for a real question,
    or when a Spider question has been edited (its gold no longer applies)."""
    dev = load_dev(dev_path)
    dbs = sorted({x["db_id"] for x in dev})
    mode = st.radio("Nguồn câu hỏi", ["Câu hỏi thực tế (tự nhập)", "Câu hỏi mẫu Spider dev (có gold)"],
                    horizontal=True, key=f"{key}_mode")
    real = mode.startswith("Câu hỏi thực tế")
    c1, c2 = st.columns([1, 3])
    db_id = c1.selectbox("Database", dbs, index=dbs.index("concert_singer")
                         if "concert_singer" in dbs else 0, key=f"{key}_db")
    if real:
        question = c2.text_input("Câu hỏi", "", key=f"{key}_real",
                                 placeholder="vd: List the names of female singers older than 30.")
        gold_sql = None
    else:
        items = [x for x in dev if x["db_id"] == db_id]
        i = c2.selectbox("Câu hỏi mẫu", range(len(items)),
                         format_func=lambda k: items[k]["question"], key=f"{key}_q")
        item = items[i]
        # key depends on the selected item, so picking another question resets the box
        question = st.text_input("Câu hỏi (có thể sửa)", item["question"],
                                 key=f"{key}_text_{db_id}_{i}")
        gold_sql = item.get("query", "")
        if question.strip() != item["question"].strip():
            gold_sql = None
            st.caption("✏️ Câu hỏi đã được sửa nên không còn so với gold SQL.")
    with st.expander(f"📋 Schema của `{db_id}`"):
        show_schema(db_id)
    st.session_state[f"{key}_current"] = {"db_id": db_id, "question": question, "gold": gold_sql}
    return db_id, question, gold_sql


# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────
st.title("🧬 EvoRobust_SQL")
st.caption("Đánh giá độ bền của hệ thống Text-to-SQL trước lỗi gõ phím của người dùng, "
           "với nhiễu do giải thuật tiến hoá tìm ra, và so sánh Semantic RAG / ReasoningBank.")

if not Path(dev_path).exists():
    st.error(f"Không tìm thấy `{dev_path}`. Sửa đường dẫn Spider ở thanh bên trái.")
    st.stop()

with st.sidebar:
    if st.button("🔥 Nạp trước RAG + ReasoningBank",
                 help="Bấm 1 lần trước khi trình bày để lần chạy đầu không bị chậm"):
        t = time.time()
        get_generator(); get_retriever(chroma_dir); get_reasoning_bank(rb_memory_src, rb_cfg_path)
        st.success(f"Đã nạp xong ({time.time() - t:.1f} s)")

tab0, tab1, tab2, tab3, tab4 = st.tabs(["📋 Schema DB", "① Text→SQL", "② Noise attack",
                                        "③ So sánh 4 cấu hình", "④ Kết quả EA"])

# ── Tab 0: schema browser ────────────────────────────────────────────────────
with tab0:
    all_dbs = sorted(p.name for p in Path(db_dir).iterdir()
                     if (p / f"{p.name}.sqlite").exists()) if Path(db_dir).exists() else []
    if not all_dbs:
        st.warning(f"Không có database nào trong `{db_dir}`.")
    else:
        c1, c2, c3 = st.columns([2, 2, 1])
        db0 = c1.selectbox("Database", all_dbs, index=all_dbs.index("concert_singer")
                           if "concert_singer" in all_dbs else 0, key="t0_db")
        search = c2.text_input("Tìm bảng / cột", "", key="t0_search",
                               placeholder="vd: age, singer_id …").strip().lower()
        n_sample = c3.number_input("Dòng mẫu", 0, 20, 3, key="t0_sample")

        if search:  # search across ALL databases
            hits = []
            for d in all_dbs:
                for t, info in read_schema(db_file(d)).items():
                    for col in info["columns"]:
                        if search in t.lower() or search in col["Cột"].lower():
                            hits.append({"db_id": d, "Bảng": t, **col})
            st.caption(f"{len(hits)} kết quả cho “{search}” trên {len(all_dbs)} database")
            st.dataframe(pd.DataFrame(hits), use_container_width=True, hide_index=True, height=300)
            st.divider()

        schema0 = read_schema(db_file(db0))
        overview = pd.DataFrame([{"Bảng": t, "Số cột": len(v["columns"]), "Số dòng": v["rows"],
                                  "Các cột": ", ".join(c["Cột"] for c in v["columns"])}
                                 for t, v in schema0.items()])
        st.dataframe(overview, use_container_width=True, hide_index=True)
        fk_edges = [f"{t}.{c['Cột']} → {c['FK →']}" for t, v in schema0.items()
                    for c in v["columns"] if c["FK →"]]
        if fk_edges:
            st.markdown("**Khoá ngoại:** " + " · ".join(f"`{e}`" for e in fk_edges))
        st.divider()
        show_schema(db0, sample_rows=n_sample)

# ── Tab 1 ────────────────────────────────────────────────────────────────────
with tab1:
    db_id, question, gold_sql = question_picker("t1")
    cfg_name = st.radio("Cấu hình", list(CONFIGS), horizontal=True,
                        format_func=lambda k: CONFIGS[k]["label"], key="t1_cfg")
    if st.button("▶ Sinh SQL", type="primary", key="t1_run", disabled=not question.strip()):
        with st.spinner("Đang gọi Llama 4 Maverick…"):
            res = run_config(question, db_id, cfg_name)
        if gold_sql:
            gdf, grows, _ = execute(db_id, gold_sql)
            left, right = st.columns(2)
            with left:
                show_sql_result("SQL sinh ra", res, db_id, grows, gold_sql)
            with right:
                st.markdown("**Gold SQL (Spider)**")
                st.code(gold_sql, language="sql")
                st.dataframe(gdf, use_container_width=True, height=180)
        else:
            show_sql_result("SQL sinh ra", res, db_id)
        if res["rag"]:
            with st.expander(f"Semantic RAG: {len(res['rag'])} ví dụ được truy xuất"):
                st.dataframe(pd.DataFrame([{"similarity": e.get("similarity_score"),
                                            "question": e.get("question"),
                                            "sql": e.get("sql_query") or e.get("query")}
                                           for e in res["rag"]]), use_container_width=True)
        if CONFIGS[cfg_name]["rb"]:
            with st.expander(f"ReasoningBank: {len(res['strategies'])} strategy được dùng",
                             expanded=not res["strategies"]):
                for s in res["strategies"]:
                    st.markdown(f"- **{s}**")
                if res["rb_fallback"]:
                    st.info("ReasoningBank không trả về SQL, đã fallback sang sinh SQL thường.")
                d = res.get("rb_diag") or {}
                st.caption(f"Memory: `{d.get('memory_db')}` · {d.get('n_strategies')} strategy, "
                           f"{d.get('n_examples')} câu ví dụ · mode {d.get('mode')} · "
                           f"ngưỡng similarity ≥ {d.get('min_similarity')}, "
                           f"success rate ≥ {d.get('min_success_rate')}")
                if d.get("error"):
                    st.error(d["error"])
                if d.get("rows"):
                    st.dataframe(pd.DataFrame(d["rows"]), use_container_width=True, hide_index=True)

# ── Tab 2 ────────────────────────────────────────────────────────────────────
with tab2:
    winner, winner_path = load_profile_file()
    profile_dict = (winner or {}).get("profile", DEFAULT_PROFILE)
    st.caption(f"NoiseProfile: `{winner_path}`" if winner
               else "Chưa có winning_noise_profile.json, đang dùng profile mặc định (trọng số đều).")

    db_id2, question2, gold_sql2 = question_picker("t2")
    c1, c2, c3 = st.columns(3)
    intensity = c1.slider("Intensity (tỉ lệ từ bị nhiễu)", 0.05, 0.6,
                          float(profile_dict["intensity"]), 0.05, key="t2_int")
    ops = c2.slider("Ops per word", 1, 3, int(profile_dict["ops_per_word"]), key="t2_ops")
    seed = c3.number_input("Seed", 0, 10_000, 7, key="t2_seed")
    profile = NoiseProfile.from_dict({**profile_dict, "intensity": intensity, "ops_per_word": ops})
    noisy = apply_profile_to_text(profile, question2, random.Random(int(seed)))

    st.markdown("**Câu hỏi sau khi thêm nhiễu**")
    st.markdown(f"<div style='font-size:1.15rem;line-height:1.8'>{diff_html(question2, noisy)}</div>",
                unsafe_allow_html=True)
    noisy = st.text_input("Có thể sửa câu nhiễu thủ công", noisy,
                          key=f"t2_noisy_{hash((question2, intensity, ops, int(seed)))}")
    st.session_state["t2_noisy_current"] = noisy

    cfg2 = st.radio("Cấu hình", list(CONFIGS), horizontal=True,
                    format_func=lambda k: CONFIGS[k]["label"], key="t2_cfg")
    if st.button("▶ So sánh câu gốc và câu nhiễu", type="primary", key="t2_run",
                 disabled=not question2.strip()):
        grows2 = execute(db_id2, gold_sql2)[1] if gold_sql2 else None
        with st.spinner("Câu gốc…"):
            r_clean = run_config(question2, db_id2, cfg2)
        time.sleep(delay)
        with st.spinner("Câu nhiễu…"):
            r_noisy = run_config(noisy, db_id2, cfg2)
        left, right = st.columns(2)
        with left:
            ok_c, rows_c = show_sql_result("Câu gốc", r_clean, db_id2, grows2, gold_sql2)
        with right:
            # no gold -> judge the noisy answer against the clean answer
            ok_n, _ = show_sql_result("Câu nhiễu", r_noisy, db_id2, grows2, gold_sql2,
                                      ref_rows=None if gold_sql2 else (rows_c or []))
        if gold_sql2:
            if ok_c and not ok_n:
                st.error("💥 Nhiễu đã làm hệ thống sinh SQL sai.")
            elif ok_c and ok_n:
                st.success("🛡️ Hệ thống vẫn đúng dù câu hỏi bị nhiễu. Thử tăng intensity hoặc đổi seed.")
            st.markdown("**Gold SQL**")
            st.code(gold_sql2, language="sql")
        elif ok_n:
            st.success("🛡️ Câu nhiễu cho cùng kết quả với câu gốc.")
        else:
            st.error("💥 Nhiễu làm thay đổi kết quả so với câu gốc.")

# ── Tab 3 ────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Chạy trực tiếp")
    st.caption("Dùng câu hỏi gốc, câu nhiễu và database đang chọn ở tab ②. Có gold SQL thì "
               "so với gold; câu hỏi thực tế thì so kết quả câu nhiễu với câu gốc của cùng cấu hình.")
    cur = st.session_state.get("t2_current", {})
    q_clean = cur.get("question", "")
    q_noisy = st.session_state.get("t2_noisy_current", "")
    gold3 = cur.get("gold")
    st.markdown(f"- Gốc: `{q_clean}`\n- Nhiễu: `{q_noisy}`")
    run_clean_too = st.checkbox("Chạy cả câu gốc (gấp đôi số lần gọi LLM)", value=True,
                                disabled=not gold3,
                                help="Không có gold thì bắt buộc chạy câu gốc để làm mốc so sánh")
    if st.button("▶ Chạy 4 cấu hình", type="primary", key="t3_run",
                 disabled=not (q_clean.strip() and q_noisy.strip())):
        db3 = cur["db_id"]
        grows3 = execute(db3, gold3)[1] if gold3 else None
        rows, prog = [], st.progress(0.0)
        variants = [("gốc", q_clean), ("nhiễu", q_noisy)] if (run_clean_too or not gold3) \
            else [("nhiễu", q_noisy)]
        total, k = len(CONFIGS) * len(variants), 0
        for name in CONFIGS:
            row = {"Cấu hình": CONFIGS[name]["label"]}
            res_rows = {}
            for tag, q in variants:
                r = run_config(q, db3, name)
                _, prow, err = execute(db3, r["sql"])
                res_rows[tag] = prow
                row[f"SQL ({tag})"] = r["sql"]
                if gold3:
                    row[f"EX ({tag})"] = verdict(ex_match(prow, grows3, gold3))
                else:
                    row[f"Số dòng ({tag})"] = "lỗi" if err else len(prow)
                k += 1
                prog.progress(k / total)
                time.sleep(delay)
            if not gold3:
                a, b = res_rows.get("gốc"), res_rows.get("nhiễu")
                same = a is not None and b is not None and \
                    Counter(map(tuple, a)) == Counter(map(tuple, b))
                row["Nhiễu giữ nguyên kết quả"] = "✅" if same else "❌"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if gold3:
            st.caption(f"Gold SQL: `{gold3}`")

    st.divider()
    st.subheader("Kết quả đã chạy trên toàn bộ Spider dev")
    rep = None
    for p in [Path(robust_dir) / "comparison" / "comparison_report.json",
              Path("output/robustness_smoke/comparison/comparison_report.json")]:
        if p.exists():
            rep, rep_path = json.load(open(p, encoding="utf-8")), p
            break
    if rep:
        st.markdown(f"**Robustness ablation trên tập nhiễu do EA tìm ra** (`{rep_path}`)")
        df = pd.DataFrame(rep["configs"])
        df["config"] = df["config"].map(lambda c: CONFIGS.get(c, {}).get("label", c))
        show = df[["config", "exact_match_accuracy", "execution_accuracy", "error_rate",
                   "error_rate_reduction_vs_baseline", "total_evaluated"]].rename(columns={
            "config": "Cấu hình", "exact_match_accuracy": "EM", "execution_accuracy": "EX",
            "error_rate": "Error rate", "error_rate_reduction_vs_baseline": "Giảm lỗi vs baseline",
            "total_evaluated": "N"})
        st.dataframe(show.style.format({c: "{:.2%}" for c in
                                        ["EM", "EX", "Error rate", "Giảm lỗi vs baseline"]}),
                     use_container_width=True, hide_index=True)
        st.bar_chart(df.set_index("config")["error_rate"])
    else:
        md = Path("output/robustness_smoke/comparison/comparison_report.md")
        if md.exists():
            st.markdown(md.read_text(encoding="utf-8"))
        else:
            st.info("Chưa có comparison_report. Hãy chạy scripts/run_robustness_eval.py.")

    main_tbl = Path("results/ablation/spider/online/analysis/main_table.csv")
    if main_tbl.exists():
        st.markdown("**Ablation trên Spider dev sạch** (`results/ablation/spider/online`)")
        mt = pd.read_csv(main_tbl)
        cols = [c for c in ["config", "n_orders", "em_mean", "ex_mean", "calls_mean",
                            "wall_s_mean"] if c in mt.columns]
        st.dataframe(mt[cols].style.format({"em_mean": "{:.1%}", "ex_mean": "{:.1%}",
                                            "calls_mean": "{:.2f}", "wall_s_mean": "{:.1f}"}),
                     use_container_width=True, hide_index=True)

# ── Tab 4 ────────────────────────────────────────────────────────────────────
with tab4:
    winner, winner_path = load_profile_file()
    hist_path = Path(robust_dir) / "ea_search" / "ea_search_history.json"
    if not winner:
        st.info(f"Chưa có `{winner_path}`. Chạy Phase 1:\n\n"
                "`python scripts/run_robustness_eval.py --questions data/raw/spider/dev.json "
                "--db data/raw/spider/database --output_dir output/robustness`")
    else:
        prof = winner["profile"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best fitness", f"{winner['fitness']:.4f}")
        c2.metric("Clean error rate", f"{winner['clean_error_rate']:.1%}")
        c3.metric("Intensity", f"{prof['intensity']:.2f}")
        c4.metric("Ops per word", prof["ops_per_word"])
        st.caption(f"Fitness = mức tăng error rate do nhiễu − λ × realism penalty. "
                   f"Sample size {winner.get('sample_size')}, seed {winner.get('seed')}.")

        w = pd.Series(prof["operator_weights"]).sort_values(ascending=False)
        st.markdown("**Trọng số các toán tử nhiễu trong profile thắng**")
        st.bar_chart(w / w.sum())

        if hist_path.exists():
            hist = json.load(open(hist_path, encoding="utf-8"))
            h = pd.DataFrame([{
                "generation": x["generation"],
                "best_fitness": x["best_fitness"],
                "mean_fitness": x["mean_fitness"],
                "noisy_error_rate": x.get("best_result", {}).get("noisy_error_rate"),
            } for x in hist]).set_index("generation")
            st.markdown("**Quá trình tiến hoá**")
            st.line_chart(h[["best_fitness", "mean_fitness"]])
            if h["noisy_error_rate"].notna().any():
                st.line_chart(h[["noisy_error_rate"]])

        st.markdown("**Ví dụ áp dụng profile thắng lên câu hỏi dev** (không gọi LLM)")
        dev = load_dev(dev_path)
        rng = random.Random(0)
        p = NoiseProfile.from_dict(prof)
        for x in rng.sample(dev, min(6, len(dev))):
            n = apply_profile_to_text(p, x["question"], random.Random(rng.random()))
            st.markdown(f"<div style='margin:6px 0'>{diff_html(x['question'], n)}</div>",
                        unsafe_allow_html=True)