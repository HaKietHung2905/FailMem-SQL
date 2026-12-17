# FailMem-SQL

Text-to-SQL research code for Spider and WikiSQL. An LLM generates SQL from a
question, helped by up to three optional components, and the project measures
what each component adds:

- **Semantic Layer** (`--use_semantic`): rule-based business and domain hints
  (`semantic_layer/`, `src/semantic/`).
- **Semantic RAG** (`--use_chromadb`): the top-k similar training examples,
  retrieved from a ChromaDB index (`src/retrieval/`).
- **ReasoningBank** (`--use_reasoning_bank`): a self-evolving memory that learns
  from its own successes and failures during the run, with self-consistency
  labelling (`src/reasoning/`). The current variant, "v2c", stores
  LLM-distilled memory items and arbitrates between the answer with memory and
  the answer without it (`configs/reasoning_config.yaml`).

A separate robustness study (`src/robustness/`) uses an evolutionary search to
find the question noise that hurts the model most, builds a fixed noisy dev
set from it, and re-runs the comparison on that set.

![Architecture](Text2sql_arhitechture.png)

## Repository layout

```
scripts/            command-line entry points (see below)
src/data/           Spider and WikiSQL download, loading and conversion
src/generation/     SQL generator (prompting + LLM call)
src/models/         LLM clients (Vertex AI MaaS, Google AI Studio) and prompt templates
src/retrieval/      ChromaDB index and retrieval (Semantic RAG)
src/reasoning/      ReasoningBank memory, self-consistency, memory arbitration
src/robustness/     noise operators, evolutionary search, 4-way comparison
src/evaluation/     EM / EX evaluators, hardness levels
src/others/         one-off analysis scripts
semantic_layer/     Semantic Layer rules and config
utils/              shared helpers (I/O, schema, logging, run manifests)
configs/            YAML configs; reasoning_config*.yaml drive ReasoningBank
results/ablation/   committed component-ablation runs (Spider dev, online protocol)
output/             committed robustness smoke-test outputs
demo/app.py         Streamlit demo
notebooks/          exploration and result analysis
main.py             shortcut for scripts/download_spider.py
```

There is no automated test suite yet.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### LLM credentials

Put these in a `.env` file at the repo root (it is loaded automatically) or
export them.

The runs in `results/ablation` used **Llama 4 Maverick on Vertex AI**
(`meta/llama-4-maverick-17b-128e-instruct-maas`), which is the default:

```bash
USE_VERTEX_AI=true
GOOGLE_CLOUD_PROJECT=<your-gcp-project>
VERTEX_AI_LOCATION=us-central1          # optional
# and authenticate: gcloud auth application-default login
```

To use a Gemini model through Google AI Studio instead:

```bash
GEMINI_API_KEY=<your-key>               # or GOOGLE_API_KEY
MODEL_NAME=gemini-2.0-flash             # any model your key can reach
```

`MODEL_NAME` (or `GEMINI_MODEL`) overrides the default model in both cases.

### Data

All commands below run from the repo root.

**Spider** (questions, schemas and SQLite databases):

```bash
python main.py --full                   # same as: python scripts/download_spider.py --full
python main.py --verify                 # check what is in data/raw/spider
```

This writes `data/raw/spider/{train_spider.json, dev.json, tables.json, database/}`.

**WikiSQL:**

```bash
python scripts/download_wikisql.py      # writes data/raw/wikisql/{train,dev,test}.json and tables.json
```

The WikiSQL SQLite databases and the converted question file
`data/raw/wikisql/dev_wiki_format.json` are produced by the first run of
`scripts/evaluate_wikisql.py` (its steps 1 and 2).

**Retrieval index** (needed for `--use_chromadb`):

```bash
python scripts/build_chromadb.py --data-dir data/raw/spider --persist-dir data/embeddings/chroma_db
python scripts/build_chromadb_wikisql.py --data-dir data/raw/wikisql --persist-dir data/embeddings/chroma_db
```

**Official Spider evaluator** (needed for Spider EM/EX in the ablation):

```bash
git clone https://github.com/taoyds/test-suite-sql-eval third_party/test-suite-sql-eval
```

## Generating predictions

`scripts/generate_predictions.py` is the core runner. Each component is a flag:

```bash
python scripts/generate_predictions.py \
    --questions data/raw/spider/dev.json \
    --db data/raw/spider/database \
    --output results/predictions_full.tsv \
    --use_semantic --use_chromadb --use_reasoning_bank \
    --rb_memory_dir results/memory_full --fresh_memory
```

Useful options: `--limit N` for a quick run, `--resume` to continue an
interrupted run, `--shuffle_seed S` to change the question order,
`--rb_frozen` to stop memory updates, `--top_k` for the number of retrieved
examples. Each run writes a `.manifest.json` next to the TSV with the exact
arguments, git commit and model.

For long WikiSQL runs, `run_with_checkpoints.sh <config>` calls the same
script in chunks and resumes automatically.

## Component ablation

`scripts/run_ablation.py` runs every combination of the three components from
the same code and prompt, with a fresh memory per run:

| Config           | Semantic Layer | Semantic RAG | ReasoningBank |
|------------------|:--:|:--:|:--:|
| `template_only`  |    |    |    |
| `semantic_layer` | ✓  |    |    |
| `semantic_rag`   |    | ✓  |    |
| `reasoning_bank` |    |    | ✓  |
| `layer_rag`      | ✓  | ✓  |    |
| `rag_rb`         |    | ✓  | ✓  |
| `full`           | ✓  | ✓  | ✓  |

Configs with ReasoningBank run once per `--seeds` entry (`none` keeps the
original order; an integer shuffles it), because memory depends on order.

Spider, online protocol (memory starts empty and learns on the dev set). This
is how `results/ablation/spider/online` was produced:

```bash
python scripts/run_ablation.py --dataset spider \
    --questions data/raw/spider/dev.json \
    --db data/raw/spider/database \
    --tables data/raw/spider/tables.json \
    --official_dir third_party/test-suite-sql-eval \
    --out_dir results/ablation --seeds none 1
```

Static protocol (memory is built on `--warmup_n` training questions, then
frozen): add `--protocol static --warmup_questions data/raw/spider/train_spider.json`.

WikiSQL:

```bash
python scripts/run_ablation.py --dataset wikisql \
    --questions data/raw/wikisql/dev_wiki_format.json \
    --db data/raw/wikisql/database \
    --wikisql_gold data/raw/wikisql/dev.json \
    --tables data/raw/wikisql/tables.json \
    --reasoning_config configs/reasoning_config_wikisql.yaml \
    --out_dir results/ablation --seeds none 1
```

Re-running the same command resumes: finished runs are skipped and partial
runs continue. Use `--configs` to run a subset and `--limit` for a smoke test.

Then build the tables (main results, McNemar significance, per-hardness,
learning curves, memory evolution, cost) with no LLM calls:

```bash
python scripts/analyze_ablation.py --ablation_dir results/ablation/spider/online
```

Output goes to `<ablation_dir>/analysis/`.

## Robustness evaluation

`scripts/run_robustness_eval.py` runs three resumable phases: evolutionary
search for the worst noise profile, building a fixed `noisy_dev.json`, and a
four-way comparison (baseline, +Semantic RAG, +ReasoningBank, both).

```bash
python scripts/run_robustness_eval.py \
    --questions data/raw/spider/dev.json \
    --db data/raw/spider/database \
    --output_dir output/robustness
```

For WikiSQL add `--reasoning_config configs/reasoning_config_wikisql.yaml`
and point `--questions`/`--db` at the WikiSQL files. Re-run the same command
to resume; `--force_ea` and `--force_dataset_build` redo those phases.

## Evaluating predictions on their own

```bash
# Spider, official test-suite evaluator
python scripts/official_spider_eval.py \
    --official_dir third_party/test-suite-sql-eval \
    --gold data/raw/spider/dev.json --tables data/raw/spider/tables.json \
    --db data/raw/spider/database --pred results/predictions_full.tsv

# WikiSQL
python scripts/evaluate_wikisql.py \
    --gold data/raw/wikisql/dev_wiki_format.json \
    --table data/raw/wikisql/tables.json \
    --predict results/predictions_wikisql.tsv --etype all
```

## Demo

```bash
pip install "streamlit>=1.36,<1.50" pandas
streamlit run demo/app.py
```

## Thesis numbers

`scripts/fill_final_numbers.py` prints the figures still marked `\tbd` in the
thesis chapters, without calling the LLM. It reads
`results/ablation_v2c/` and `results/eval_exemplar/`, which are not in this
repository yet, so it only works on a machine that has those runs.

## License

See [LICENSE](LICENSE).
