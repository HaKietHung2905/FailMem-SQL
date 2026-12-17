"""
LLM memory distillation for ReasoningBank v2.

Why this module exists
----------------------
In v1, a "strategy" was a template keyed by the SQL pattern of the generated
query: its description was literally "Strategy for <pattern> queries" and the
prompt only received "- <name>: <description>". Even a perfectly retrieved
strategy therefore gave the LLM no information it did not already have, which
is why the ablation could not show any effect of the memory.

v2 follows the original ReasoningBank (Ouyang et al.): after every question an
LLM turns the experience into 1-2 short, reusable memory items
(title / description / content). Two kinds of items:

  success  from a CONSENSUS trajectory with a non-empty result. The LLM is
           asked for knowledge that the NEXT question on the same database
           can reuse: where a concept lives in the schema, the join path,
           how values are written, how a phrase maps to SQL.
  caution  from a trajectory where the 5 candidates DISAGREED (low agreement,
           minority) or agreed only on an empty result. The LLM sees the
           diverging SQL with their results and names the ambiguity / likely
           mistake, without being told which candidate is right.

No gold SQL is used anywhere: inputs are the question, the schema, the
candidates and their execution results.

Each item is stored as a ReasoningStrategy with pattern == LLM_MEMORY_PATTERN
so the existing store / retrieval code can be reused unchanged:
    name                         <- title
    description                  <- description
    reasoning_steps[0]           <- content
    applicability.example_questions = [source question]   (task-to-task retrieval)
    applicability.databases      = [db_id]
    applicability.memory_type    = 'success' | 'caution'
    sql_template_hints.source_sql = SQL the item was distilled from
"""

import json
import re
import uuid
from datetime import datetime
from typing import Callable, Dict, List, Optional

from .strategy_distillation import ReasoningStrategy
from utils.logging_utils import get_logger

logger = get_logger(__name__)

LLM_MEMORY_PATTERN = "LLM_MEMORY"

DISTILL_SYSTEM = (
    "You are an expert in Text-to-SQL. You extract short, reusable lessons from "
    "past attempts so that a SQL generator can answer FUTURE questions on the same "
    "database better. Answer with a JSON array only, no prose, no markdown."
)

_SUCCESS_PROMPT = """A SQL generator answered a question on the database "{db_id}". Several independent attempts agreed on the result below, so the SQL is probably correct (but not verified).

Database schema:
{schema}

Question: {question}
SQL: {sql}
Result preview: {preview}

{known}Write AT MOST {max_items} NEW memory item(s) that would help answer OTHER questions on this database. Only write knowledge that is NOT obvious from reading the schema, for example:
- which table/column holds a concept mentioned in natural language (e.g. "'French' singers -> singer.citizenship = 'France'")
- the join path between tables (e.g. "concert -> stadium via concert.stadium_id")
- how values are stored (case, units, text vs number, date format)
- how a phrase maps to an SQL construct on this schema (e.g. "'or after' -> >=")
Do NOT write:
- generic SQL rules (GROUP BY syntax, use aliases, COUNT(*) counts rows, ...)
- facts that are obvious from the schema (e.g. "singers are in the singer table")
- anything already in the known lessons above, even reworded
If there is nothing new and non-obvious, return [].

Return JSON: [{{"title": "...", "description": "one sentence", "content": "1-3 imperative sentences"}}]"""

_CAUTION_PROMPT = """A SQL generator produced several candidate queries for a question on the database "{db_id}", and the candidates {situation}. Nobody knows which one is correct.

Database schema:
{schema}

Question: {question}

Candidates (SQL -> result preview):
{candidates}

{known}Write AT MOST {max_items} NEW memory item(s) that warn a future SQL generator about the ambiguity or likely mistake behind this disagreement on this database: which interpretation choice the candidates differ on (column choice, join path, filter value, DISTINCT, aggregation, comparison operator, ...) and what to check in the schema/question to decide. Do not claim which candidate is correct unless the schema makes it certain. Do not repeat the known lessons above. If there is nothing new, return [].

Return JSON: [{{"title": "...", "description": "one sentence", "content": "1-3 imperative sentences"}}]"""


def _preview(denotation, max_rows: int = 3, max_chars: int = 200) -> str:
    if denotation is None:
        return "(not executed)"
    try:
        rows = list(denotation)
    except TypeError:
        return str(denotation)[:max_chars]
    if not rows:
        return "(empty result)"
    head = ", ".join(str(tuple(r)) for r in rows[:max_rows])
    more = f" ... ({len(rows)} rows)" if len(rows) > max_rows else f" ({len(rows)} rows)"
    return (head + more)[:max_chars]


def _known_block(known: List[str], max_known: int = 15) -> str:
    if not known:
        return ""
    lines = "\n".join(f"- {k}" for k in known[-max_known:])
    return f"Lessons ALREADY KNOWN for this database (do not repeat them):\n{lines}\n\n"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _parse_items(text: str) -> List[Dict[str, str]]:
    """Parse a JSON array of {title, description, content}; tolerant to fences/prose."""
    if not text:
        return []
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    items = []
    for d in data if isinstance(data, list) else []:
        if not isinstance(d, dict):
            continue
        title = str(d.get("title", "")).strip()
        content = str(d.get("content", "")).strip()
        if not title or not content:
            continue
        items.append({"title": title[:120],
                      "description": str(d.get("description", "")).strip()[:300],
                      "content": content[:600]})
    return items


class LLMMemoryDistiller:
    """Turns one judged trajectory into 0-2 memory items with one LLM call."""

    def __init__(
        self,
        llm_fn: Callable[[str, str], str],
        max_items: int = 2,
        caution_items: bool = True,
        skip_empty_consensus: bool = True,
        max_schema_chars: int = 3000,
    ):
        """
        Args:
            llm_fn: callable(prompt, system) -> raw text (NOT the SQL generator:
                    the SQL wrapper forces 'SELECT' output).
            max_items: items requested per trajectory.
            caution_items: also distill items from disagreeing candidates.
            skip_empty_consensus: consensus on an empty result is weak evidence
                    (precision 66-70% in v1); treat it as a caution case instead.
        """
        self.llm_fn = llm_fn
        self.max_items = max_items
        self.caution_items = caution_items
        self.skip_empty_consensus = skip_empty_consensus
        self.max_schema_chars = max_schema_chars
        self.stats = {"calls": 0, "items": 0, "parse_failures": 0, "skipped": 0,
                      "nothing_new": 0, "duplicates_dropped": 0,
                      "success_items": 0, "caution_items": 0}

    # ------------------------------------------------------------------ #
    def decide_kind(self, sc_result) -> Optional[str]:
        """'success' | 'caution' | None (nothing worth distilling)."""
        if sc_result is None:
            return None
        outcome = getattr(sc_result, "outcome", None)
        if outcome == "consensus":
            if getattr(sc_result, "majority_is_empty", False) and self.skip_empty_consensus:
                return "caution" if self.caution_items else None
            return "success"
        if outcome in ("low_agreement", "minority") and self.caution_items:
            return "caution"
        return None  # no_exec: nothing reliable to learn from

    def distill(
        self,
        question: str,
        db_id: str,
        schema_text: str,
        sc_result,
        known: Optional[List[str]] = None,
    ) -> List[ReasoningStrategy]:
        """known: 'title: content' of items already stored for this database;
        shown to the LLM so it writes only new lessons, and used for an exact
        (normalised) duplicate filter."""
        known = known or []
        kind = self.decide_kind(sc_result)
        if kind is None:
            self.stats["skipped"] += 1
            return []

        schema = (schema_text or "")[: self.max_schema_chars]
        cands = [c for c in sc_result.candidates if c.executed_ok and c.sql]
        if kind == "success":
            primary = sc_result.candidates[0]
            prompt = _SUCCESS_PROMPT.format(
                db_id=db_id, schema=schema, question=question, sql=primary.sql,
                preview=_preview(primary.denotation), max_items=self.max_items,
                known=_known_block(known))
            source_sql = primary.sql
        else:
            # one representative SQL per result cluster, largest cluster first
            by_cluster: Dict[int, object] = {}
            for c in cands:
                by_cluster.setdefault(c.cluster_id, c)
            reps = sorted(by_cluster.values(),
                          key=lambda c: -sum(1 for x in cands if x.cluster_id == c.cluster_id))
            if len(reps) < 2 and not getattr(sc_result, "majority_is_empty", False):
                self.stats["skipped"] += 1
                return []
            situation = ("all returned an empty result" if len(reps) < 2
                         else f"returned {len(reps)} different results")
            lines = [f"{i + 1}. {c.sql}  ->  {_preview(c.denotation)}" for i, c in enumerate(reps[:4])]
            prompt = _CAUTION_PROMPT.format(
                db_id=db_id, schema=schema, question=question, situation=situation,
                candidates="\n".join(lines), max_items=self.max_items,
                known=_known_block(known))
            source_sql = sc_result.candidates[0].sql

        self.stats["calls"] += 1
        raw = self.llm_fn(prompt, DISTILL_SYSTEM)   # 5xx propagates to the caller
        items = _parse_items(raw)
        if not items:
            if re.search(r"\[\s*\]", raw or ""):
                self.stats["nothing_new"] += 1     # LLM said: nothing new to add
                return []
            self.stats["parse_failures"] += 1
            logger.debug(f"LLM memory: unparseable distillation output: {str(raw)[:200]!r}")
            return []

        out = []
        now = datetime.now().isoformat()
        seen = {_norm(k.split(":", 1)[-1]) for k in known}
        for it in items[: self.max_items]:
            key = _norm(it["content"])
            if key in seen:
                self.stats["duplicates_dropped"] += 1
                continue
            seen.add(key)
            out.append(ReasoningStrategy(
                strategy_id=f"mem_{kind}_{uuid.uuid4().hex[:10]}",
                name=it["title"],
                pattern=LLM_MEMORY_PATTERN,
                description=it["description"] or it["title"],
                applicability={
                    "patterns": [LLM_MEMORY_PATTERN],
                    "question_keywords": [],
                    "schema_requirements": [],
                    "example_questions": [question],
                    "databases": [db_id],
                    "memory_type": [kind],
                    "agreement_ratio": [round(float(sc_result.agreement_ratio), 3)],
                },
                reasoning_steps=[it["content"]],
                critical_rules=[],
                sql_template_hints={"source_sql": source_sql or ""},
                common_pitfalls=[],
                # Retrieval filters on success_rate; memory items are not scored
                # by application statistics, so they all start at 1.0.
                success_rate=1.0,
                sample_count=1,
                created_at=now,
                last_updated=now,
            ))
        self.stats["items"] += len(out)
        self.stats[f"{kind}_items"] += len(out)
        return out


def is_llm_memory(strategy: ReasoningStrategy) -> bool:
    return getattr(strategy, "pattern", None) == LLM_MEMORY_PATTERN


def format_memory_items(
    items: List[ReasoningStrategy],
    db_id: Optional[str],
    show_source: str = "same_db",
) -> str:
    """Render retrieved memory items for the prompt's strategy block.

    show_source: 'same_db' (default) shows the source question+SQL only when the
    item comes from the same database; 'always' / 'never' as named.
    """
    lines = [
        "(Lessons from EARLIER questions; their SQL was NOT verified and may be wrong. "
        "Use them for schema facts only — join paths, column meanings, value formats. "
        "Answer THIS question exactly as asked: select only the columns it asks for, "
        "do not add counts, columns or joins it does not need, and do not copy a past "
        "SQL unless the question asks for exactly the same thing.)"
    ]
    shown_sources = set()   # two items from the same question: show its SQL once
    for i, s in enumerate(items, 1):
        app = s.applicability or {}
        kind = (app.get("memory_type") or ["success"])[0]
        tag = "CAUTION" if kind == "caution" else "LESSON"
        content = (s.reasoning_steps or [s.description])[0]
        lines.append(f"[{tag} {i}] {s.name}: {content}")
        same_db = db_id is not None and db_id in (app.get("databases") or [])
        show = show_source == "always" or (show_source == "same_db" and same_db)
        if show and kind == "success":
            q = (app.get("example_questions") or [""])[0]
            sql = (s.sql_template_hints or {}).get("source_sql", "")
            if q and sql and q not in shown_sources:
                shown_sources.add(q)
                lines.append(f"    e.g. past question on this database (unverified): \"{q}\" -> {sql}")
    return "\n".join(lines)