"""
ReasoningBank Pipeline: Complete integration for self-evolving memory system

This module provides the main pipeline that connects all ReasoningBank components
to the evaluation system, enabling continuous learning from experiences.
"""

import time
from datetime import datetime
import uuid
from typing import Dict, List, Optional
from pathlib import Path
import json
import requests
from src.reasoning import (
    ExperienceCollector,
    Trajectory,
    SelfJudgment,
    JudgmentResult,
    StrategyDistillation,
    ReasoningStrategy,
    ReasoningMemoryStore,
    MemoryRetrieval,
    MemoryConsolidation,
    ParallelScaling,
    SequentialScaling
)
from src.reasoning.memory_retrieval import RetrievalContext
from utils.logging_utils import get_logger
from src.reasoning.self_consistency import ExecutionSelfConsistency
from src.reasoning.llm_memory import (
    LLMMemoryDistiller, is_llm_memory, format_memory_items,
)

logger = get_logger(__name__)


def _is_server_error(exc: Exception) -> bool:
    """
    Return True if exc (or any chained cause) is an HTTP 5xx server error.
    Also catches requests.HTTPError directly by status code.
    """

    _5xx_strings = ("500", "502", "503", "504",
                    "Internal Server Error", "Bad Gateway",
                    "Service Unavailable", "Gateway Timeout")

    seen = set()
    node = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        # Direct HTTPError: check status code attribute
        if isinstance(node, requests.exceptions.HTTPError):
            try:
                if node.response is not None and node.response.status_code >= 500:
                    return True
            except Exception:
                pass
        if any(code in str(node) for code in _5xx_strings):
            return True
        if any(code in repr(node) for code in _5xx_strings):
            return True
        node = node.__cause__ or node.__context__

    return False

def is_likely_hard(question: str) -> bool:
        """Heuristic to detect hard queries needing more refinement."""
        hard_keywords = [
            'except', 'intersect', 'not in', 'not exists',
            'having', 'nested', 'subquery', 'more than',
            'at least', 'maximum', 'minimum among', 'rank'
        ]
        return any(kw in question.lower() for kw in hard_keywords)



class ReasoningBankPipeline:
    """
    Complete ReasoningBank pipeline for self-evolving memory system

    Features:
    - Automatic trajectory collection during SQL generation
    - Self-judgment of success/failure
    - Strategy distillation from experiences
    - Memory consolidation and evolution
    - Test-time scaling for difficult queries
    """

    def __init__(
        self,
        db_path: str = "./memory/reasoning_bank.db",
        chromadb_path: str = "./memory/chromadb",
        config: Optional[Dict] = None
    ):
        self.config = self._default_config()
        if config:
            self.config.update(config)
            # The YAML keeps pipeline switches under `pipeline:`; before this
            # they were never read (defaults in _default_config were used).
            # Values in the shipped configs equal the defaults, so this is
            # behaviour-neutral for existing runs but makes the YAML (and the
            # run manifest) authoritative.
            pipeline_section = config.get('pipeline', {}) or {}
            self.config.update({
                k: v for k, v in pipeline_section.items()
                if k not in ('db_path', 'chromadb_path', 'enabled')
            })
            experimental = config.get('experimental', {}) or {}
            self.config.update({
                k: v for k, v in experimental.items()
                if k in (
                    'enable_self_consistency_judging',
                    'self_consistency_n_candidates',
                    'self_consistency_agreement_threshold',
                    'self_consistency_max_confidence',
                    'self_consistency_empty_consensus',
                    'self_consistency_prompt',
                )
            })

        logger.info("Initializing ReasoningBank Pipeline...")

        self.memory_store = ReasoningMemoryStore(
            db_path=db_path,
            chromadb_path=chromadb_path
        )
        self.memory_retrieval = MemoryRetrieval(
            memory_store=self.memory_store,
            config=(config or {}).get('memory_retrieval', {})
        )
        self.experience_collector = ExperienceCollector()
        self.self_judgment = SelfJudgment()
        self.strategy_distillation = StrategyDistillation()
        self.memory_consolidation = MemoryConsolidation(
            memory_store=self.memory_store,
            distillation=self.strategy_distillation,
            config=(config or {}).get('memory_consolidation', {})
        )
        self.parallel_scaling = None
        self.sequential_scaling = None
        self.self_consistency = ExecutionSelfConsistency(
            agreement_threshold=self.config.get('self_consistency_agreement_threshold', 0.6),
            max_confidence=self.config.get('self_consistency_max_confidence', 0.85),
            empty_consensus=self.config.get('self_consistency_empty_consensus', 'allow'),
        )

        # ── ReasoningBank v2: LLM-distilled memory items (see llm_memory.py) ──
        # `llm_memory:` section of the YAML. Disabled by default so v1 runs are
        # reproduced unchanged.
        self.llm_memory_cfg = {
            'enabled': False,
            'max_items': 2,              # items distilled per question
            'caution_items': True,       # also learn from disagreeing candidates
            'skip_empty_consensus': True,
            'show_source': 'same_db',    # same_db | always | never
            'max_schema_chars': 3000,
        }
        self.llm_memory_cfg.update((config or {}).get('llm_memory', {}) or {})
        self.llm_distiller: Optional[LLMMemoryDistiller] = None

        # One entry per consolidate_memory() call: when it ran, how many
        # strategies were distilled, and the lifecycle decisions taken
        # (kept / refined / split / deprecated / deleted / merged). Used to
        # report how the memory evolves over the run.
        self.consolidation_log: List[Dict] = []
        self._gold_warning_shown = False

        self.stats = {
            'trajectories_collected': 0,
            'strategies_distilled': 0,
            'strategies_used': 0,
            'memory_consolidations': 0,
            'test_time_scaling_used': 0
        }

        logger.info("✓ ReasoningBank Pipeline initialized")

    def _default_config(self) -> Dict:
        return {
            'enable_retrieval': True,
            'enable_distillation': True,
            'enable_consolidation': True,
            'enable_test_time_scaling': False,
            'consolidation_frequency': 50,
            'min_trajectories_for_distillation': 10,
            'use_parallel_scaling_for_hard_queries': True,
            'parallel_scaling_candidates': 5
        }
    
    # ── Public entry point called by generate_predictions.py ─────────────────
    def generate_with_reasoning(
        self,
        question: str,
        db_id: str,
        schema: Dict,
        gold_sql: Optional[str] = None,
        db_path: Optional[str] = None,         
        semantic_analysis: Optional[Dict] = None,
        sql_generator: Optional[callable] = None,
        llm_text_fn: Optional[callable] = None,
        schema_text_fn: Optional[callable] = None,
    ) -> Dict:
        """
        Primary entry point: generate SQL with ReasoningBank enhancement.

        llm_text_fn(prompt, system) -> str and schema_text_fn() -> str are only
        needed when `llm_memory.enabled` is true (v2 memory distillation).

        5xx HTTP errors from the LLM are re-raised immediately so that
        generate_predictions.py can checkpoint and exit cleanly.

        Args:
            question: Natural language query
            db_id: Database identifier
            schema: Database schema
            gold_sql: Gold standard SQL (for learning)
            semantic_analysis: Semantic layer output
            sql_generator: Callable(question) -> sql string

        Returns:
            Dict with keys: sql, trajectory_id, strategies_used,
                            generation_time, metadata
        """
        return self.enhance_sql_generation(
            question=question,
            db_id=db_id,
            schema=schema,
            gold_sql=gold_sql,
            db_path=db_path,
            semantic_analysis=semantic_analysis,
            sql_generator=sql_generator,
            llm_text_fn=llm_text_fn,
            schema_text_fn=schema_text_fn,
        )

    def enhance_sql_generation(
        self,
        question: str,
        db_id: str,
        schema: Dict,
        gold_sql: Optional[str] = None,
        db_path: Optional[str] = None,
        semantic_analysis: Optional[Dict] = None,
        sql_generator: Optional[callable] = None,
        llm_text_fn: Optional[callable] = None,
        schema_text_fn: Optional[callable] = None,
    ) -> Dict:
        """
        Enhance SQL generation with ReasoningBank.

        5xx HTTP errors propagate up unconditionally.

        Gold SQL is DROPPED here unless config['allow_gold_sql'] is True, so
        the memory can never see gold during inference (the paper's protocol:
        gold is used only for final evaluation). Labels come exclusively from
        execution-based self-consistency.
        """
        if gold_sql is not None and not self.config.get('allow_gold_sql', False):
            if not self._gold_warning_shown:
                logger.warning("gold_sql was passed to ReasoningBank and has been dropped "
                               "(set allow_gold_sql: true only for oracle experiments).")
                self._gold_warning_shown = True
            gold_sql = None
        trajectory_id = str(uuid.uuid4())
        start_time = time.time()

        # Step 1: Retrieve relevant strategies
        strategies_used = []
        if self.config['enable_retrieval']:
            try:
                strategies_used = self._retrieve_strategies(
                    question=question,
                    db_id=db_id,
                    schema=schema,
                    semantic_analysis=semantic_analysis
                )
            except Exception as e:
                if _is_server_error(e):
                    raise  # propagate 5xx immediately
                logger.debug(f"Strategy retrieval failed (non-critical): {e}")

        # Step 2: Decide scaling
        use_scaling = self.config.get('enable_test_time_scaling', False) and (
            self._should_use_test_time_scaling(
                semantic_analysis=semantic_analysis,
                strategies_used=strategies_used
            )
            or is_likely_hard(question)
        )

        # Step 3: Generate SQL
        if use_scaling and sql_generator:
            # _generate_with_scaling already lets 5xx propagate
            result = self._generate_with_scaling(
                question=question,
                db_id=db_id,
                schema=schema,
                strategies_used=strategies_used,
                sql_generator=sql_generator
            )
            predicted_sql = result['sql']
            generation_metadata = result['metadata']
        else:
            strategy_hints_text = self._format_strategies_as_hints(strategies_used, db_id) if strategies_used else None
            try:
                predicted_sql = sql_generator(question, strategy_hints=strategy_hints_text) if sql_generator else None
            except TypeError:
                prompt_to_use = (
                    self._apply_strategies_to_prompt(question, strategies_used)
                    if strategies_used else question
                )
                predicted_sql = sql_generator(prompt_to_use) if sql_generator else None
            generation_metadata = {
                'method': 'standard',
                'strategies_applied': len(strategies_used)
            }
            # ── v2c: memory arbitration ─────────────────────────────────────
            # The pilot showed memory both fixing hard questions (missing join
            # paths) and breaking easy ones (wrong column / extra join copied
            # from a similar-but-different past question). Generate the SAME
            # question once more WITHOUT memory; if the two SQLs return the
            # same rows nothing changes, otherwise an LLM judge that sees the
            # question, schema and both results picks one (default: no-memory).
            if (strategies_used and sql_generator and db_path and llm_text_fn
                    and self.llm_memory_cfg.get('arbitrate')):
                predicted_sql, arb = self._arbitrate_memory(
                    question, db_path, predicted_sql, sql_generator,
                    llm_text_fn, schema_text_fn)
                generation_metadata['memory_arbitration'] = arb

        generation_time = time.time() - start_time

        # Step 4 & 5: Trajectory collection (non-critical — never crash on this)
        try:
            trajectory = self._create_trajectory(
                trajectory_id=trajectory_id,
                question=question,
                db_id=db_id,
                schema=schema,
                predicted_sql=predicted_sql,
                gold_sql=gold_sql,
                strategies_used=strategies_used,
                semantic_analysis=semantic_analysis,
                generation_time=generation_time,
                generation_metadata=generation_metadata
            )
            self.experience_collector.add_trajectory(trajectory)
            self.stats['trajectories_collected'] += 1

            if (
                db_path
                and self.config.get('enable_self_consistency_judging', True)
                and sql_generator is not None
            ):
                try:
                    # Candidates must be resampled from the SAME prompt as the
                    # primary SQL (question + strategy_hints), only the
                    # temperature differs. The submitted-paper runs appended
                    # the strategies to the question text instead; set
                    # self_consistency_prompt: legacy to reproduce them.
                    sc_prompt_mode = self.config.get('self_consistency_prompt', 'same_as_primary')
                    sc_hints = (self._format_strategies_as_hints(strategies_used, db_id)
                                if strategies_used else None)
                    prompt_for_candidates = (
                        self._apply_strategies_to_prompt(question, strategies_used)
                        if strategies_used else question
                    )

                    def _candidate_gen(temperature: float) -> str:
                        if sc_prompt_mode == 'same_as_primary':
                            try:
                                return sql_generator(question, strategy_hints=sc_hints,
                                                     temperature=temperature)
                            except TypeError:
                                pass
                        try:
                            return sql_generator(prompt_for_candidates, temperature=temperature)
                        except TypeError:
                            # sql_generator doesn't accept temperature kwarg
                            return sql_generator(prompt_for_candidates)

                    sc_result = self.self_consistency.generate_pseudo_labels(
                        primary_sql=predicted_sql,
                        db_path=db_path,
                        candidate_generator_fn=_candidate_gen,
                        n_additional_candidates=self.config.get('self_consistency_n_candidates', 4),
                    )

                    trajectory.metadata = trajectory.metadata or {}
                    trajectory.metadata['label_source'] = 'self_consistency'
                    trajectory.metadata['agreement_ratio'] = sc_result.agreement_ratio
                    trajectory.metadata['max_confidence'] = self.self_consistency.max_confidence

                    self.process_evaluation_result(
                        trajectory_id=trajectory_id,
                        exact_match=sc_result.pseudo_exact_match,
                        execution_match=sc_result.pseudo_execution_match,
                    )
                    # Full, JSON-safe record (outcome category, cluster sizes,
                    # majority-vote SQL, candidates) for post-hoc analysis of
                    # pseudo-label reliability and the majority-vote baseline.
                    generation_metadata['self_consistency'] = sc_result.to_log_dict(
                        include_candidates=True)
                except Exception as e:
                    sc_result = None
                    logger.debug(f"Self-consistency judging failed (non-critical): {e}")

                # ── v2: distill LLM memory items from this experience ────────
                if self.llm_memory_cfg.get('enabled') and llm_text_fn is not None:
                    generation_metadata['llm_memory'] = self._distill_llm_memory(
                        question=question, db_id=db_id, sc_result=sc_result, db_path=db_path,
                        llm_text_fn=llm_text_fn, schema_text_fn=schema_text_fn)

        except Exception as e:
            logger.debug(f"Trajectory collection failed (non-critical): {e}")

        return {
            'sql': predicted_sql,
            'trajectory_id': trajectory_id,
            'strategies_used': [s.name for s in strategies_used],
            'strategies_meta': [
                {'id': s.strategy_id,
                 'db': ((s.applicability or {}).get('databases') or [None])[0],
                 'type': ((s.applicability or {}).get('memory_type') or ['pattern'])[0]}
                for s in strategies_used],
            'generation_time': generation_time,
            'metadata': generation_metadata
        }

    def _format_strategies_as_hints(self, strategies: List[ReasoningStrategy],
                                    db_id: Optional[str] = None) -> str:
        """Format strategies as a standalone hints string (NOT appended to question).

        v2 memory items are rendered with their content (and, for items from the
        same database, the source question + SQL); v1 pattern strategies keep
        the old one-line form so v1 runs are reproduced exactly.
        """
        mem = [s for s in strategies if is_llm_memory(s)]
        legacy = [s for s in strategies if not is_llm_memory(s)]
        parts = []
        if mem:
            parts.append(format_memory_items(
                mem, db_id, show_source=self.llm_memory_cfg.get('show_source', 'same_db')))
        for s in legacy:
            parts.append(f"- {s.name}: {s.description}")
        return "\n".join(parts)

    @staticmethod
    def _exec_preview(db_path: str, sql: str, max_rows: int = 200):
        """(ok, rows) — rows capped; never raises."""
        import sqlite3
        if not sql:
            return False, None
        try:
            con = sqlite3.connect(db_path)
            con.execute("PRAGMA query_only = 1")
            rows = con.execute(sql).fetchmany(max_rows)
            con.close()
            return True, rows
        except Exception:
            return False, None

    @staticmethod
    def _same_result(a, b, ordered: bool) -> bool:
        from collections import Counter
        if a is None or b is None:
            return False
        ta = [tuple(map(str, r)) for r in a]
        tb = [tuple(map(str, r)) for r in b]
        return ta == tb if ordered else Counter(ta) == Counter(tb)

    def _arbitrate_memory(self, question, db_path, sql_mem, sql_generator,
                          llm_text_fn, schema_text_fn):
        """Return (final_sql, info). Never raises except for 5xx/401/429,
        which must reach generate_predictions' checkpoint logic."""
        info = {'differ': False, 'choice': 'memory', 'reason': 'same_result'}
        sql_base = sql_generator(question, strategy_hints=None)
        ok_m, res_m = self._exec_preview(db_path, sql_mem)
        ok_b, res_b = self._exec_preview(db_path, sql_base)
        ordered = 'order by' in (sql_mem or '').lower() or 'order by' in (sql_base or '').lower()
        if ok_m and ok_b and self._same_result(res_m, res_b, ordered):
            return sql_mem, info
        info['differ'] = True
        if ok_b and not ok_m:
            info.update(choice='base', reason='memory_sql_failed')
            return sql_base, info
        if ok_m and not ok_b:
            info.update(choice='memory', reason='base_sql_failed')
            return sql_mem, info
        if not ok_m and not ok_b:
            info.update(choice='base', reason='both_failed')
            return sql_base, info

        def prev(rows):
            if not rows:
                return "(empty result)"
            head = ", ".join(str(tuple(r)) for r in rows[:5])
            return f"{head}{' ...' if len(rows) > 5 else ''} ({len(rows)}{'+' if len(rows) >= 200 else ''} rows)"

        schema = (schema_text_fn() if schema_text_fn else '')[:3000]
        prompt = (
            "Two SQL queries were written for the same question. Decide which one answers the "
            "question EXACTLY as asked: the right columns (only those asked for, e.g. song name vs "
            "singer name), the right rows (no rows lost by unnecessary joins, none missing or extra), "
            "and the right aggregation.\n\n"
            f"Database schema:\n{schema}\n\nQuestion: {question}\n\n"
            f"Query A:\n{sql_base}\nResult A: {prev(res_b)}\n\n"
            f"Query B:\n{sql_mem}\nResult B: {prev(res_m)}\n\n"
            "Answer with exactly one letter: A or B."
        )
        try:
            ans = (llm_text_fn(prompt, "You are a careful SQL reviewer. Answer with one letter.") or "").strip().upper()
        except Exception as e:
            if _is_server_error(e) or any(c in str(e) for c in ("401", "429", "Unauthorized", "Too Many")):
                raise
            ans = ""
        choice = 'memory' if ans[:1] == 'B' else 'base'
        info.update(choice=choice, reason='judge' if ans[:1] in ('A', 'B') else 'judge_unparsed',
                    judge=ans[:10])
        return (sql_mem if choice == 'memory' else sql_base), info

    def _schema_identifiers(self, db_path: str) -> set:
        """Lower-case table and column names of a SQLite DB (cached)."""
        cache = self.__dict__.setdefault('_ident_cache', {})
        if db_path in cache:
            return cache[db_path]
        idents = set()
        try:
            import sqlite3
            con = sqlite3.connect(db_path)
            tables = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            for t in tables:
                idents.add(t.lower())
                for row in con.execute(f'PRAGMA table_info("{t}")'):
                    idents.add(str(row[1]).lower())
            con.close()
        except Exception as e:
            logger.debug(f"schema identifiers failed for {db_path}: {e}")
        cache[db_path] = idents
        return idents

    def _filter_memory_items(self, items, known_items, db_path: Optional[str]):
        """Drop (a) generic items that name no table/column of this database —
        the LLM keeps writing 'use ORDER BY ... LIMIT 1' despite the prompt —
        and (b) near-duplicates of items already stored for this database
        (cosine of content embeddings >= llm_memory.near_duplicate_cosine)."""
        import re as _re
        import numpy as _np
        c = self.llm_memory_cfg
        kept, dropped = [], {'generic': 0, 'near_duplicate': 0}
        idents = self._schema_identifiers(db_path) if db_path else set()
        thr = float(c.get('near_duplicate_cosine', 0.9))

        def _vec(text):
            v = self.memory_retrieval._embed(text)
            if v is None:
                return None
            v = _np.asarray(v, dtype=float)
            n = _np.linalg.norm(v)
            return v / n if n else None

        ref = [v for v in (_vec((s.reasoning_steps or [s.description])[0]) for s in known_items)
               if v is not None]
        for it in items:
            content = (it.reasoning_steps or [it.description])[0]
            words = set(_re.findall(r"[a-z0-9_]+", f"{it.name} {content}".lower()))
            if c.get('require_schema_reference', True) and idents and not (words & idents):
                dropped['generic'] += 1
                continue
            v = _vec(content)
            if v is not None and any(float(v @ r) >= thr for r in ref):
                dropped['near_duplicate'] += 1
                continue
            if v is not None:
                ref.append(v)
            kept.append(it)
        for k, n in dropped.items():
            key = f'llm_memory_dropped_{k}'
            self.stats[key] = self.stats.get(key, 0) + n
        return kept, dropped

    def _distill_llm_memory(self, question: str, db_id: str, sc_result,
                            llm_text_fn: callable,
                            schema_text_fn: Optional[callable],
                            db_path: Optional[str] = None) -> Dict:
        """One LLM call -> 0..max_items memory items, stored immediately so the
        next question can already retrieve them (as in ReasoningBank).
        Never raises: a failed distillation only costs one memory item."""
        if self.llm_distiller is None:
            c = self.llm_memory_cfg
            self.llm_distiller = LLMMemoryDistiller(
                llm_fn=llm_text_fn,
                max_items=int(c.get('max_items', 2)),
                caution_items=bool(c.get('caution_items', True)),
                skip_empty_consensus=bool(c.get('skip_empty_consensus', True)),
                max_schema_chars=int(c.get('max_schema_chars', 3000)),
            )
        info = {'kind': self.llm_distiller.decide_kind(sc_result), 'stored': []}
        if info['kind'] is None:
            return info
        try:
            schema_text = schema_text_fn() if schema_text_fn else ''
            known_items = [
                s for s in self.memory_store.get_all_strategies(active_only=True)
                if is_llm_memory(s) and db_id in ((s.applicability or {}).get('databases') or [])
            ]
            known = [f"{s.name}: {(s.reasoning_steps or [s.description])[0]}" for s in known_items]
            items = self.llm_distiller.distill(question, db_id, schema_text, sc_result,
                                               known=known)
            items, dropped = self._filter_memory_items(items, known_items, db_path)
            info['dropped'] = dropped
            for it in items:
                if self.memory_store.store_strategy(it):
                    info['stored'].append(it.name)
                    self.stats['strategies_distilled'] += 1
        except Exception as e:
            self.stats['llm_memory_errors'] = self.stats.get('llm_memory_errors', 0) + 1
            info['error'] = str(e)[:200]
            level = logger.warning if _is_server_error(e) else logger.debug
            level(f"LLM memory distillation failed (item skipped): {e}")
        return info
    
    def _apply_strategies_to_prompt(
        self,
        base_prompt: str,
        strategies: List[ReasoningStrategy]
    ) -> str:
        enhanced_prompt = base_prompt
        for strategy in strategies:
            enhanced_prompt += f"\n\nStrategy: {strategy.name}\n{strategy.description}"
        return enhanced_prompt

    def process_evaluation_result(
        self,
        trajectory_id: str,
        exact_match: float,
        execution_match: bool,
        component_scores: Optional[Dict] = None
    ):
        try:
            trajectory = self.experience_collector.get_trajectory(trajectory_id)
            if not trajectory:
                logger.warning(f"Trajectory not found: {trajectory_id}")
                return

            trajectory.exact_match = exact_match
            trajectory.execution_match = execution_match
            trajectory.component_scores = component_scores

            judgment = self.self_judgment.judge_trajectory(trajectory)
            self.experience_collector.add_judgment(trajectory_id, judgment)

            for strategy_id in trajectory.strategies_used:
                try:
                    difficulty = 'unknown'
                    if hasattr(trajectory, 'metadata') and trajectory.metadata:
                        difficulty = trajectory.metadata.get('difficulty', 'unknown')
                    elif hasattr(trajectory, 'difficulty'):
                        difficulty = trajectory.difficulty or 'unknown'

                    self.memory_store.record_application(
                        strategy_id=strategy_id,
                        trajectory_id=trajectory_id,
                        query=trajectory.question,
                        database=trajectory.database,
                        difficulty=difficulty,
                        success=judgment.is_success(),
                        exact_match=exact_match,
                        execution_match=execution_match,
                        generation_time=trajectory.generation_time
                    )
                except Exception as e:
                    logger.debug(f"Failed to record application for {strategy_id}: {e}")

            if self._should_consolidate():
                try:
                    self.consolidate_memory()
                except Exception as e:
                    logger.warning(f"Consolidation failed (non-critical): {e}")

        except Exception as e:
            logger.error(f"Failed to process evaluation result for {trajectory_id}: {e}")

    def consolidate_memory(self):
        """Consolidate memory: distill new strategies and refine existing ones."""
        logger.info("🧠 Consolidating memory...")

        result = {
            'new_strategies': 0,
            'updated_strategies': 0,
            'patterns_identified': 0,
            'total_trajectories': 0,
            'errors': []
        }

        try:
            trajectories = self.experience_collector.get_all_trajectories()
            result['total_trajectories'] = len(trajectories)

            if len(trajectories) < self.config.get('min_trajectories_for_distillation', 10):
                logger.info(f"Not enough trajectories for distillation: {len(trajectories)}")
                return result

            if self.config.get('enable_distillation', True):
                logger.info("  Distilling strategies...")
                try:
                    judgments = []
                    successful_trajectories = []

                    for t in trajectories:
                        judgment = self.experience_collector.get_judgment(t.trajectory_id)
                        if judgment and judgment.is_success():
                            successful_trajectories.append(t)
                            judgments.append(judgment)

                    logger.info(f"  Found {len(successful_trajectories)} successful trajectories")

                    if successful_trajectories and len(successful_trajectories) >= 3:
                        new_strategies = self.strategy_distillation.distill_strategies(
                            trajectories=successful_trajectories,
                            judgments=judgments
                        )
                        for strategy in new_strategies:
                            outcome = self._store_or_update_by_pattern(strategy)
                            if outcome == 'new':
                                self.stats['strategies_distilled'] += 1
                                result['new_strategies'] += 1
                            elif outcome == 'updated':
                                result['updated_strategies'] += 1

                        logger.info(f"✓ Distilled {len(new_strategies)} new strategies")

                except Exception as e:
                    logger.error(f"Strategy distillation failed: {e}")
                    result['errors'].append(f"Distillation: {str(e)}")

            if self.config.get('enable_consolidation', False):
                logger.info("  Consolidating existing strategies...")
                try:
                    all_judgments = []
                    all_trajectories = []

                    for t in trajectories:
                        judgment = self.experience_collector.get_judgment(t.trajectory_id)
                        if judgment is not None:
                            all_trajectories.append(t)
                            all_judgments.append(judgment)

                    if all_trajectories:
                        consolidation_result = self.memory_consolidation.consolidate_memory(
                            new_trajectories=all_trajectories,
                            new_judgments=all_judgments
                        )
                        self.stats['memory_consolidations'] += 1

                        if consolidation_result and isinstance(consolidation_result, dict):
                            result['lifecycle'] = {
                                k: consolidation_result.get(k, 0)
                                for k in ('kept', 'refined', 'split', 'deprecated',
                                          'deleted', 'merged', 'new_created')
                            }
                            result['updated_strategies'] = consolidation_result.get('refined', 0)
                            result['patterns_identified'] = consolidation_result.get(
                                'patterns_discovered', 0)
                            logger.info("✓ Memory consolidation complete")

                except Exception as e:
                    logger.warning(f"Memory consolidation failed: {e}")
                    result['errors'].append(f"Consolidation: {str(e)}")

        except Exception as e:
            logger.error(f"Critical error in consolidate_memory: {e}")
            result['errors'].append(f"Critical: {str(e)}")

        try:
            n_strategies = len(self.memory_store.get_all_strategies())
        except Exception:
            n_strategies = None
        self.consolidation_log.append({
            'trajectories_collected': self.stats['trajectories_collected'],
            'n_strategies_after': n_strategies,
            **{k: v for k, v in result.items() if k != 'errors'},
            'n_errors': len(result['errors']),
        })
        return result

    def _store_or_update_by_pattern(self, strategy: ReasoningStrategy) -> str:
        """Store a distilled strategy, de-duplicating by pattern.

        Distillation re-runs over ALL trajectories collected so far at every
        consolidation, and every distilled strategy got a fresh uuid. Since
        the strategy content (name/description/steps) is a template of its
        pattern, each cycle inserted an identical copy of every pattern seen
        so far: memory grew to 300-500 near-duplicates of a few dozen
        patterns, and the merge step never fired (its similarity ignores
        'question_keywords', capping same-pattern similarity at 0.7 < 0.9).

        Now: if an active strategy with the same pattern exists, refresh its
        statistics in place (counts are cumulative because distillation sees
        all trajectories) and keep its id, so recorded applications stay
        attached. Returns 'new', 'updated' or 'failed'.
        """
        try:
            existing = self.memory_store.get_strategies_by_pattern(strategy.pattern)
        except Exception:
            existing = []
        if not existing:
            return 'new' if self.memory_store.store_strategy(strategy) else 'failed'
        primary = existing[0]
        primary.sample_count = max(primary.sample_count, strategy.sample_count)
        primary.success_rate = strategy.success_rate
        known = {p.get('mistake') for p in primary.common_pitfalls}
        primary.common_pitfalls.extend(
            p for p in strategy.common_pitfalls if p.get('mistake') not in known)
        primary.applicability = dict(primary.applicability or {})
        primary.applicability['example_questions'] = StrategyDistillation.merge_example_questions(
            primary.applicability.get('example_questions', []),
            (strategy.applicability or {}).get('example_questions', []))
        primary.version += 1
        primary.last_updated = datetime.now().isoformat()
        return 'updated' if self.memory_store.store_strategy(primary) else 'failed'

    def _retrieve_strategies(
        self,
        question: str,
        db_id: str,
        schema: Dict,
        semantic_analysis: Optional[Dict]
    ) -> List[ReasoningStrategy]:
        retrieval_context = RetrievalContext(
            query=question,
            database=db_id,
            schema=schema,
            semantic_analysis=semantic_analysis
        )
        retrieval_results = self.memory_retrieval.retrieve_strategies(
            context=retrieval_context,
            top_k=self.config.get('strategy_retrieval_top_k', 3)
        )
        strategies = [r.strategy for r in retrieval_results]
        self.stats['strategies_used'] += len(strategies)
        self.stats['queries_with_strategies'] = (
            self.stats.get('queries_with_strategies', 0) + (1 if strategies else 0))
        self.stats['retrieval_calls'] = self.stats.get('retrieval_calls', 0) + 1
        return strategies

    def _should_use_test_time_scaling(
        self,
        semantic_analysis: Optional[Dict],
        strategies_used: List[ReasoningStrategy]
    ) -> bool:
        if not self.config['enable_test_time_scaling']:
            return False
        if semantic_analysis and semantic_analysis.get('complexity') == 'hard':
            return True
        if len(strategies_used) == 0:
            return True
        if strategies_used and all(s.success_rate < 0.6 for s in strategies_used):
            return True
        return False

    def _generate_with_scaling(
        self,
        question: str,
        db_id: str,
        schema: Dict,
        strategies_used: List[ReasoningStrategy],
        sql_generator: callable
    ) -> Dict:
        if not self.parallel_scaling:
            self.parallel_scaling = ParallelScaling(
                memory_store=self.memory_store,
                memory_retrieval=self.memory_retrieval,
                sql_generator=sql_generator
            )

        scaling_result = self.parallel_scaling.scale_generation(
            question=question,
            db_path=f"./data/database/{db_id}/{db_id}.sqlite",
            schema=schema,
            num_candidates=self.config['parallel_scaling_candidates'],
            strategies=strategies_used
        )
        self.stats['test_time_scaling_used'] += 1

        return {
            'sql': scaling_result.best_candidate.sql,
            'metadata': {
                'method': 'parallel_scaling',
                'num_candidates': len(scaling_result.all_candidates),
                'best_score': scaling_result.best_candidate.score,
                'total_time': scaling_result.total_time
            }
        }

    def _create_trajectory(
        self,
        trajectory_id: str,
        question: str,
        db_id: str,
        schema: Dict,
        predicted_sql: Optional[str],
        gold_sql: Optional[str],
        strategies_used: List[ReasoningStrategy],
        semantic_analysis: Optional[Dict],
        generation_time: float,
        generation_metadata: Dict
    ) -> Trajectory:
        return Trajectory(
            trajectory_id=trajectory_id,
            question=question,
            database=db_id,
            schema=schema,
            generated_sql=predicted_sql,
            gold_sql=gold_sql,
            strategies_used=[s.strategy_id for s in strategies_used],
            reasoning_steps=[s.reasoning_steps for s in strategies_used],
            generation_time=generation_time,
            timestamp=time.time(),
            metadata={
                'semantic_analysis': semantic_analysis,
                'generation_metadata': generation_metadata,
                'difficulty': semantic_analysis.get('complexity') if semantic_analysis else 'unknown'
            }
        )

    def _should_consolidate(self) -> bool:
        return (
            self.stats['trajectories_collected'] %
            self.config['consolidation_frequency'] == 0
        )

    def get_statistics(self) -> Dict:
        return {
            **self.stats,
            'llm_memory': (self.llm_distiller.stats if self.llm_distiller else None),
            'total_strategies_in_memory': len(self.memory_store.get_all_strategies()),
            'memory_store_stats': self.memory_store.get_statistics()
        }

    def save_statistics(self, output_path: str):
        stats = self.get_statistics()
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Statistics saved to: {output_path}")

    def _validate_evaluation_result(
        self,
        exact_match: float,
        execution_match: bool
    ) -> bool:
        if not (0.0 <= exact_match <= 1.0):
            logger.warning(f"Invalid exact_match: {exact_match}")
            return False
        return True

    def update_trajectory(
        self,
        trajectory_id: str,
        success: bool,
        execution_success: bool = None,
        metadata: Optional[Dict] = None
    ):
        try:
            exact_match = 1.0 if success else 0.0
            execution_match = execution_success if execution_success is not None else success
            component_scores = metadata.get('component_scores') if metadata else None

            return self.process_evaluation_result(
                trajectory_id=trajectory_id,
                exact_match=exact_match,
                execution_match=execution_match,
                component_scores=component_scores
            )
        except Exception as e:
            logger.error(f"Failed to update trajectory {trajectory_id}: {e}")
            return None

    def distill_strategies(self) -> Dict:
        logger.info("🧠 Distilling strategies from trajectories...")
        result = {'new_strategies': 0, 'trajectories_processed': 0}

        try:
            trajectories = self.experience_collector.get_all_trajectories()
            result['trajectories_processed'] = len(trajectories)

            if len(trajectories) < self.config.get('min_trajectories_for_distillation', 10):
                return result

            successful_trajectories = []
            judgments = []

            for t in trajectories:
                judgment = self.experience_collector.get_judgment(t.trajectory_id)
                if judgment and judgment.is_success():
                    successful_trajectories.append(t)
                    judgments.append(judgment)

            if len(successful_trajectories) >= 3:
                new_strategies = self.strategy_distillation.distill_strategies(
                    trajectories=successful_trajectories,
                    judgments=judgments
                )
                for strategy in new_strategies:
                    if self.memory_store.store_strategy(strategy):
                        result['new_strategies'] += 1
                        self.stats['strategies_distilled'] += 1

        except Exception as e:
            result['error'] = str(e)

        return result