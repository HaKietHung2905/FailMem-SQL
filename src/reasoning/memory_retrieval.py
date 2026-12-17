"""
Memory Retrieval: Advanced strategy retrieval with context awareness

This module provides sophisticated retrieval mechanisms for reasoning strategies,
including semantic search, intent matching, and context-aware ranking.

Based on ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import re
from collections import Counter

import numpy as np

from .memory_store import ReasoningMemoryStore
from .strategy_distillation_old import ReasoningStrategy
from utils.logging_utils import get_logger
from utils.embedding_utils import EmbeddingGenerator

logger = get_logger(__name__)


@dataclass
class RetrievalContext:
    """Context information for strategy retrieval"""
    query: str                          # Natural language query
    database: str                       # Database name
    schema: Dict                        # Database schema
    semantic_analysis: Optional[Dict] = None  # Semantic layer output
    difficulty: Optional[str] = None    # Query difficulty estimate
    previous_strategies: Optional[List[str]] = None  # Recently used strategies


@dataclass
class RetrievalResult:
    """Result of strategy retrieval with metadata"""
    strategy: ReasoningStrategy
    relevance_score: float              # Overall relevance score
    similarity_score: float             # Semantic similarity
    intent_match_score: float           # Intent matching score
    performance_score: float            # Historical performance score
    recency_score: float                # How recently used/updated
    confidence: float                   # Confidence in retrieval
    reasoning: str                      # Why this strategy was retrieved


class MemoryRetrieval:
    """
    Advanced memory retrieval system
    
    Features:
    - Multi-faceted relevance scoring
    - Intent-based filtering
    - Context-aware ranking
    - Performance-weighted retrieval
    - Diversity-aware selection
    """
    
    def __init__(
        self,
        memory_store: ReasoningMemoryStore,
        embedding_model: str = "all-MiniLM-L6-v2",
        config: Optional[Dict] = None
    ):
        """
        Initialize memory retrieval

        Args:
            memory_store: ReasoningMemoryStore instance
            embedding_model: Sentence transformer model name
            config: the `memory_retrieval:` section of reasoning_config.yaml
                    (weights / filters / diversity). Previously never passed,
                    so the YAML values were silently ignored.
        """
        self.memory_store = memory_store
        self.embedding_gen = EmbeddingGenerator(embedding_model)

        # Retrieval configuration
        self.config = {
            'similarity_weight': 0.35,
            'intent_weight': 0.25,
            'performance_weight': 0.25,
            'recency_weight': 0.15,
            'min_similarity': 0.3,
            'min_success_rate': 0.0,
            'diversity_threshold': 0.85,
            # Legacy gate: avg(similarity, intent, success_rate) x sample-count
            # penalty >= 0.5. Opt-in only; None = disabled (gate on similarity).
            # (The 0-4% strategy usage of the first ablation came mainly from
            # the broken pattern lookup + unread keyword fields, fixed below.)
            'min_confidence': None,
            # How question↔strategy similarity is measured:
            #   'examples' : max cosine between the new question and the
            #                questions that produced the strategy (task-to-task,
            #                as in ReasoningBank). Falls back to 'template' for
            #                strategies without stored example questions.
            #   'template' : cosine between the question and the strategy's
            #                template text (name/description/steps) — weak:
            #                median ~0.17 on Spider dev.
            'similarity_mode': 'examples',
            # How example similarities become a per-strategy score:
            #   'knn' : take the k most similar example questions across ALL
            #           strategies; a strategy's score = sum of its neighbours'
            #           similarities / k. Robust to the ~15% wrongly
            #           pseudo-labelled examples (one noisy near-duplicate can
            #           no longer win on its own).
            #   'max' : best single example per strategy.
            'example_aggregation': 'knn',
            'knn_k': 5,
            # Order of the gated candidates: 'similarity' or the legacy
            # weighted 'relevance' (similarity/intent/performance/recency).
            # performance and recency are ~constant for distilled strategies,
            # so 'relevance' mostly adds keyword-heuristic noise.
            'rank_by': 'similarity',
            # 'all'     : score every active strategy (memory holds one per
            #             pattern after de-duplication, so this is cheap)
            # 'pattern' : only keyword-predicted patterns + vector search
            'candidate_pool': 'all',
        }
        self._apply_yaml_config(config or {})

        # strategy_id -> (version, embedding) for template text, and
        # strategy_id -> (version, n_examples, normalised matrix) for examples.
        self._strategy_emb_cache: Dict[str, Tuple[int, List[float]]] = {}
        self._example_emb_cache: Dict[str, Tuple[int, int, np.ndarray]] = {}

        logger.info(f"MemoryRetrieval initialized (mode={self.config['similarity_mode']}, "
                    f"min_similarity={self.config['min_similarity']}, "
                    f"min_success_rate={self.config['min_success_rate']}, "
                    f"min_confidence={self.config['min_confidence']}, "
                    f"rank_by={self.config['rank_by']}, pool={self.config['candidate_pool']})")

    def _apply_yaml_config(self, cfg: Dict) -> None:
        weights = cfg.get('weights', {}) or {}
        for yaml_key, key in (('similarity', 'similarity_weight'),
                              ('intent_match', 'intent_weight'),
                              ('performance', 'performance_weight'),
                              ('recency', 'recency_weight')):
            if yaml_key in weights:
                self.config[key] = float(weights[yaml_key])
        filters = cfg.get('filters', {}) or {}
        for key in ('min_similarity', 'min_success_rate'):
            if key in filters:
                self.config[key] = float(filters[key])
        if 'min_confidence' in filters:
            v = filters['min_confidence']
            self.config['min_confidence'] = None if v is None else float(v)
        diversity = cfg.get('diversity', {}) or {}
        if 'diversity_threshold' in diversity:
            self.config['diversity_threshold'] = float(diversity['diversity_threshold'])
        if 'knn_k' in cfg:
            self.config['knn_k'] = max(1, int(cfg['knn_k']))
        for key, allowed in (('similarity_mode', ('examples', 'template')),
                             ('example_aggregation', ('knn', 'max')),
                             ('rank_by', ('similarity', 'relevance')),
                             ('candidate_pool', ('all', 'pattern'))):
            if key in cfg:
                if cfg[key] not in allowed:
                    raise ValueError(f"memory_retrieval.{key} must be one of {allowed}, got {cfg[key]!r}")
                self.config[key] = cfg[key]

    def retrieve_strategies(
        self,
        context: RetrievalContext,
        top_k: int = 3,
        min_confidence: Optional[float] = None,
        ensure_diversity: bool = True
    ) -> List[RetrievalResult]:
        """
        Retrieve most relevant strategies for given context

        Args:
            context: Retrieval context with query and metadata
            top_k: Number of strategies to retrieve
            min_confidence: Optional legacy confidence gate (overrides config)
            ensure_diversity: Whether to ensure diverse strategies

        Returns:
            List of RetrievalResult objects
        """
        logger.debug(f"Retrieving strategies for: {context.query[:50]}...")
        if min_confidence is None:
            min_confidence = self.config['min_confidence']

        # Step 1: Intent-based filtering
        candidate_patterns = self._identify_candidate_patterns(context)

        # Step 2: Get candidates
        if self.config['candidate_pool'] == 'all':
            candidates = self.memory_store.get_all_strategies(active_only=True)
        else:
            candidates = self._get_candidates(context, candidate_patterns, top_k * 3)

        if not candidates:
            logger.debug("No candidate strategies found")
            return []

        # Step 3: Calculate multi-faceted relevance scores.
        # Gate = semantic similarity (ReasoningBank retrieves by embedding
        # similarity) + success-rate floor; the confidence gate is opt-in.
        query_embs = self._query_embeddings(context)
        if (self.config['similarity_mode'] == 'examples'
                and self.config['example_aggregation'] == 'knn'):
            query_embs['knn'] = self._knn_scores(candidates, query_embs.get('question'))
        scored_candidates = []
        for strategy in candidates:
            result = self._calculate_relevance(strategy, context, query_embs=query_embs)
            if result.similarity_score < self.config['min_similarity']:
                continue
            if strategy.success_rate < self.config['min_success_rate']:
                continue
            if min_confidence is not None and result.confidence < min_confidence:
                continue
            scored_candidates.append(result)
        
        # Step 4: Rank and select top-k
        rank_key = 'similarity_score' if self.config['rank_by'] == 'similarity' else 'relevance_score'
        scored_candidates.sort(key=lambda x: getattr(x, rank_key), reverse=True)
        
        # Step 5: Ensure diversity if requested
        if ensure_diversity:
            selected = self._select_diverse_strategies(scored_candidates, top_k)
        else:
            selected = scored_candidates[:top_k]
        
        #logger.info(f"Retrieved {len(selected)} strategies (from {len(candidates)} candidates)")
        return selected
    
    def _identify_candidate_patterns(self, context: RetrievalContext) -> List[str]:
        """Identify potential SQL patterns from context"""
            
        patterns = set()
        query_lower = context.query.lower()
            
        # Detect aggregation patterns
        if any(word in query_lower for word in ['average', 'mean', 'avg', 'sum', 'total', 'count', 'how many', 'number of', 'max', 'maximum', 'min', 'minimum']):
            patterns.add('aggregation')
            
        # Detect grouping patterns
        if any(word in query_lower for word in ['each', 'every', 'per', 'by', 'group']):
            patterns.add('grouping')
        
        # Detect ranking patterns
        if any(word in query_lower for word in ['top', 'bottom', 'highest', 'lowest', 'best', 'worst', 'first', 'last']):
            patterns.add('ranking')
            patterns.add('ordering')
        
        # Detect filtering patterns
        if any(word in query_lower for word in ['where', 'with', 'that', 'which', 'greater', 'less', 'equal', 'between']):
            patterns.add('filtering')
        
        # Detect join patterns from schema
        if context.schema and len(context.schema.get('tables', [])) > 1:
            # Check if query mentions multiple tables/entities
            table_names = [t.lower() for t in context.schema.get('tables', [])]
            mentioned_tables = sum(1 for table in table_names if table in query_lower)
            if mentioned_tables > 1:
                patterns.add('join')  # ← CHANGE THIS FROM 'JOIN' to 'join'
        
        # Use semantic analysis if available
        if context.semantic_analysis:
            intent = context.semantic_analysis.get('intent', '')
            if intent:
                # Extract patterns from intent (convert to lowercase)
                intent_patterns = [p.lower() for p in intent.split('_')]  # ← ADD .lower()
                patterns.update(intent_patterns)
        
        # Always include basic select as fallback
        if not patterns:
            patterns.add('basic_select')  # ← CHANGE THIS FROM 'BASIC_SELECT' to 'basic_select'
        
        return list(patterns)
    
    def _get_candidates(
        self,
        context: RetrievalContext,
        patterns: List[str],
        max_candidates: int
    ) -> List[ReasoningStrategy]:
        """Get candidate strategies from multiple sources"""
        
        candidates = []
        seen_ids = set()
        
        logger.debug(f"Looking for patterns: {patterns}")  # ← ADD THIS
        
        # Source 1: Pattern-based retrieval.
        # Stored patterns are UPPERCASE compounds from the generated SQL
        # (e.g. 'AGGREGATION_GROUPING'), while the question-side patterns are
        # lowercase single components ('aggregation'). The old exact
        # `WHERE pattern = ?` lookup therefore never matched anything.
        # Match on shared components, case-insensitively.
        wanted = {p.lower() for p in patterns}
        if wanted:
            for strategy in self.memory_store.get_all_strategies(active_only=True):
                parts = {p.lower() for p in (strategy.pattern or '').split('_') if p}
                if parts & wanted or (strategy.pattern or '').lower() in wanted:
                    if strategy.strategy_id not in seen_ids:
                        candidates.append(strategy)
                        seen_ids.add(strategy.strategy_id)

        logger.debug(f"After pattern matching: {len(candidates)} candidates")

        # Source 2: Semantic similarity search (always — pattern matching is
        # keyword-based and misses paraphrases)
        search_query = self._build_search_query(context)
        similar_strategies = self.memory_store.search_strategies(
            query=search_query,
            n_results=max_candidates,
            min_success_rate=0.0
        )
        for strategy, _ in similar_strategies:
            if strategy.strategy_id not in seen_ids:
                candidates.append(strategy)
                seen_ids.add(strategy.strategy_id)

        logger.debug(f"After semantic search: {len(candidates)} candidates")

        # The former Source 3 ("fill up with any strategies in DB order") is
        # removed: it injected arbitrary strategies unrelated to the question.
        # No truncation here either — all candidates are scored (embeddings
        # are cached) and the similarity gate + top-k decide.
        return candidates
    
    def _build_search_query(self, context: RetrievalContext) -> str:
        "Build search query from context"
    
        parts = [context.query]
        
        # Add semantic analysis if available
        if context.semantic_analysis:
            # Handle metrics (can be list of dicts or list of strings)
            metrics = context.semantic_analysis.get('relevant_metrics', [])
            if metrics:
                # Convert dicts to strings if needed
                metric_strs = []
                for m in metrics:
                    if isinstance(m, dict):
                        metric_strs.append(m.get('name', str(m)))
                    else:
                        metric_strs.append(str(m))
                
                if metric_strs:
                    parts.append(f"Metrics: {', '.join(metric_strs)}")
            
            # Handle dimensions (can be list of dicts or list of strings)
            dimensions = context.semantic_analysis.get('relevant_dimensions', [])
            if dimensions:
                # Convert dicts to strings if needed
                dim_strs = []
                for d in dimensions:
                    if isinstance(d, dict):
                        dim_strs.append(d.get('name', str(d)))
                    else:
                        dim_strs.append(str(d))
                
                if dim_strs:
                    parts.append(f"Dimensions: {', '.join(dim_strs)}")
        
        # Database name / difficulty are deliberately NOT added: strategies
        # are database-agnostic, so these tokens only dilute the embedding
        # and lower the question↔strategy similarity.
        return " | ".join(parts)
    
    def _calculate_relevance(
        self,
        strategy: ReasoningStrategy,
        context: RetrievalContext,
        query_embs: Optional[Dict[str, Optional[List[float]]]] = None
    ) -> RetrievalResult:
        """Calculate multi-faceted relevance score"""

        # Component 1: Semantic similarity
        similarity_score = self._calculate_similarity(strategy, context, query_embs=query_embs)
        
        # Component 2: Intent matching
        intent_score = self._calculate_intent_match(strategy, context)
        
        # Component 3: Performance score
        performance_score = strategy.success_rate
        
        # Component 4: Recency score
        recency_score = self._calculate_recency_score(strategy)
        
        # Weighted combination
        relevance_score = (
            self.config['similarity_weight'] * similarity_score +
            self.config['intent_weight'] * intent_score +
            self.config['performance_weight'] * performance_score +
            self.config['recency_weight'] * recency_score
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            similarity_score,
            intent_score,
            performance_score,
            strategy.sample_count
        )
        
        # Generate reasoning
        reasoning = self._generate_reasoning(
            strategy,
            similarity_score,
            intent_score,
            performance_score
        )
        
        return RetrievalResult(
            strategy=strategy,
            relevance_score=relevance_score,
            similarity_score=similarity_score,
            intent_match_score=intent_score,
            performance_score=performance_score,
            recency_score=recency_score,
            confidence=confidence,
            reasoning=reasoning
        )
    
    def _embed(self, text: str) -> Optional[List[float]]:
        if hasattr(self.embedding_gen, 'encode'):
            return self.embedding_gen.encode(text).tolist()
        if hasattr(self.embedding_gen, 'get_embedding'):
            return self.embedding_gen.get_embedding(text)
        logger.warning("EmbeddingGenerator has no known embedding method")
        return None

    def _strategy_embedding(self, strategy: ReasoningStrategy) -> Optional[List[float]]:
        version = getattr(strategy, 'version', 0)
        cached = self._strategy_emb_cache.get(strategy.strategy_id)
        if cached is not None and cached[0] == version:
            return cached[1]
        emb = self._embed(self._strategy_to_search_text(strategy))
        if emb is not None:
            self._strategy_emb_cache[strategy.strategy_id] = (version, emb)
        return emb

    def _query_embeddings(self, context: RetrievalContext) -> Dict[str, Optional[List[float]]]:
        """'question' = the bare question (compared with example questions);
        'search' = question + semantic metrics/dimensions (compared with template
        text). Computed once per retrieval call."""
        search_text = self._build_search_query(context)
        q_emb = self._embed(context.query)
        return {'question': q_emb,
                'search': q_emb if search_text == context.query else self._embed(search_text)}

    @staticmethod
    def _example_questions(strategy: ReasoningStrategy) -> List[str]:
        return [q for q in ((strategy.applicability or {}).get('example_questions') or []) if q]

    def _example_matrix(self, strategy: ReasoningStrategy) -> Optional[np.ndarray]:
        examples = self._example_questions(strategy)
        if not examples:
            return None
        version = getattr(strategy, 'version', 0)
        cached = self._example_emb_cache.get(strategy.strategy_id)
        if cached is not None and cached[0] == version and cached[1] == len(examples):
            return cached[2]
        rows = [self._embed(q) for q in examples]
        rows = [r for r in rows if r is not None]
        if not rows:
            return None
        m = np.asarray(rows, dtype=float)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        m = m / np.where(norms == 0, 1.0, norms)
        self._example_emb_cache[strategy.strategy_id] = (version, len(examples), m)
        return m

    def _knn_scores(self, strategies: List[ReasoningStrategy],
                    q: Optional[List[float]]) -> Dict[str, float]:
        """k-NN vote over example questions of all strategies that have them."""
        if q is None:
            return {}
        qv = np.asarray(q, dtype=float)
        n = np.linalg.norm(qv)
        if n == 0:
            return {}
        qv = qv / n
        sims, owners = [], []
        for s in strategies:
            m = self._example_matrix(s)
            if m is not None:
                sims.append(m @ qv)
                owners.extend([s.strategy_id] * m.shape[0])
        if not sims:
            return {}
        sims = np.clip(np.concatenate(sims), 0.0, 1.0)
        k = min(self.config['knn_k'], len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        scores: Dict[str, float] = {}
        for i in top:
            scores[owners[i]] = scores.get(owners[i], 0.0) + float(sims[i]) / k
        # strategies with examples but no neighbour in the top-k score 0
        for s in strategies:
            if self._example_questions(s):
                scores.setdefault(s.strategy_id, 0.0)
        return scores

    def _calculate_similarity(
        self,
        strategy: ReasoningStrategy,
        context: RetrievalContext,
        query_embs: Optional[Dict[str, Optional[List[float]]]] = None
    ) -> float:
        """Calculate semantic similarity between strategy and query"""

        try:
            if query_embs is None:
                query_embs = self._query_embeddings(context)

            if self.config['similarity_mode'] == 'examples':
                knn = query_embs.get('knn')
                if knn is not None and strategy.strategy_id in knn:
                    return knn[strategy.strategy_id]
                m = self._example_matrix(strategy)
                q = query_embs.get('question')
                if m is not None and q is not None:
                    qv = np.asarray(q, dtype=float)
                    n = np.linalg.norm(qv)
                    if n == 0:
                        return 0.0
                    return float(max(0.0, min(1.0, float(np.max(m @ (qv / n))))))
                # no example questions stored -> template similarity below

            query_emb = query_embs.get('search')
            strategy_emb = self._strategy_embedding(strategy)
            if query_emb is None or strategy_emb is None:
                # No embeddings available: neutral score. 0.0 would make the
                # similarity gate reject everything.
                return 0.5

            similarity = self._cosine_similarity(query_emb, strategy_emb)
            return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]

        except Exception as e:
            logger.warning(f"Similarity calculation failed: {e}")
            return 0.5  # Return neutral score on error

    # Distilled strategies store question keywords under 'question_keywords'
    # and never set 'sql_patterns'; the scorers only looked at 'keywords' /
    # 'sql_patterns', so keyword and SQL-pattern evidence was always empty.
    _PATTERN_TO_SQL = {
        'join': 'join', 'grouping': 'group by', 'ordering': 'order by',
        'ranking': 'limit',
    }

    @staticmethod
    def _strategy_keywords(strategy: ReasoningStrategy) -> List[str]:
        app = strategy.applicability or {}
        kws = list(app.get('keywords', []) or []) + list(app.get('question_keywords', []) or [])
        return list(dict.fromkeys(k for k in kws if k))

    def _strategy_sql_patterns(self, strategy: ReasoningStrategy) -> set:
        app = strategy.applicability or {}
        pats = {p.lower() for p in (app.get('sql_patterns', []) or [])}
        if not pats:
            for part in (strategy.pattern or '').lower().split('_'):
                if part in self._PATTERN_TO_SQL:
                    pats.add(self._PATTERN_TO_SQL[part])
        return pats

    def _strategy_to_search_text(self, strategy: ReasoningStrategy) -> str:
        """Convert strategy to searchable text"""

        parts = [
            strategy.name,
            strategy.description,
            (strategy.pattern or '').replace('_', ' ').lower(),
            " ".join(strategy.reasoning_steps[:3]),  # First 3 steps
            " ".join(self._strategy_keywords(strategy))
        ]

        return " ".join(p for p in parts if p)
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        
        import math
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def _calculate_intent_match(
        self,
        strategy: ReasoningStrategy,
        context: RetrievalContext
    ) -> float:
        """Calculate how well strategy matches query intent"""
        
        score = 0.0
        matches = 0
        total_checks = 0
        
        query_lower = context.query.lower()
        
        # Check 1: Keyword matching
        strategy_keywords = set(k.lower() for k in self._strategy_keywords(strategy))
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        
        keyword_overlap = len(strategy_keywords & query_words)
        if strategy_keywords:
            keyword_score = keyword_overlap / len(strategy_keywords)
            score += keyword_score
            total_checks += 1
        
        # Check 2: Intent type matching
        if context.semantic_analysis:
            context_intent = context.semantic_analysis.get('intent', '').lower()  # ← ADD .lower()
            strategy_intents = [i.lower() for i in strategy.applicability.get('intent_types', [])]  # ← ADD .lower()
            
            if context_intent and strategy_intents:
                # Check if any intent component matches
                context_parts = set(context_intent.split('_'))
                strategy_parts = set('_'.join(strategy_intents).split('_'))
                
                intent_overlap = len(context_parts & strategy_parts)
                if context_parts:
                    intent_score = intent_overlap / len(context_parts)
                    score += intent_score * 1.5  # Weight intent matching higher
                    total_checks += 1.5
        
        # Check 3: SQL pattern matching - NORMALIZE TO LOWERCASE
        strategy_patterns = self._strategy_sql_patterns(strategy)
        
        # Detect required SQL patterns from query (use lowercase)
        required_patterns = set()
        if any(word in query_lower for word in ['join', 'combine', 'with', 'and']):
            required_patterns.add('join')  # ← CHANGE to lowercase
        if any(word in query_lower for word in ['group', 'each', 'per']):
            required_patterns.add('group by')  # ← CHANGE to lowercase
        if any(word in query_lower for word in ['order', 'sort', 'top', 'highest', 'lowest']):
            required_patterns.add('order by')  # ← CHANGE to lowercase
        if any(word in query_lower for word in ['limit', 'top', 'first', 'last']):
            required_patterns.add('limit')  # ← CHANGE to lowercase
        
        if required_patterns:
            pattern_overlap = len(required_patterns & strategy_patterns)
            pattern_score = pattern_overlap / len(required_patterns)
            score += pattern_score
            total_checks += 1
        
        # Check 4: Pattern exact match - NORMALIZE TO LOWERCASE
        if strategy.pattern:
            # Check if strategy pattern components match query needs
            pattern_parts = set(p.lower() for p in strategy.pattern.split('_'))  # ← ADD .lower()
            
            # Extract implied patterns from query (use lowercase)
            implied_patterns = set()
            if 'aggregat' in query_lower or 'average' in query_lower or 'sum' in query_lower:
                implied_patterns.add('aggregation')  # ← CHANGE to lowercase
            if 'each' in query_lower or 'per' in query_lower:
                implied_patterns.add('grouping')  # ← CHANGE to lowercase
            if 'top' in query_lower or 'rank' in query_lower:
                implied_patterns.add('ranking')  # ← CHANGE to lowercase
            
            if implied_patterns:
                exact_match = len(pattern_parts & implied_patterns)
                if pattern_parts:
                    exact_score = exact_match / len(pattern_parts)
                    score += exact_score
                    total_checks += 1
        
        # Normalize score
        if total_checks > 0:
            return score / total_checks
        
        return 0.0
    
    def _calculate_recency_score(self, strategy: ReasoningStrategy) -> float:
        """Calculate recency score based on last update time"""
        
        try:
            from datetime import datetime
            
            last_updated = datetime.fromisoformat(strategy.last_updated)
            now = datetime.now()
            
            # Days since last update
            days_old = (now - last_updated).days
            
            # Decay function: 1.0 at 0 days, 0.5 at 30 days, 0.1 at 90 days
            if days_old <= 7:
                return 1.0
            elif days_old <= 30:
                return 0.8
            elif days_old <= 60:
                return 0.6
            elif days_old <= 90:
                return 0.4
            else:
                return 0.2
        
        except Exception as e:
            logger.debug(f"Could not calculate recency: {e}")
            return 0.5  # Neutral score
    
    def _calculate_confidence(
        self,
        similarity: float,
        intent_match: float,
        performance: float,
        sample_count: int
    ) -> float:
        """Calculate confidence in retrieval"""
        
        # Base confidence from scores
        base_confidence = (similarity + intent_match + performance) / 3
        
        # Adjust based on sample count
        if sample_count < 5:
            sample_factor = 0.7  # Low confidence with few samples
        elif sample_count < 20:
            sample_factor = 0.85
        elif sample_count < 50:
            sample_factor = 0.95
        else:
            sample_factor = 1.0  # High confidence with many samples
        
        confidence = base_confidence * sample_factor
        
        # Boost confidence if multiple signals are strong
        strong_signals = sum([
            similarity > 0.8,
            intent_match > 0.7,
            performance > 0.8
        ])
        
        if strong_signals >= 2:
            confidence = min(1.0, confidence * 1.1)
        
        return confidence
    
    def _generate_reasoning(
        self,
        strategy: ReasoningStrategy,
        similarity: float,
        intent_match: float,
        performance: float
    ) -> str:
        """Generate human-readable reasoning for retrieval"""
        
        reasons = []
        
        # Similarity reasoning
        if similarity > 0.8:
            reasons.append(f"High semantic similarity ({similarity:.1%})")
        elif similarity > 0.6:
            reasons.append(f"Good semantic match ({similarity:.1%})")
        
        # Intent reasoning
        if intent_match > 0.7:
            reasons.append(f"Strong intent alignment ({intent_match:.1%})")
        elif intent_match > 0.5:
            reasons.append(f"Matching query intent ({intent_match:.1%})")
        
        # Performance reasoning
        if performance > 0.8:
            reasons.append(f"Proven success rate ({performance:.1%})")
        elif performance > 0.6:
            reasons.append(f"Good track record ({performance:.1%})")
        
        # Sample count reasoning
        if strategy.sample_count > 50:
            reasons.append(f"Extensively validated ({strategy.sample_count} examples)")
        elif strategy.sample_count > 20:
            reasons.append(f"Well-tested ({strategy.sample_count} examples)")
        
        if reasons:
            return " | ".join(reasons)
        else:
            return "Potential match based on pattern"
    
    def _select_diverse_strategies(
        self,
        candidates: List[RetrievalResult],
        top_k: int
    ) -> List[RetrievalResult]:
        """Select diverse strategies to avoid redundancy"""
        
        if len(candidates) <= top_k:
            return candidates
        
        selected = [candidates[0]]  # Always take the top candidate
        
        for candidate in candidates[1:]:
            if len(selected) >= top_k:
                break
            
            # Check diversity with already selected strategies
            is_diverse = True
            for selected_result in selected:
                if self._strategies_too_similar(
                    candidate.strategy,
                    selected_result.strategy
                ):
                    is_diverse = False
                    break
            
            if is_diverse:
                selected.append(candidate)
        
        # If we don't have enough diverse strategies, fill with top candidates
        if len(selected) < top_k:
            for candidate in candidates:
                if candidate not in selected:
                    selected.append(candidate)
                    if len(selected) >= top_k:
                        break
        
        return selected
    
    def _strategies_too_similar(
        self,
        strategy1: ReasoningStrategy,
        strategy2: ReasoningStrategy
    ) -> bool:
        """Check if two strategies are too similar"""
        
        # Same pattern = too similar
        if strategy1.pattern == strategy2.pattern:
            return True
        
        # Check keyword overlap
        keywords1 = set(self._strategy_keywords(strategy1))
        keywords2 = set(self._strategy_keywords(strategy2))
        
        if keywords1 and keywords2:
            overlap = len(keywords1 & keywords2) / len(keywords1 | keywords2)
            if overlap > self.config['diversity_threshold']:
                return True
        
        return False
    
    def retrieve_by_pattern(
        self,
        pattern: str,
        top_k: int = 3
    ) -> List[ReasoningStrategy]:
        """Retrieve strategies by exact pattern match"""
        
        strategies = self.memory_store.get_strategies_by_pattern(pattern)
        
        # Sort by success rate
        strategies.sort(key=lambda s: s.success_rate, reverse=True)
        
        return strategies[:top_k]
    
    def retrieve_similar_to_strategy(
        self,
        strategy_id: str,
        top_k: int = 5
    ) -> List[Tuple[ReasoningStrategy, float]]:
        """Find strategies similar to a given strategy"""
        
        # Get the reference strategy
        ref_strategy = self.memory_store.get_strategy(strategy_id)
        if not ref_strategy:
            return []
        
        # Search using strategy description
        search_text = self._strategy_to_search_text(ref_strategy)
        
        results = self.memory_store.search_strategies(
            query=search_text,
            n_results=top_k + 1  # +1 because reference will be included
        )
        
        # Filter out the reference strategy itself
        filtered = [
            (s, score) for s, score in results
            if s.strategy_id != strategy_id
        ]
        
        return filtered[:top_k]
    
    def get_complementary_strategies(
        self,
        strategy_id: str,
        top_k: int = 3
    ) -> List[ReasoningStrategy]:
        """Get strategies that complement the given strategy"""
        
        # This would query strategy_relationships table
        # For now, return strategies with different patterns
        
        ref_strategy = self.memory_store.get_strategy(strategy_id)
        if not ref_strategy:
            return []
        
        # Get strategies with different patterns
        all_strategies = self.memory_store.get_all_strategies()
        
        # Filter for different patterns but potentially complementary
        complementary = []
        ref_pattern_parts = set(ref_strategy.pattern.split('_'))
        
        for strategy in all_strategies:
            if strategy.strategy_id == strategy_id:
                continue
            
            pattern_parts = set(strategy.pattern.split('_'))
            
            # Check if patterns have some overlap but are not identical
            overlap = len(ref_pattern_parts & pattern_parts)
            if 0 < overlap < len(ref_pattern_parts):
                complementary.append(strategy)
        
        # Sort by success rate
        complementary.sort(key=lambda s: s.success_rate, reverse=True)
        
        return complementary[:top_k]
    
    def format_for_prompt(self, results: List[RetrievalResult]) -> str:
        """Format retrieved strategies for LLM prompt"""
        
        if not results:
            return ""
        
        formatted_parts = []
        
        for i, result in enumerate(results, 1):
            strategy = result.strategy
            
            formatted = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRATEGY #{i}: {strategy.name}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 Performance: {strategy.success_rate:.1%} success rate ({strategy.sample_count} examples)
🎯 Relevance: {result.relevance_score:.1%}
💡 Why selected: {result.reasoning}

WHEN TO APPLY:
{chr(10).join(f"  ✓ {kw}" for kw in self._strategy_keywords(strategy)[:5])}

REASONING STEPS:
{chr(10).join(f"  {step}" for step in strategy.reasoning_steps)}

CRITICAL RULES:
{chr(10).join(f"  ⚠️  {rule}" for rule in strategy.critical_rules)}

COMMON MISTAKES TO AVOID:
{chr(10).join(f"  ❌ {p['mistake']} → ✅ {p['fix']}" for p in strategy.common_pitfalls[:3])}

SQL STRUCTURE HINT:
{strategy.sql_template_hints.get('structure', 'N/A')}
"""
            formatted_parts.append(formatted)
        
        return "\n".join(formatted_parts)
    
    def get_retrieval_statistics(self) -> Dict:
        """Get statistics about retrieval performance"""
        
        # This would track retrieval history
        # For now, return basic stats
        
        return {
            'total_strategies': len(self.memory_store.get_all_strategies()),
            'avg_success_rate': self.memory_store.get_statistics().get('avg_success_rate', 0.0),
            'config': self.config
        }