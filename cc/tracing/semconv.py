"""Semantic convention constants for CC agent observability.

Defines all metric names, span names, and attribute keys used across
the tracing/metrics/observability system. Centralized here so that
(1) renaming is a single-point change, (2) IDE auto-complete works,
(3) OTel gen_ai.* conventions are consistently applied.

Reference: https://opentelemetry.io/docs/specs/semconv/gen-ai/
"""

from __future__ import annotations


# ── Span names ──────────────────────────────────────────────────────────────

SPAN_REQUEST = "cc.request"
SPAN_COMPACT_CHECK = "cc.graph.compact_check"
SPAN_RAG_RETRIEVAL = "cc.graph.rag_retrieval"
SPAN_AGENT = "cc.graph.agent"
SPAN_TOOLS = "cc.graph.tools"
SPAN_TOOL_PREFIX = "cc.tool."          # cc.tool.{tool_name}
SPAN_MEMORY_EXTRACT = "cc.graph.memory_extract"
SPAN_COMPACT = "cc.graph.compact"
SPAN_ERROR_RECOVERY = "cc.graph.error_recovery"


# ── Metric names ────────────────────────────────────────────────────────────

# Histograms (distributions)
METRIC_SESSION_TURN_DURATION = "cc.session.turn_duration"
METRIC_TOOL_EXECUTION_DURATION = "cc.tool.execution.duration"
METRIC_RAG_RETRIEVAL_DURATION = "cc.rag.retrieval.duration"
METRIC_COMPACT_DURATION = "cc.compact.duration"
METRIC_EMBEDDING_FLUSH_DURATION = "cc.embedding_queue.flush_duration"
METRIC_GENAI_SERVER_TTFT = "gen_ai.server.ttft"
METRIC_GENAI_SERVER_TBT = "gen_ai.server.time_per_output_token"

# Counters (monotonic increasing)
METRIC_GENAI_TOTAL_REQUESTS = "gen_ai.total.requests"
METRIC_GENAI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
METRIC_GENAI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
METRIC_TOOL_CALLS = "cc.tool.calls"
METRIC_RAG_RETRIEVAL_REQUESTS = "cc.rag.retrieval.requests"
METRIC_ERRORS_TOTAL = "cc.errors.total"
METRIC_SESSIONS_CREATED = "cc.sessions.created"
METRIC_SESSIONS_TURNS = "cc.sessions.turns"

# Gauges (instantaneous values)
METRIC_SESSIONS_ACTIVE = "cc.sessions.active"
METRIC_EMBEDDING_QUEUE_DEPTH = "cc.embedding_queue.depth"


# ── Attribute keys (gen_ai.* standard) ─────────────────────────────────────

ATTR_GEN_AI_SYSTEM = "gen_ai.system"
ATTR_GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
ATTR_GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
ATTR_GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
ATTR_GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
ATTR_GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
ATTR_GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ATTR_GEN_AI_TOOL_NAME = "gen_ai.tool.name"
ATTR_GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
ATTR_GEN_AI_SERVER_TTFT = "gen_ai.server.time_to_first_token"
ATTR_GEN_AI_SERVER_TBT = "gen_ai.server.time_per_output_token"


# ── Attribute keys (cc.* custom) ───────────────────────────────────────────

ATTR_SESSION_ID = "cc.session_id"
ATTR_REQUEST_ID = "cc.request_id"
ATTR_USER_ID = "cc.user_id"
ATTR_CWD = "cc.cwd"
ATTR_MODE = "cc.mode"                      # "cli" | "web"
ATTR_TRANSPORT = "cc.transport"            # "sse" | "websocket" | "cli" | "embedded"

# compact_check
ATTR_ESTIMATED_TOKENS = "cc.estimated_tokens"
ATTR_CONTEXT_WINDOW = "cc.context_window"
ATTR_NEED_COMPACT = "cc.need_compact"
ATTR_COMPACT_CONSECUTIVE_FAILURES = "cc.compact_consecutive_failures"

# rag_retrieval
ATTR_QUERY_TEXT = "cc.query_text"
ATTR_QUERY_WINDOW = "cc.query_window"
ATTR_SCOPE = "cc.scope"
ATTR_RETRIEVAL_STRATEGY = "cc.retrieval_strategy"
ATTR_TOP_K = "cc.top_k"
ATTR_MIN_SCORE = "cc.min_score"
ATTR_HITS_COUNT = "cc.hits_count"
ATTR_TOTAL_TOKENS_RETRIEVED = "cc.total_tokens_retrieved"
ATTR_MAX_TOKENS_LIMIT = "cc.max_tokens_limit"
ATTR_VECTOR_BACKEND_TYPE = "cc.vector_backend_type"

# agent
ATTR_STREAM = "cc.stream"
ATTR_STOP_REASON = "cc.stop_reason"
ATTR_TOOL_CALLS_COUNT = "cc.tool_calls_count"
ATTR_TURN_COUNT = "cc.turn_count"
ATTR_MAX_TURNS = "cc.max_turns"
ATTR_CURRENT_MAX_TOKENS = "cc.current_max_tokens"
ATTR_RAG_CONTEXT_PRESENT = "cc.rag_context_present"

# tools
ATTR_TOOL_NAME = "cc.tool_name"
ATTR_TOOL_CALL_ID = "cc.tool_call_id"
ATTR_IS_CONCURRENCY_SAFE = "cc.is_concurrency_safe"
ATTR_IS_ERROR = "cc.is_error"
ATTR_RESULT_LENGTH = "cc.result_length"
ATTR_PERMISSION_DECISION = "cc.permission_decision"
ATTR_CACHE_HIT = "cc.cache_hit"
ATTR_CONCURRENT_SAFE_COUNT = "cc.concurrent_safe_count"
ATTR_CONCURRENT_UNSAFE_COUNT = "cc.concurrent_unsafe_count"
ATTR_CACHE_HITS = "cc.cache_hits"
ATTR_CACHE_MISSES = "cc.cache_misses"

# memory_extract
ATTR_INCREMENTAL_COUNT = "cc.incremental_count"
ATTR_MEMORIES_EXTRACTED = "cc.memories_extracted"
ATTR_MEMORIES_SKIPPED_DUPLICATE = "cc.memories_skipped_duplicate"
ATTR_MEMORIES_WRITTEN = "cc.memories_written"
ATTR_INDEXING_WRITES = "cc.indexing_writes"

# compact
ATTR_BEFORE_MESSAGES = "cc.before_messages"
ATTR_AFTER_MESSAGES = "cc.after_messages"
ATTR_KEEP_MESSAGES = "cc.keep_messages"
ATTR_STRATEGY = "cc.strategy"
ATTR_INTERVAL = "cc.interval"
ATTR_OVERLAP = "cc.overlap"
ATTR_SUMMARY_TOKEN_ESTIMATE = "cc.summary_token_estimate"

# error_recovery
ATTR_ERROR_TYPE = "cc.error_type"
ATTR_RETRY_COUNT = "cc.retry_count"
ATTR_MAX_RETRY = "cc.max_retry"
ATTR_RECOVERY_ACTION = "cc.recovery_action"

# request
ATTR_PROMPT_LENGTH = "cc.prompt_length"
ATTR_DURATION_MS = "cc.duration_ms"
ATTR_CHUNKS_SENT = "cc.chunks_sent"
ATTR_CHUNKS_TOTAL = "cc.chunks_total"

# embedding queue
ATTR_BATCH_SIZE = "cc.batch_size"
ATTR_FLUSH_LATENCY_MS = "cc.flush_latency_ms"


# ── Bucket boundaries ───────────────────────────────────────────────────────

# Duration histograms (seconds)
BUCKETS_DURATION_FAST = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0]
BUCKETS_DURATION_MEDIUM = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0]
BUCKETS_DURATION_SLOW = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0]

# Latency histograms (milliseconds)
BUCKETS_LATENCY_MS = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000]

# TTFT / TBT (seconds)
BUCKETS_TTFT = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
BUCKETS_TBT = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]

# Compact (seconds)
BUCKETS_COMPACT = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0]


# ── Error type constants ────────────────────────────────────────────────────

ERROR_TYPE_429 = "429"
ERROR_TYPE_413 = "413"
ERROR_TYPE_529 = "529"
ERROR_TYPE_MAX_OUTPUT = "max_output"
ERROR_TYPE_TOOL_ERROR = "tool_error"
ERROR_TYPE_RAG_ERROR = "rag_error"
ERROR_TYPE_UNKNOWN = "unknown"


# ── Recovery action constants ───────────────────────────────────────────────

ACTION_COMPACT = "compact"
ACTION_BACKOFF = "backoff"
ACTION_ESCALATE = "escalate"
ACTION_FATAL = "fatal"


# ── gen_ai attribute mapping (internal key → OTel semconv key) ──────────────

GEN_AI_ATTR_MAP: dict[str, str] = {
    "model": ATTR_GEN_AI_REQUEST_MODEL,
    "response_model": ATTR_GEN_AI_RESPONSE_MODEL,
    "input_tokens": ATTR_GEN_AI_USAGE_INPUT_TOKENS,
    "output_tokens": ATTR_GEN_AI_USAGE_OUTPUT_TOKENS,
    "prompt_tokens": ATTR_GEN_AI_USAGE_INPUT_TOKENS,
    "completion_tokens": ATTR_GEN_AI_USAGE_OUTPUT_TOKENS,
    "max_tokens": ATTR_GEN_AI_REQUEST_MAX_TOKENS,
    "temperature": ATTR_GEN_AI_REQUEST_TEMPERATURE,
    "tool": ATTR_GEN_AI_TOOL_NAME,
    "tool_name": ATTR_GEN_AI_TOOL_NAME,
    "stop_reason": ATTR_GEN_AI_RESPONSE_FINISH_REASONS,
}
