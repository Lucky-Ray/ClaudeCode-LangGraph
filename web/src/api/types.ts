/** TypeScript types mirroring the backend QueryEvent SSE protocol + API DTOs. */

// ---------- SSE Event payloads ----------

export interface TextDeltaPayload {
  text: string;
}

export interface ThinkingDeltaPayload {
  text: string;
}

export interface ToolUseStartPayload {
  tool_name: string;
  tool_id: string;
  input: Record<string, unknown>;
}

export interface ToolResultReadyPayload {
  tool_id: string;
  content: string;
  is_error: boolean;
}

export interface CompactOccurredPayload {
  summary_preview: string;
}

export interface UsagePayload {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens: number;
  cache_read_input_tokens: number;
}

export interface TurnCompletePayload {
  stop_reason: string;
  usage: UsagePayload;
}

export interface ErrorEventPayload {
  message: string;
  is_recoverable: boolean;
}

/** Union of all SSE event payloads */
export type SSEEventData =
  | TextDeltaPayload
  | ThinkingDeltaPayload
  | ToolUseStartPayload
  | ToolResultReadyPayload
  | CompactOccurredPayload
  | TurnCompletePayload
  | ErrorEventPayload;

/** SSE event type names */
export type SSEEventType =
  | 'text_delta'
  | 'thinking_delta'
  | 'tool_use_start'
  | 'tool_result_ready'
  | 'compact_occurred'
  | 'turn_complete'
  | 'error_event';

/** A parsed SSE frame */
export interface SSEEvent {
  type: SSEEventType;
  data: SSEEventData;
}

// ---------- API DTOs ----------

export interface SessionInfo {
  id: string;
  message_count: number;
}

export interface SessionListResponse {
  sessions: SessionInfo[];
}

export interface SessionMessagesResponse {
  session_id: string;
  messages: MessageRecord[];
}

export interface MessageRecord {
  type: string;
  content: string | unknown[];
  uuid: string;
  timestamp: string;
  stop_reason?: string;
  usage?: { input_tokens: number; output_tokens: number };
  model?: string;
  summary?: string;
  level?: string;
}

export interface QueryRequest {
  session_id: string;
  message: string;
}

export interface ResumeRequest {
  session_id: string;
  answer: string;
}

export interface InterruptStatus {
  interrupted: boolean;
  question: string | null;
}

// ---------- Configuration ----------

export interface AppConfig {
  model: string;
  api_key_set: boolean;
  base_url: string | null;
  max_tokens: number;
  max_turns: number;
  cwd: string;
  available_models: string[];
}

export interface UpdateConfigRequest {
  model?: string;
  api_key?: string;
  base_url?: string;
  max_tokens?: number;
  max_turns?: number;
}

// ---------- Frontend message model ----------

export interface ToolEntry {
  toolName: string;
  toolId: string;
  input: Record<string, unknown>;
  result: string;
  isError: boolean;
  loading: boolean;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens: number;
  cache_read_input_tokens: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  text: string;
  thinking: string;
  tools: ToolEntry[];
  compactPreview: string;
  error: string;
  isRecoverableError: boolean;
  stopReason: string;
  usage: Usage | null;
}
