/** Zustand store — global chat state. */

import { create } from 'zustand';
import type {
  AppConfig,
  ChatMessage,
  SSEEvent,
  SessionInfo,
  ToolEntry,
  UpdateConfigRequest,
  Usage,
} from '../api/types';

// Stable empty array — never create a new [] in selectors
const EMPTY_MESSAGES: ChatMessage[] = [];

interface ChatState {
  // Sessions
  sessions: SessionInfo[];
  activeSessionId: string | null;

  // Messages per session
  messages: Record<string, ChatMessage[]>;

  // Streaming state
  streaming: boolean;

  // Human-in-the-loop
  interrupted: boolean;
  interruptQuestion: string | null;

  // Configuration
  config: AppConfig | null;
  showSettings: boolean;

  // Actions
  setSessions: (sessions: SessionInfo[]) => void;
  addSession: (session: SessionInfo) => void;
  removeSession: (id: string) => void;
  setActiveSession: (id: string) => void;
  setStreaming: (v: boolean) => void;
  setInterrupted: (v: boolean, question?: string | null) => void;
  setConfig: (config: AppConfig) => void;
  setShowSettings: (v: boolean) => void;
  updateConfig: (req: UpdateConfigRequest) => Promise<void>;

  /** Add a user message to the active session */
  addUserMessage: (text: string) => void;

  /** Handle a single SSE event — update the current assistant message (single set call) */
  handleEvent: (event: SSEEvent) => void;

  /** Finalize the current assistant turn */
  finalizeAssistantTurn: () => void;

  /** Load messages from session data */
  setSessionMessages: (sessionId: string, messages: ChatMessage[]) => void;
}

let _msgCounter = 0;
function nextId(): string {
  return `msg_${++_msgCounter}_${Date.now()}`;
}

function makeAssistantMessage(): ChatMessage {
  return {
    id: nextId(),
    role: 'assistant',
    text: '',
    thinking: '',
    tools: [],
    compactPreview: '',
    error: '',
    isRecoverableError: false,
    stopReason: '',
    usage: null,
  };
}

export const useChatStore = create<ChatState>((set, get) => ({
  sessions: [],
  activeSessionId: null,
  messages: {},
  streaming: false,
  interrupted: false,
  interruptQuestion: null,
  config: null,
  showSettings: false,

  setSessions: (sessions) => set({ sessions }),
  addSession: (session) =>
    set((s) => ({ sessions: [session, ...s.sessions] })),
  removeSession: (id) =>
    set((s) => ({
      sessions: s.sessions.filter((x) => x.id !== id),
      messages: Object.fromEntries(Object.entries(s.messages).filter(([k]) => k !== id)),
      activeSessionId: s.activeSessionId === id ? null : s.activeSessionId,
    })),
  setActiveSession: (id) => set({ activeSessionId: id }),
  setStreaming: (v) => set({ streaming: v }),
  setInterrupted: (v, question) =>
    set({ interrupted: v, interruptQuestion: question ?? null }),
  setConfig: (config) => set({ config }),
  setShowSettings: (v) => set({ showSettings: v }),
  updateConfig: async (req) => {
    const { updateConfig: apiUpdateConfig } = await import('../api/client');
    const newConfig = await apiUpdateConfig(req);
    set({ config: newConfig });
  },

  addUserMessage: (text) => {
    const sid = get().activeSessionId;
    if (!sid) return;
    const msg: ChatMessage = {
      id: nextId(),
      role: 'user',
      text,
      thinking: '',
      tools: [],
      compactPreview: '',
      error: '',
      isRecoverableError: false,
      stopReason: '',
      usage: null,
    };
    set((s) => ({
      messages: {
        ...s.messages,
        [sid]: [...(s.messages[sid] ?? []), msg],
      },
    }));
  },

  // handleEvent does a SINGLE set() call — inlines ensureAssistantMessage logic
  handleEvent: (event) => {
    const sid = get().activeSessionId;
    if (!sid) return;

    const currentMsgs = get().messages[sid] ?? [];
    let msgs = currentMsgs;
    const lastMsg = msgs.length > 0 ? msgs[msgs.length - 1] : null;

    // If no assistant slot exists (or last one is finalized), prepend one
    let needsNewAssistant = !lastMsg
      || lastMsg.role !== 'assistant'
      || !!lastMsg.stopReason;

    if (needsNewAssistant) {
      msgs = [...msgs, makeAssistantMessage()];
    }

    const lastIdx = msgs.length - 1;
    const target = msgs[lastIdx]!;
    let updated: ChatMessage;

    switch (event.type) {
      case 'text_delta': {
        const d = event.data as { text: string };
        updated = { ...target, text: target.text + d.text };
        break;
      }
      case 'thinking_delta': {
        const d = event.data as { text: string };
        updated = { ...target, thinking: target.thinking + d.text };
        break;
      }
      case 'tool_use_start': {
        const d = event.data as { tool_name: string; tool_id: string; input: Record<string, unknown> };
        const tool: ToolEntry = {
          toolName: d.tool_name,
          toolId: d.tool_id,
          input: d.input,
          result: '',
          isError: false,
          loading: true,
        };
        updated = { ...target, tools: [...target.tools, tool] };
        break;
      }
      case 'tool_result_ready': {
        const d = event.data as { tool_id: string; content: string; is_error: boolean };
        const tools = target.tools.map((t) =>
          t.toolId === d.tool_id || (t.loading && d.tool_id === '')
            ? { ...t, result: d.content, isError: d.is_error, loading: false }
            : t,
        );
        if (!target.tools.some((t) => t.toolId === d.tool_id) && d.tool_id === '') {
          const idx = tools.findIndex((t) => t.loading);
          if (idx >= 0) tools[idx] = { ...tools[idx]!, result: d.content, isError: d.is_error, loading: false };
        }
        updated = { ...target, tools };
        break;
      }
      case 'compact_occurred': {
        const d = event.data as { summary_preview: string };
        updated = { ...target, compactPreview: d.summary_preview };
        break;
      }
      case 'turn_complete': {
        const d = event.data as { stop_reason: string; usage: Usage };
        updated = { ...target, stopReason: d.stop_reason, usage: d.usage };
        break;
      }
      case 'error_event': {
        const d = event.data as { message: string; is_recoverable: boolean };
        updated = { ...target, error: d.message, isRecoverableError: d.is_recoverable };
        break;
      }
      default:
        return;
    }

    const newMsgs = [...msgs];
    newMsgs[lastIdx] = updated;

    // Single set() call for the entire event
    set((s) => ({
      messages: { ...s.messages, [sid]: newMsgs },
    }));
  },

  finalizeAssistantTurn: () => {
    const sid = get().activeSessionId;
    if (!sid) return;
    const msgs = get().messages[sid] ?? [];
    if (msgs.length === 0) return;
    const last = msgs[msgs.length - 1]!;
    if (last.role === 'assistant' && !last.stopReason) {
      const newMsgs = [...msgs];
      newMsgs[newMsgs.length - 1] = { ...last, stopReason: 'end_turn' };
      set((s) => ({
        messages: { ...s.messages, [sid]: newMsgs },
      }));
    }
  },

  setSessionMessages: (sessionId, messages) =>
    set((s) => ({
      messages: { ...s.messages, [sessionId]: messages },
    })),
}));

/** Selector helper: get messages for active session with stable empty array fallback. */
export function selectActiveMessages(s: ChatState): ChatMessage[] {
  const sid = s.activeSessionId;
  if (!sid) return EMPTY_MESSAGES;
  return s.messages[sid] ?? EMPTY_MESSAGES;
}
