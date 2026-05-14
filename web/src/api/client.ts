/** API client — fetch wrapper and SSE consumer. */

import type {
  AppConfig,
  InterruptStatus,
  QueryRequest,
  ResumeRequest,
  SessionInfo,
  SessionListResponse,
  SessionMessagesResponse,
  SSEEvent,
  UpdateConfigRequest,
} from './types';

const BASE = '/api';

/** Generic fetch wrapper for JSON endpoints. */
async function fetchJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// ---------- Session API ----------

export async function listSessions(): Promise<SessionInfo[]> {
  const data = await fetchJSON<SessionListResponse>('/sessions');
  return data.sessions;
}

export async function createSession(): Promise<SessionInfo> {
  return fetchJSON<SessionInfo>('/sessions', { method: 'POST' });
}

export async function getSessionMessages(sessionId: string): Promise<SessionMessagesResponse> {
  return fetchJSON<SessionMessagesResponse>(`/sessions/${sessionId}`);
}

export async function deleteSession(sessionId: string): Promise<void> {
  await fetchJSON(`/sessions/${sessionId}`, { method: 'DELETE' });
}

// ---------- Query API ----------

export async function getInterruptStatus(sessionId: string): Promise<InterruptStatus> {
  return fetchJSON<InterruptStatus>(`/query/status/${sessionId}`);
}

// ---------- Config API ----------

export async function getConfig(): Promise<AppConfig> {
  return fetchJSON<AppConfig>('/config');
}

export async function updateConfig(req: UpdateConfigRequest): Promise<AppConfig> {
  return fetchJSON<AppConfig>('/config', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

/** Start an SSE stream for a query. Returns the raw Response for SSE parsing. */
export async function startQueryStream(req: QueryRequest): Promise<Response> {
  const res = await fetch(`${BASE}/query/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail.detail || `HTTP ${res.status}`);
  }
  return res;
}

/** Start an SSE stream for a resume (human-in-the-loop). */
export async function startResumeStream(req: ResumeRequest): Promise<Response> {
  const res = await fetch(`${BASE}/query/resume`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail.detail || `HTTP ${res.status}`);
  }
  return res;
}

// ---------- SSE Parser ----------

/** Parse an SSE stream from a Response. Calls onEvent for each parsed frame. */
export async function consumeSSEStream(
  response: Response,
  onEvent: (event: SSEEvent) => void,
): Promise<void> {
  if (!response.body) return;

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    // Split into SSE frames (separated by double newline)
    const frames = buffer.split('\n\n');
    buffer = frames.pop()!; // Keep incomplete frame in buffer

    for (const frame of frames) {
      const eventType = frame.match(/^event: (.+)/m)?.[1];
      const dataMatch = frame.match(/^data: (.+)/m)?.[1];

      if (eventType && dataMatch) {
        try {
          const data = JSON.parse(dataMatch);
          onEvent({ type: eventType as SSEEvent['type'], data });
        } catch {
          // Skip malformed JSON
        }
      }
    }
  }

  // Process any remaining data in buffer
  if (buffer.trim()) {
    const eventType = buffer.match(/^event: (.+)/m)?.[1];
    const dataMatch = buffer.match(/^data: (.+)/m)?.[1];
    if (eventType && dataMatch) {
      try {
        const data = JSON.parse(dataMatch);
        onEvent({ type: eventType as SSEEvent['type'], data });
      } catch {
        // Skip
      }
    }
  }
}
