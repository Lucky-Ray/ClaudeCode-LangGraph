import { useEffect, useState } from 'react';
import { Layout } from './components/Layout';
import { listSessions, createSession, getConfig } from './api/client';
import { useChatStore } from './store';

export default function App() {
  const setSessions = useChatStore((s) => s.setSessions);
  const addSession = useChatStore((s) => s.addSession);
  const setActiveSession = useChatStore((s) => s.setActiveSession);
  const setConfig = useChatStore((s) => s.setConfig);
  const activeSessionId = useChatStore((s) => s.activeSessionId);

  const [initDone, setInitDone] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);

  // Single init effect: load config + sessions + ensure a session exists
  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        // 1. Load config
        const config = await getConfig().catch(() => null);
        if (cancelled) return;
        if (config) setConfig(config);

        // 2. Load sessions
        const sessions = await listSessions().catch(() => []);
        if (cancelled) return;
        setSessions(sessions);

        // 3. If sessions exist, select the first; otherwise create one
        if (sessions.length > 0) {
          setActiveSession(sessions[0]!.id);
        } else {
          const newSession = await createSession().catch(() => null);
          if (cancelled) return;
          if (newSession) {
            addSession(newSession);
            setActiveSession(newSession.id);
          }
        }

        setInitDone(true);
      } catch (err) {
        if (!cancelled) {
          setInitError(err instanceof Error ? err.message : 'Init failed');
          setInitDone(true); // Still show UI even if init partially fails
        }
      }
    }

    init();
    return () => { cancelled = true; };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  if (!initDone) {
    return (
      <div className="flex h-screen items-center justify-center bg-zinc-900 text-zinc-400">
        <p className="text-sm">Loading...</p>
      </div>
    );
  }

  if (initError && !activeSessionId) {
    return (
      <div className="flex h-screen flex-col items-center justify-center bg-zinc-900 text-zinc-400 gap-3">
        <p className="text-sm text-red-400">Failed to connect to server</p>
        <p className="text-xs text-zinc-500">{initError}</p>
        <button
          onClick={() => window.location.reload()}
          className="px-3 py-1.5 rounded bg-zinc-800 text-sm hover:bg-zinc-700 transition-colors"
        >
          Retry
        </button>
      </div>
    );
  }

  return <Layout />;
}
