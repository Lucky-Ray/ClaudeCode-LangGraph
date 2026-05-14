import { MessageSquarePlus, Settings } from 'lucide-react';
import { createSession, deleteSession, listSessions } from '../api/client';
import { useChatStore } from '../store';
import { SessionItem } from './SessionItem';

export function Sidebar() {
  const sessions = useChatStore((s) => s.sessions);
  const activeSessionId = useChatStore((s) => s.activeSessionId);
  const addSession = useChatStore((s) => s.addSession);
  const removeSession = useChatStore((s) => s.removeSession);
  const setActiveSession = useChatStore((s) => s.setActiveSession);
  const setShowSettings = useChatStore((s) => s.setShowSettings);

  const handleNewChat = async () => {
    try {
      const session = await createSession();
      addSession(session);
      setActiveSession(session.id);
    } catch (err) {
      console.error('Failed to create session:', err);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteSession(id);
      removeSession(id);
    } catch (err) {
      console.error('Failed to delete session:', err);
    }
  };

  const handleRefresh = async () => {
    try {
      const sessions = await listSessions();
      useChatStore.getState().setSessions(sessions);
    } catch (err) {
      console.error('Failed to refresh sessions:', err);
    }
  };

  return (
    <aside className="flex w-72 flex-col bg-zinc-900 border-r border-zinc-800">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-800">
        <h1 className="text-sm font-semibold text-zinc-300 tracking-wide">CC-LangGraph</h1>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setShowSettings(true)}
            className="p-1.5 rounded hover:bg-zinc-800 text-zinc-400 hover:text-accent-light transition-colors"
            title="Settings"
          >
            <Settings size={18} />
          </button>
          <button
            onClick={handleNewChat}
            className="p-1.5 rounded hover:bg-zinc-800 text-zinc-400 hover:text-accent-light transition-colors"
            title="New chat"
          >
            <MessageSquarePlus size={18} />
          </button>
        </div>
      </div>

      {/* Session list */}
      <nav className="flex-1 overflow-y-auto py-2">
        {sessions.length === 0 && (
          <p className="px-4 py-8 text-sm text-zinc-600 text-center">
            No sessions yet
          </p>
        )}
        {sessions.map((session) => (
          <SessionItem
            key={session.id}
            id={session.id}
            messageCount={session.message_count}
            isActive={session.id === activeSessionId}
            onSelect={() => setActiveSession(session.id)}
            onDelete={() => handleDelete(session.id)}
          />
        ))}
      </nav>

      {/* Footer */}
      <div className="px-4 py-2 border-t border-zinc-800">
        <button
          onClick={handleRefresh}
          className="w-full text-xs text-zinc-500 hover:text-zinc-300 transition-colors"
        >
          Refresh
        </button>
      </div>
    </aside>
  );
}
