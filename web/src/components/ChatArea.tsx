import { useChatStore } from '../store';
import { useSSEStream } from '../hooks/useSSEStream';
import { MessageList } from './MessageList';
import { ChatInput } from './ChatInput';
import { InterruptPrompt } from './InterruptPrompt';

export function ChatArea() {
  const activeSessionId = useChatStore((s) => s.activeSessionId);
  const streaming = useChatStore((s) => s.streaming);
  const interrupted = useChatStore((s) => s.interrupted);
  const interruptQuestion = useChatStore((s) => s.interruptQuestion);
  const config = useChatStore((s) => s.config);
  const { startStream, resumeStream } = useSSEStream();

  const handleSend = (message: string) => {
    if (!activeSessionId || streaming) return;
    startStream(activeSessionId, message);
  };

  const handleResume = (answer: string) => {
    if (!activeSessionId || streaming) return;
    resumeStream(activeSessionId, answer);
  };

  if (!activeSessionId) {
    return (
      <div className="flex-1 flex items-center justify-center text-zinc-600">
        <p>Select or create a session to begin</p>
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col bg-zinc-800">
      {/* Header */}
      <div className="flex items-center justify-between px-6 py-3 border-b border-zinc-700">
        <h2 className="text-sm font-medium text-zinc-400">Session: {activeSessionId}</h2>
        {config && (
          <span className="text-xs text-zinc-500 font-mono">{config.model}</span>
        )}
      </div>

      {/* Messages */}
      <MessageList />

      {/* Interrupt prompt (human-in-the-loop) */}
      {interrupted && interruptQuestion && (
        <InterruptPrompt question={interruptQuestion} onAnswer={handleResume} />
      )}

      {/* Input */}
      <ChatInput onSend={handleSend} disabled={streaming || interrupted} />
    </div>
  );
}
