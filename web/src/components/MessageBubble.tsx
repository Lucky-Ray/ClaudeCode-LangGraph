import type { ChatMessage } from '../api/types';
import { AssistantMessage } from './AssistantMessage';
import { MarkdownRenderer } from './MarkdownRenderer';

interface MessageBubbleProps {
  message: ChatMessage;
}

export function MessageBubble({ message }: MessageBubbleProps) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] bg-zinc-700 rounded-2xl px-4 py-2.5">
          <MarkdownRenderer content={message.text} />
        </div>
      </div>
    );
  }

  if (message.role === 'assistant') {
    return (
      <div className="flex justify-start">
        <div className="max-w-[85%]">
          <AssistantMessage message={message} />
        </div>
      </div>
    );
  }

  // System messages
  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] bg-zinc-800/50 border border-zinc-700 rounded-lg px-4 py-2 text-sm text-zinc-400">
        {message.text}
      </div>
    </div>
  );
}
