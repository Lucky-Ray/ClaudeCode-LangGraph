import { useState, useRef, useEffect } from 'react';
import { Send } from 'lucide-react';

interface ChatInputProps {
  onSend: (message: string) => void;
  disabled: boolean;
}

export function ChatInput({ onSend, disabled }: ChatInputProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (el) {
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 200) + 'px';
    }
  }, [value]);

  const handleSubmit = () => {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue('');
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="border-t border-zinc-700 bg-zinc-800">
      <div className="max-w-3xl mx-auto px-6 py-3">
        <div className="flex items-end gap-3 bg-zinc-900 rounded-xl border border-zinc-700 focus-within:border-accent/50 transition-colors">
          <textarea
            ref={textareaRef}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            placeholder={disabled ? 'Agent is thinking...' : 'Send a message...'}
            rows={1}
            className="flex-1 bg-transparent resize-none px-4 py-3 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none"
          />
          <button
            onClick={handleSubmit}
            disabled={disabled || !value.trim()}
            className="p-2.5 mr-1 mb-0.5 rounded-lg bg-accent text-white disabled:opacity-30 disabled:cursor-not-allowed hover:bg-accent-light transition-colors"
          >
            <Send size={16} />
          </button>
        </div>
        <p className="mt-1.5 text-xs text-zinc-600 text-center">
          Enter to send, Shift+Enter for new line
        </p>
      </div>
    </div>
  );
}
