import { useState } from 'react';
import { HelpCircle, Send } from 'lucide-react';

interface InterruptPromptProps {
  question: string;
  onAnswer: (answer: string) => void;
}

export function InterruptPrompt({ question, onAnswer }: InterruptPromptProps) {
  const [answer, setAnswer] = useState('');

  const handleSubmit = () => {
    const trimmed = answer.trim();
    if (!trimmed) return;
    onAnswer(trimmed);
    setAnswer('');
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="mx-6 mb-3 rounded-lg border border-accent/30 bg-accent/5 p-4">
      <div className="flex items-start gap-2 mb-3">
        <HelpCircle size={16} className="text-accent mt-0.5 shrink-0" />
        <p className="text-sm text-zinc-200">{question}</p>
      </div>
      <div className="flex items-center gap-2">
        <input
          type="text"
          value={answer}
          onChange={(e) => setAnswer(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Type your answer..."
          className="flex-1 bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-accent/50"
          autoFocus
        />
        <button
          onClick={handleSubmit}
          disabled={!answer.trim()}
          className="p-2 rounded-lg bg-accent text-white disabled:opacity-30 hover:bg-accent-light transition-colors"
        >
          <Send size={14} />
        </button>
      </div>
    </div>
  );
}
