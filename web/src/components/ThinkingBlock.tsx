import { Brain } from 'lucide-react';

interface ThinkingBlockProps {
  text: string;
}

export function ThinkingBlock({ text }: ThinkingBlockProps) {
  return (
    <details className="rounded-lg border border-zinc-700/30 bg-zinc-800/30 overflow-hidden">
      <summary className="flex items-center gap-2 px-3 py-1.5 text-xs text-zinc-500 cursor-pointer select-none list-none">
        <Brain size={12} />
        <span className="italic">Thinking</span>
      </summary>
      <div className="px-3 py-2 text-xs text-zinc-500 italic whitespace-pre-wrap break-words">
        {text}
      </div>
    </details>
  );
}
