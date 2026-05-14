import { Trash2 } from 'lucide-react';

interface SessionItemProps {
  id: string;
  messageCount: number;
  isActive: boolean;
  onSelect: () => void;
  onDelete: () => void;
}

export function SessionItem({ id, messageCount, isActive, onSelect, onDelete }: SessionItemProps) {
  return (
    <div
      onClick={onSelect}
      className={`group flex items-center justify-between px-4 py-2 cursor-pointer transition-colors ${
        isActive
          ? 'bg-zinc-800 text-accent-light'
          : 'text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-200'
      }`}
    >
      <div className="flex-1 min-w-0">
        <p className="text-sm truncate">{id}</p>
        <p className="text-xs text-zinc-500">{messageCount} messages</p>
      </div>
      <button
        onClick={(e) => {
          e.stopPropagation();
          onDelete();
        }}
        className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-zinc-700 text-zinc-500 hover:text-red-400 transition-all"
        title="Delete session"
      >
        <Trash2 size={14} />
      </button>
    </div>
  );
}
