import { ChevronRight, Loader2 } from 'lucide-react';
import { useState } from 'react';
import type { ToolEntry } from '../api/types';

interface ToolBlockProps {
  tool: ToolEntry;
}

function inputPreview(toolName: string, input: Record<string, unknown>): string {
  // Show the most relevant field depending on tool type
  const fields: Record<string, string[]> = {
    Bash: ['command'],
    FileRead: ['file_path'],
    FileEdit: ['file_path'],
    FileWrite: ['file_path'],
    Glob: ['pattern'],
    Grep: ['pattern'],
    WebFetch: ['url'],
    TaskCreate: ['subject'],
    TaskGet: ['taskId'],
    TaskList: [],
    TaskUpdate: ['taskId'],
    AskUser: ['question'],
    Agent: ['description'],
  };
  const previewFields = fields[toolName] ?? Object.keys(input).slice(0, 1);
  const parts = previewFields
    .filter((k) => input[k] !== undefined)
    .map((k) => `${k}=${String(input[k]).slice(0, 60)}`);
  return parts.length > 0 ? parts.join(', ') : JSON.stringify(input).slice(0, 80);
}

export function ToolBlock({ tool }: ToolBlockProps) {
  const [expanded, setExpanded] = useState(false);

  return (
    <details
      open={expanded || tool.isError}
      onToggle={(e) => setExpanded((e.target as HTMLDetailsElement).open)}
      className={`rounded-lg border border-zinc-700/50 overflow-hidden ${
        tool.isError ? 'tool-block-error' : ''
      }`}
    >
      <summary className="tool-block-header cursor-pointer select-none list-none">
        <ChevronRight
          size={14}
          className={`transition-transform ${expanded ? 'rotate-90' : ''}`}
        />
        <span className="text-accent-light font-semibold">{tool.toolName}</span>
        <span className="text-zinc-500 truncate">
          {inputPreview(tool.toolName, tool.input)}
        </span>
        {tool.loading && (
          <Loader2 size={14} className="animate-spin text-zinc-500 ml-auto" />
        )}
      </summary>

      {/* Input JSON */}
      {expanded && (
        <div className="px-3 py-1.5 text-xs text-zinc-500 border-b border-zinc-700/30">
          <pre className="whitespace-pre-wrap break-all">
            {JSON.stringify(tool.input, null, 2)}
          </pre>
        </div>
      )}

      {/* Result */}
      {tool.result && (
        <div
          className={`tool-block-body ${
            tool.isError ? 'text-red-400' : 'text-zinc-300'
          }`}
        >
          {tool.result.length > 2000 ? tool.result.slice(0, 2000) + '...' : tool.result}
        </div>
      )}
    </details>
  );
}
