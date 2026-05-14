import type { Usage } from '../api/types';

interface UsageBadgeProps {
  usage: Usage;
}

export function UsageBadge({ usage }: UsageBadgeProps) {
  const cached = usage.cache_read_input_tokens;

  return (
    <span className="inline-flex items-center gap-1 text-[10px] text-zinc-500 font-mono">
      <span>{usage.input_tokens}in</span>
      <span className="text-zinc-600">/</span>
      <span>{usage.output_tokens}out</span>
      {cached > 0 && (
        <>
          <span className="text-zinc-600">/</span>
          <span className="text-green-600">{cached}cached</span>
        </>
      )}
    </span>
  );
}
