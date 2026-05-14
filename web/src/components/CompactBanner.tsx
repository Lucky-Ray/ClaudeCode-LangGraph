import { Minimize2 } from 'lucide-react';

interface CompactBannerProps {
  preview: string;
}

export function CompactBanner({ preview }: CompactBannerProps) {
  return (
    <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-yellow-500/10 border border-yellow-500/20 text-yellow-500/80 text-xs">
      <Minimize2 size={14} className="mt-0.5 shrink-0" />
      <span>Context compacted: {preview}</span>
    </div>
  );
}
