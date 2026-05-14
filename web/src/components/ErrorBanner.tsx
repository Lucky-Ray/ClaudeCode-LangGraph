import { AlertCircle } from 'lucide-react';

interface ErrorBannerProps {
  message: string;
  isRecoverable: boolean;
}

export function ErrorBanner({ message, isRecoverable }: ErrorBannerProps) {
  return (
    <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-xs">
      <AlertCircle size={14} className="mt-0.5 shrink-0" />
      <div>
        <p>{message}</p>
        {isRecoverable && (
          <p className="mt-1 text-red-400/60">This error is recoverable. You may try again.</p>
        )}
      </div>
    </div>
  );
}
