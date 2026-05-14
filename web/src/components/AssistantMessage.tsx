import type { ChatMessage } from '../api/types';
import { MarkdownRenderer } from './MarkdownRenderer';
import { ThinkingBlock } from './ThinkingBlock';
import { ToolBlock } from './ToolBlock';
import { CompactBanner } from './CompactBanner';
import { ErrorBanner } from './ErrorBanner';
import { UsageBadge } from './UsageBadge';

interface AssistantMessageProps {
  message: ChatMessage;
}

export function AssistantMessage({ message }: AssistantMessageProps) {
  return (
    <div className="space-y-2">
      {/* Thinking block */}
      {message.thinking && <ThinkingBlock text={message.thinking} />}

      {/* Main text content */}
      {message.text && <MarkdownRenderer content={message.text} />}

      {/* Tool executions */}
      {message.tools.map((tool, i) => (
        <ToolBlock key={`${tool.toolId}-${i}`} tool={tool} />
      ))}

      {/* Compact notification */}
      {message.compactPreview && <CompactBanner preview={message.compactPreview} />}

      {/* Error */}
      {message.error && <ErrorBanner message={message.error} isRecoverable={message.isRecoverableError} />}

      {/* Usage badge */}
      {message.usage && <UsageBadge usage={message.usage} />}
    </div>
  );
}
