/** SSE stream hook — starts and consumes agent query streams. */

import { useCallback } from 'react';
import {
  consumeSSEStream,
  getInterruptStatus,
  startQueryStream,
  startResumeStream,
} from '../api/client';
import { useChatStore } from '../store';

/**
 * Hook for SSE streaming. Uses useChatStore.getState() to avoid
 * subscribing the component to store changes (which causes re-renders).
 */
export function useSSEStream() {
  const startStream = useCallback(
    async (sessionId: string, message: string) => {
      const store = useChatStore.getState();
      store.setStreaming(true);
      store.setInterrupted(false, null);
      store.addUserMessage(message);
      // handleEvent now auto-creates assistant message slot internally

      let receivedTurnComplete = false;

      try {
        const response = await startQueryStream({
          session_id: sessionId,
          message,
        });

        await consumeSSEStream(response, (event) => {
          useChatStore.getState().handleEvent(event);
          if (event.type === 'turn_complete') {
            receivedTurnComplete = true;
          }
        });
      } catch (err) {
        useChatStore.getState().handleEvent({
          type: 'error_event',
          data: {
            message: err instanceof Error ? err.message : 'Stream error',
            is_recoverable: false,
          },
        });
      }

      if (!receivedTurnComplete) {
        useChatStore.getState().finalizeAssistantTurn();
        try {
          const status = await getInterruptStatus(sessionId);
          if (status.interrupted) {
            useChatStore.getState().setInterrupted(true, status.question);
          }
        } catch {
          // Ignore
        }
      }

      useChatStore.getState().setStreaming(false);
    },
    [],
  );

  const resumeStream = useCallback(
    async (sessionId: string, answer: string) => {
      const store = useChatStore.getState();
      store.setStreaming(true);
      store.setInterrupted(false, null);
      // handleEvent will create assistant slot on first event

      let receivedTurnComplete = false;

      try {
        const response = await startResumeStream({
          session_id: sessionId,
          answer,
        });

        await consumeSSEStream(response, (event) => {
          useChatStore.getState().handleEvent(event);
          if (event.type === 'turn_complete') {
            receivedTurnComplete = true;
          }
        });
      } catch (err) {
        useChatStore.getState().handleEvent({
          type: 'error_event',
          data: {
            message: err instanceof Error ? err.message : 'Resume error',
            is_recoverable: false,
          },
        });
      }

      if (!receivedTurnComplete) {
        useChatStore.getState().finalizeAssistantTurn();
        try {
          const status = await getInterruptStatus(sessionId);
          if (status.interrupted) {
            useChatStore.getState().setInterrupted(true, status.question);
          }
        } catch {
          // Ignore
        }
      }

      useChatStore.getState().setStreaming(false);
    },
    [],
  );

  return { startStream, resumeStream };
}
