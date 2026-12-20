import type {
  AnalyticsResult,
  ArtifactItem,
  InterruptPayload,
  RagResult,
  ReflectionInfo,
  StructuredResult,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export type SSEEvent =
  | { event: "run_started"; data: { thread_id: string; user_id: string } }
  | {
      event: "node_update";
      data: {
        node: string;
        elapsed_ms: number;
        thread_id: string;
        route?: string;
        target_tickers?: string[];
        needs_structured?: boolean;
        needs_rag?: boolean;
        needs_analytics?: boolean;
        reflection?: ReflectionInfo;
      };
    }
  | {
      event: "interrupt";
      data: { thread_id: string; interrupt: InterruptPayload };
    }
  | {
      event: "completed";
      data: {
        thread_id: string;
        total_ms: number;
        route?: string | null;
        target_tickers: string[];
        final_answer: string;
        structured_result?: StructuredResult | null;
        rag_result?: RagResult | null;
        analytics_result?: AnalyticsResult | null;
        artifacts: ArtifactItem[];
        reflection?: ReflectionInfo | null;
        reflection_retry_count: number;
        conversation_summary?: string | null;
      };
    }
  | { event: "error"; data: { thread_id?: string; detail: string } };

async function consumeSSE(
  response: Response,
  onEvent: (ev: SSEEvent) => void
): Promise<void> {
  if (!response.ok || !response.body) {
    const errText = await response.text();
    throw new Error(errText || `HTTP ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      let evName = "";
      let dataStr = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          evName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr += line.slice(5).trim();
        }
      }
      if (evName && dataStr) {
        onEvent({ event: evName, data: JSON.parse(dataStr) } as SSEEvent);
      }
    }
  }
}

export async function streamChat(
  body: {
    query: string;
    thread_id?: string;
    user_id: string;
    source?: string;
    confirm_sql: boolean;
    review_results: boolean;
    reflect: boolean;
    summarize: boolean;
    model_overrides?: Record<string, string>;
  },
  onEvent: (ev: SSEEvent) => void
): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  await consumeSSE(resp, onEvent);
}

export async function resumeChat(
  threadId: string,
  resume: unknown,
  onEvent: (ev: SSEEvent) => void
): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/chat/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ thread_id: threadId, resume }),
  });
  await consumeSSE(resp, onEvent);
}
