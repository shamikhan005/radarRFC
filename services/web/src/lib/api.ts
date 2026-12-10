import type {
  AgentHealth,
  ApprovalDecision,
  RecommendRequest,
  RecommendResponse,
  RecSysHealth,
  RecSysTelemetry,
  RunEvent,
  RunStateResponse,
  RunTraceResponse,
  StartRunRequest,
} from "./types";

export const AGENT_API_URL = (
  process.env.NEXT_PUBLIC_AGENT_API_URL || "http://127.0.0.1:8002"
).replace(/\/$/, "");
export const RECSYS_API_URL = (
  process.env.NEXT_PUBLIC_RECSYS_API_URL || "http://127.0.0.1:8001"
).replace(/\/$/, "");

function post(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

async function checkedFetch(
  url: string,
  options: RequestInit,
): Promise<Response> {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const message = await response.text();
    throw new Error(
      `HTTP ${response.status}: ${message || response.statusText}`,
    );
  }
  return response;
}

async function json<T>(url: string, options: RequestInit = {}): Promise<T> {
  return (await checkedFetch(url, options)).json();
}

const runUrl = (id: string) =>
  `${AGENT_API_URL}/v1/runs/${encodeURIComponent(id)}`;

export const fetchRunState = (id: string) => json<RunStateResponse>(runUrl(id));
export const submitDecision = (id: string, decision: ApprovalDecision) =>
  json<RunStateResponse>(runUrl(id) + "/decision", post(decision));
export const fetchRunTrace = (id: string, signal?: AbortSignal) =>
  json<RunTraceResponse>(runUrl(id) + "/trace", { signal });
export const fetchRecSysTelemetry = (signal?: AbortSignal) =>
  json<RecSysTelemetry>(RECSYS_API_URL + "/v1/telemetry", { signal });
export const refreshRanking = (request: RecommendRequest) =>
  json<RecommendResponse>(RECSYS_API_URL + "/v1/recommend", post(request));

export async function fetchServiceHealth(signal?: AbortSignal) {
  const [agent, recsys] = await Promise.all([
    json<AgentHealth>(AGENT_API_URL + "/v1/health", { signal }).catch(
      () => null,
    ),
    json<RecSysHealth>(RECSYS_API_URL + "/v1/health", { signal }).catch(
      () => null,
    ),
  ]);
  return { agent, recsys };
}

// The POST stream uses the SSE wire format. Both UTF-8 characters and frame
// boundaries can be split across reads, including between CR and LF.
export async function streamRun(
  request: StartRunRequest,
  onEvent: (event: RunEvent) => void,
  signal?: AbortSignal,
) {
  const response = await checkedFetch(AGENT_API_URL + "/v1/runs/stream", {
    ...post(request),
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    signal,
  });
  if (!response.body) throw new Error("The agent returned an empty stream.");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += value ?? "";
      let boundary: RegExpExecArray | null;
      while ((boundary = /\r?\n\r?\n/.exec(buffer))) {
        const lines = buffer.slice(0, boundary.index).split(/\r?\n/);
        buffer = buffer.slice(boundary.index + boundary[0].length);
        const event = lines
          .find((line) => line.startsWith("event:"))
          ?.slice(6)
          .trim();
        if (
          !event ||
          !["node_update", "interrupt", "complete", "error"].includes(event)
        )
          continue;
        const data = lines
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).replace(/^ /, ""))
          .join("\n");
        onEvent({ event, data: JSON.parse(data) } as RunEvent);
        if (event !== "node_update") return;
      }
      if (done)
        throw new Error(
          "The stream closed before the agent reported an outcome.",
        );
    }
  } finally {
    await reader.cancel();
    reader.releaseLock();
  }
}
