import type {
  ApprovalDecision,
  CandidateItem,
  NodeUpdate,
  RunEvent,
  RunStateResponse,
  SandboxReport,
} from "./types";

export const steps = [
  ["profile_target_repo", "Profile repo"],
  ["query_recsys", "Query RecSys"],
  ["sandbox_validate", "Sandbox"],
  ["critic_router", "Critic router"],
  ["draft_rfc", "Draft RFC"],
  ["approval_gate", "Approval"],
  ["execute_github_rfc", "Publish"],
] as const;

export type Pipeline = {
  id: string | null;
  status: "idle" | "running" | "disconnected" | RunStateResponse["status"];
  approval: string;
  current: string | null;
  visits: Record<string, number>;
  candidates: CandidateItem[];
  reports: SandboxReport[];
  markdown: string | null;
  issue: string | null;
};

export const idle: Pipeline = {
  id: null,
  status: "idle",
  approval: "",
  current: null,
  visits: {},
  candidates: [],
  reports: [],
  markdown: null,
  issue: null,
};

export function beginDecision(
  state: Pipeline,
  action: ApprovalDecision["action"],
): Pipeline {
  const next = {
    approve: "execute_github_rfc",
    revise: "draft_rfc",
    reject: "record_rejection",
  };
  return {
    ...state,
    status: "running",
    current: next[action],
    visits: {
      ...state.visits,
      approval_gate: (state.visits.approval_gate || 0) + 1,
    },
  };
}

function afterNode(node: string, update: NodeUpdate) {
  if (update.approval_status === "failed") return node;
  if (node === "critic_router" && update.active_candidate_idx !== undefined)
    return "sandbox_validate";
  const index = steps.findIndex(([key]) => key === node);
  return index >= 0 ? (steps[index + 1]?.[0] ?? null) : null;
}

export function applyEvent(state: Pipeline, frame: RunEvent): Pipeline {
  if (frame.event === "node_update") {
    const { run_id, node } = frame.data;
    const update = frame.data.update ?? {};
    const batch = update.sandbox_reports;
    const reports = Array.isArray(batch)
      ? [...state.reports, ...batch]
      : (batch?.value ?? state.reports);
    return {
      ...state,
      id: run_id,
      status: "running",
      current: afterNode(node, update),
      visits: { ...state.visits, [node]: (state.visits[node] || 0) + 1 },
      candidates: update.ranked_candidates ?? state.candidates,
      reports,
      markdown: update.rfc_markdown ?? state.markdown,
    };
  }
  const result = frame.data;
  const visits = { ...state.visits };
  // Decisions return a snapshot rather than replaying the resumed nodes as SSE.
  if (result.status === "interrupted" && state.current === "draft_rfc")
    visits.draft_rfc = (visits.draft_rfc || 0) + 1;
  if (result.github_issue_url) visits.execute_github_rfc = 1;
  return {
    id: result.run_id,
    status: result.status,
    approval: result.approval_status,
    visits,
    current:
      result.status === "interrupted"
        ? "approval_gate"
        : result.status === "failed"
          ? state.current
          : null,
    candidates: result.ranked_candidates,
    reports: result.sandbox_reports,
    markdown: result.rfc_markdown,
    issue: result.github_issue_url,
  };
}

export function stepStatus(state: Pipeline, node: string) {
  const count = state.visits[node] ?? 0;
  if (node === state.current) {
    if (state.status === "failed") return "Failed";
    if (state.status === "interrupted") return "Paused";
    if (state.status === "disconnected") return "Unknown";
    return count ? "Retrying" : "Active";
  }
  if (count > 1) return "Retried";
  return count ? "Passed" : "Pending";
}
