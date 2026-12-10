export interface TargetRepoProfile {
  repo_url: string;
  python_version: string;
  dependencies: string[];
  allowed_licenses: string[];
}

export interface FeatureAttribution {
  feature: string;
  contribution: number;
}

export interface CandidateItem {
  repo_full_name: string;
  package_name: string;
  license: string | null;
  description: string;
  recsys_score: number;
  bandit_bonus: number;
  final_score: number;
  attributions: FeatureAttribution[];
  source_url: string;
}

export interface RecommendRequest {
  prompt: string;
  repo_profile: TargetRepoProfile;
  user_id?: string;
  top_k?: number;
}

export interface RecommendResponse {
  request_id: string;
  model_version: string;
  candidates: CandidateItem[];
}

export interface SandboxReport {
  repo_full_name: string;
  package_name: string;
  license_ok: boolean;
  dependency_conflict: boolean;
  conflict_log: string | null;
  import_time_ms: number | null;
  peak_memory_mb: number | null;
  smoke_test_passed: boolean;
  exit_code: number;
  raw_logs: string;
}

export interface ApprovalDecision {
  action: "approve" | "revise" | "reject";
  feedback?: string;
}

export interface FeedbackEvent {
  request_id: string;
  repo_full_name: string;
  user_id: string;
  action: ApprovalDecision["action"] | "sandbox_fail";
  reward: number;
  reason: string;
  created_at: string;
}

export interface StartRunRequest {
  prompt: string;
  target_repo_url: string;
  user_id?: string;
  max_attempts?: number;
}

export interface RunStateResponse {
  run_id: string;
  status: "interrupted" | "completed" | "failed";
  approval_status: string;
  active_candidate_idx: number;
  attempts: number;
  ranked_candidates: CandidateItem[];
  sandbox_reports: SandboxReport[];
  rfc_markdown: string | null;
  github_issue_url: string | null;
  interrupt_payload: Record<string, unknown> | null;
}

export interface NodeSpan {
  node: string;
  started_at: string;
  duration_ms: number;
  summary: string;
}

export interface RunTraceResponse {
  run_id: string;
  spans: NodeSpan[];
}

export interface AgentHealth {
  status: string;
  checkpointer: string;
}

interface ModelStats {
  champion_version: string;
  challenger_version: string | null;
  bandit_updates: number;
}

export interface RecSysHealth extends ModelStats {
  status: string;
}

export interface ShadowLog {
  request_id: string;
  champion_version: string;
  challenger_version: string;
  kendall_tau: number;
  top5_overlap: number;
  champion_ms: number;
  challenger_ms: number;
  created_at: string;
}

export interface RecSysTelemetry extends ModelStats {
  recent_shadow_logs: ShadowLog[];
  recent_feedback: FeedbackEvent[];
  counts: {
    served_candidates: number;
    feedback_events: number;
    shadow_logs: number;
  };
}

export type NodeUpdate = Partial<
  Omit<
    RunStateResponse,
    "sandbox_reports" | "run_id" | "status" | "interrupt_payload"
  >
> & {
  repo_profile?: TargetRepoProfile | null;
  recsys_request_id?: string | null;
  revision_feedback?: string | null;
  max_attempts?: number;
  sandbox_reports?: SandboxReport[] | { value: SandboxReport[] };
};

export type RunEvent =
  | {
      event: "node_update";
      data: { run_id: string; node: string; update: NodeUpdate | null };
    }
  | { event: "interrupt" | "complete"; data: RunStateResponse }
  | { event: "error"; data: RunStateResponse & { error: string } };
