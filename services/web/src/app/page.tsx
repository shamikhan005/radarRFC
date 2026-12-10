"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
} from "react";
import { Draft } from "../components/Draft";
import { Icon } from "../components/Icon";
import { Inspector } from "../components/Inspector";
import { ServiceBar } from "../components/ServiceBar";
import {
  fetchRecSysTelemetry,
  fetchRunState,
  fetchRunTrace,
  fetchServiceHealth,
  refreshRanking,
  streamRun,
  submitDecision,
} from "../lib/api";
import {
  applyEvent,
  beginDecision,
  idle,
  steps,
  stepStatus,
  type Pipeline,
} from "../lib/pipeline";
import type {
  ApprovalDecision,
  CandidateItem,
  RecommendRequest,
  RecSysTelemetry,
  RunStateResponse,
  RunTraceResponse,
} from "../lib/types";

const presets = [
  "Quantized inference library for FastAPI",
  "Lightweight Python utility for local repo",
];
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const statuses = {
  idle: "Idle",
  running: "Running",
  interrupted: "Awaiting approval",
  completed: "Completed",
  failed: "Failed",
  disconnected: "Connection lost",
};

export default function Workspace() {
  const [open, setOpen] = useState(true);
  const [prompt, setPrompt] = useState("");
  const [repo, setRepo] = useState(".");
  const [attempts, setAttempts] = useState(3);
  const [run, setRun] = useState<Pipeline>(idle);
  const [busy, setBusy] = useState(false);
  const locked = useRef(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState<Awaited<
    ReturnType<typeof fetchServiceHealth>
  > | null>(null);
  const [telemetry, setTelemetry] = useState<RecSysTelemetry | null>(null);
  const [telemetryError, setTelemetryError] = useState(false);
  const [trace, setTrace] = useState<RunTraceResponse | null>(null);
  const [traceError, setTraceError] = useState(false);
  const [refreshed, setRefreshed] = useState<CandidateItem[] | null>(null);
  const [scoreError, setScoreError] = useState("");
  const request = useRef<RecommendRequest | null>(null);
  const serviceCheck = useRef<AbortController | null>(null);
  const stream = useRef<AbortController | null>(null);
  const [traceVersion, setTraceVersion] = useState(0);

  const refreshServices = useCallback(() => {
    serviceCheck.current?.abort();
    const controller = new AbortController();
    serviceCheck.current = controller;
    const signal = AbortSignal.any([
      controller.signal,
      AbortSignal.timeout(8000),
    ]);
    void fetchServiceHealth(signal).then((result) => {
      if (!controller.signal.aborted) setHealth(result);
    });
    void fetchRecSysTelemetry(signal)
      .then((result) => {
        if (!controller.signal.aborted) {
          setTelemetry(result);
          setTelemetryError(false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setTelemetry(null);
          setTelemetryError(true);
        }
      });
  }, []);

  useEffect(() => {
    setOpen(window.matchMedia("(min-width: 900px)").matches);
    refreshServices();
    const timer = window.setInterval(refreshServices, 15000);
    return () => {
      clearInterval(timer);
      serviceCheck.current?.abort();
      stream.current?.abort();
    };
  }, [refreshServices]);

  useEffect(() => {
    if (!run.id) return;
    const controller = new AbortController();
    void fetchRunTrace(run.id, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) {
          setTrace(result);
          setTraceError(false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setTraceError(true);
      });
    return () => controller.abort();
  }, [run.id, run.current, run.status, traceVersion]);

  function lock() {
    if (locked.current) return false;
    locked.current = true;
    setBusy(true);
    setError("");
    return true;
  }
  function unlock() {
    locked.current = false;
    setBusy(false);
  }

  async function rescore() {
    refreshServices();
    if (!request.current) return;
    try {
      setRefreshed((await refreshRanking(request.current)).candidates);
    } catch (e) {
      setScoreError("Post-feedback ranking unavailable. " + message(e));
    }
    refreshServices();
  }

  async function launch(e: FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || !repo.trim() || !lock()) return;
    const controller = new AbortController();
    stream.current = controller;
    setRun({ ...idle, status: "running", current: steps[0][0] });
    setTrace(null);
    setTraceError(false);
    setRefreshed(null);
    setScoreError("");
    request.current = null;
    try {
      let sandboxFeedback = false;
      await streamRun(
        {
          prompt: prompt.trim(),
          target_repo_url: repo.trim(),
          max_attempts: attempts,
        },
        (frame) => {
          setRun((prev) => applyEvent(prev, frame));
          if (
            frame.event === "node_update" &&
            frame.data.update?.repo_profile
          ) {
            request.current = {
              prompt: prompt.trim(),
              repo_profile: frame.data.update.repo_profile,
            };
          } else if (frame.event === "error") {
            setError(frame.data.error);
          } else if (frame.event === "complete") {
            sandboxFeedback = frame.data.sandbox_reports.some(
              (r) =>
                !r.license_ok || r.dependency_conflict || !r.smoke_test_passed,
            );
          }
        },
        controller.signal,
      );
      if (sandboxFeedback) await rescore();
    } catch (e) {
      if (!controller.signal.aborted) {
        setError("Agent stream unavailable. " + message(e));
        setRun((prev) => ({ ...prev, status: "disconnected" }));
      }
    } finally {
      unlock();
      refreshServices();
    }
  }

  function finish(result: RunStateResponse) {
    setRun((prev) =>
      applyEvent(prev, {
        event: result.status === "interrupted" ? "interrupt" : "complete",
        data: result,
      }),
    );
    setTraceVersion((v) => v + 1);
  }

  async function reconnect() {
    if (!run.id || !lock()) return;
    try {
      const result = await fetchRunState(run.id);
      finish(result);
      if (result.status === "completed") await rescore();
    } catch (e) {
      setError("Could not recover run. " + message(e));
    } finally {
      unlock();
      refreshServices();
    }
  }

  async function decide(decision: ApprovalDecision) {
    if (!run.id || !lock()) return false;
    setRun(beginDecision(run, decision.action));
    try {
      const result = await submitDecision(run.id, decision);
      finish(result);
      if (result.status === "completed") await rescore();
      return true;
    } catch (e) {
      setError("Decision response unavailable. " + message(e));
      // A disconnected POST may already have committed. Read the checkpoint before retrying.
      try {
        const result = await fetchRunState(run.id);
        finish(result);
        if (result.status === "completed") await rescore();
      } catch {
        setRun((prev) => ({ ...prev, status: "disconnected" }));
      }
      return false;
    } finally {
      unlock();
      refreshServices();
    }
  }

  return (
    <>
      <ServiceBar
        health={health}
        open={open}
        toggle={() => setOpen((o) => !o)}
      />
      <main className="workspace">
        <header className="workspace-header">
          <div className="page-heading">
            <h1>Run workspace</h1>
            <span className={"run-badge " + run.status} role="status">
              <i className="dot" />
              {statuses[run.status]}
            </span>
          </div>
          <dl className="run-summary">
            <div>
              <dt>Candidates</dt>
              <dd>{run.candidates.length}</dd>
            </div>
            <div>
              <dt>Sandbox attempts</dt>
              <dd>{run.reports.length}</dd>
            </div>
          </dl>
        </header>
        <div className={"workspace-grid" + (open ? " with-inspector" : "")}>
          <div className="main-pane">
            <section className="panel">
              <div className="panel-title">
                <Icon name="launch" />
                <h2>Run launcher</h2>
              </div>
              <form onSubmit={launch} className="launch-form">
                <label htmlFor="prompt">Recommendation prompt</label>
                <textarea
                  id="prompt"
                  required
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder="Describe the library or capability you need…"
                  rows={3}
                />
                <div
                  className="presets"
                  role="group"
                  aria-label="Preset prompts"
                >
                  <span>Presets</span>
                  {presets.map((p) => (
                    <button
                      type="button"
                      key={p}
                      aria-pressed={prompt === p}
                      onClick={() => setPrompt(p)}
                    >
                      <Icon name="preset" size={12} />
                      {p}
                    </button>
                  ))}
                </div>
                <div className="form-row">
                  <label>
                    Target repository
                    <input
                      value={repo}
                      onChange={(e) => setRepo(e.target.value)}
                      required
                      placeholder="GitHub URL or local path"
                    />
                  </label>
                  <label>
                    Max attempts
                    <select
                      value={attempts}
                      onChange={(e) => setAttempts(Number(e.target.value))}
                    >
                      {[1, 2, 3].map((n) => (
                        <option key={n}>{n}</option>
                      ))}
                    </select>
                  </label>
                  <button
                    className="primary run-button"
                    disabled={
                      busy ||
                      run.status === "interrupted" ||
                      !prompt.trim() ||
                      !repo.trim()
                    }
                  >
                    <Icon name="play" size={13} />
                    Run pipeline
                  </button>
                </div>
              </form>
            </section>
            {error && (
              <div className="error-box" role="alert">
                {error}{" "}
                {run.status === "disconnected" && run.id && (
                  <button onClick={reconnect} disabled={busy}>
                    Recover run
                  </button>
                )}
              </div>
            )}
            <section className="panel">
              <div className="panel-title">
                <Icon name="flow" />
                <h2>Live pipeline</h2>
                <span className="count ml-auto">{steps.length} nodes</span>
              </div>
              <ol className="stepper">
                {steps.map(([node, label], index) => {
                  const status = stepStatus(run, node);
                  return (
                    <li
                      key={node}
                      data-state={status}
                      title={node + " · " + status}
                    >
                      <span className="step-indicator">
                        {status === "Passed" ? (
                          <Icon name="check" size={13} />
                        ) : (
                          String(index + 1).padStart(2, "0")
                        )}
                      </span>
                      <strong>{label}</strong>
                      <small>{status}</small>
                    </li>
                  );
                })}
              </ol>
              {run.id && (
                <div className="pipeline-footer">
                  <span className="mono">RUN ID</span>
                  <code>{run.id}</code>
                </div>
              )}
            </section>
            <Draft
              key={run.id ?? "idle"}
              run={run}
              busy={busy}
              decide={decide}
            />
          </div>
          {open && (
            <Inspector
              items={run.candidates}
              refreshed={refreshed}
              scoreError={scoreError}
              reports={run.reports}
              telemetry={telemetry}
              telemetryError={telemetryError}
              trace={trace}
              traceError={traceError}
              close={() => setOpen(false)}
            />
          )}
        </div>
      </main>
    </>
  );
}
