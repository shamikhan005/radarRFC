import { useState } from "react";
import type {
  CandidateItem,
  RecSysTelemetry,
  RunTraceResponse,
  SandboxReport,
} from "../lib/types";
import { Icon } from "./Icon";

function Empty({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="inspector-empty">
      <strong>{title}</strong>
      <p>{children}</p>
    </div>
  );
}

function Candidates({
  items,
  refreshed,
  scoreError,
}: {
  items: CandidateItem[];
  refreshed: CandidateItem[] | null;
  scoreError: string;
}) {
  const [original, setOriginal] = useState(false);
  const list = !original && refreshed ? refreshed : items;
  return (
    <>
      <div className="subhead">
        <h3>Ranked candidates</h3>
        <span className="count">{list.length}</span>
      </div>
      {refreshed && (
        <label className="inline-label">
          Ranking{" "}
          <select
            value={original ? "run" : "latest"}
            onChange={(e) => setOriginal(e.target.value === "run")}
          >
            <option value="latest">After feedback</option>
            <option value="run">Original run</option>
          </select>
        </label>
      )}
      {scoreError && (
        <p role="alert" className="error-text">
          {scoreError}
        </p>
      )}
      {!list.length && (
        <Empty title="No candidates yet">
          Ranked repositories and feature contributions appear after the RecSys
          query.
        </Empty>
      )}
      {list.map((item, i) => {
        const features = [...item.attributions]
          .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
          .slice(0, 5);
        const peak = Math.abs(features[0]?.contribution ?? 0) || 1;
        return (
          <article className="record" key={item.repo_full_name}>
            <div className="item-title">
              <span className="mono quiet">#{i + 1}</span>
              <strong>{item.repo_full_name}</strong>
              <span className="chip">{item.license ?? "Unknown license"}</span>
            </div>
            <dl className="metrics">
              {[
                ["RecSys", item.recsys_score],
                ["Bandit bonus", item.bandit_bonus],
                ["Final score", item.final_score],
              ].map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{Number(value).toFixed(4)}</dd>
                </div>
              ))}
            </dl>
            <h4>LightGBM contributions</h4>
            {features.length ? (
              features.map((f) => (
                <div className="attribution" key={f.feature}>
                  <span>{f.feature}</span>
                  <div className="bar-track">
                    <i
                      className={f.contribution < 0 ? "negative" : "positive"}
                      style={{
                        width: (Math.abs(f.contribution) / peak) * 100 + "%",
                      }}
                    />
                  </div>
                  <b>
                    {f.contribution >= 0 ? "+" : ""}
                    {f.contribution.toFixed(3)}
                  </b>
                </div>
              ))
            ) : (
              <p className="quiet">No attributions returned.</p>
            )}
          </article>
        );
      })}
    </>
  );
}

function Reports({ reports }: { reports: SandboxReport[] }) {
  return (
    <>
      <div className="subhead">
        <h3>Sandbox attempts</h3>
        <span className="count">{reports.length}</span>
      </div>
      {!reports.length && (
        <Empty title="No sandbox reports yet">
          Each completed container attempt appears here, including rejected
          candidates.
        </Empty>
      )}
      {reports.map((r, i) => (
        <article className="record" key={i}>
          <span className="eyebrow">Attempt {i + 1}</span>
          <h4>{r.repo_full_name}</h4>
          <dl className="metrics">
            {Object.entries({
              License: r.license_ok ? "Allowed" : "Blocked",
              "Dependency conflict": r.dependency_conflict ? "Yes" : "No",
              "Smoke test": r.smoke_test_passed ? "Passed" : "Failed",
              "Import time":
                r.import_time_ms == null
                  ? "—"
                  : r.import_time_ms.toFixed(2) + " ms",
              "Peak memory":
                r.peak_memory_mb == null
                  ? "—"
                  : r.peak_memory_mb.toFixed(2) + " MB",
              "Exit code": r.exit_code,
            }).map(([key, value]) => (
              <div key={key}>
                <dt>{key}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <details>
            <summary>Container logs</summary>
            <pre>{r.raw_logs || "No container output."}</pre>
          </details>
          <details>
            <summary>Conflict log</summary>
            <pre>{r.conflict_log || "No conflict log."}</pre>
          </details>
        </article>
      ))}
    </>
  );
}

function Telemetry({
  telemetry,
  trace,
  traceError,
  telemetryError,
}: {
  telemetry: RecSysTelemetry | null;
  trace: RunTraceResponse | null;
  traceError: boolean;
  telemetryError: boolean;
}) {
  return (
    <>
      <h3>Execution spans</h3>
      {traceError ? (
        <p className="quiet">Run trace unavailable.</p>
      ) : trace?.spans.length ? (
        trace.spans.map((s, i) => (
          <div className="log-entry" key={i}>
            <div>
              <b>{s.node}</b>
              <code>{s.duration_ms.toFixed(1)} ms</code>
            </div>
            <p>{s.summary}</p>
          </div>
        ))
      ) : (
        <p className="quiet">No execution spans yet.</p>
      )}
      <h3 className="section-title">Champion vs. Challenger</h3>
      {telemetryError ? (
        <p className="quiet">RecSys telemetry unavailable.</p>
      ) : !telemetry ? (
        <p className="quiet">Connecting to RecSys…</p>
      ) : telemetry.recent_shadow_logs.length ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Models</th>
                <th>Kendall τ</th>
                <th>Top-5 overlap</th>
                <th>Champion ms</th>
                <th>Challenger ms</th>
              </tr>
            </thead>
            <tbody>
              {telemetry.recent_shadow_logs.map((s) => (
                <tr key={s.request_id}>
                  <td>
                    {s.champion_version} / {s.challenger_version}
                  </td>
                  <td>{s.kendall_tau.toFixed(3)}</td>
                  <td>{(s.top5_overlap * 100).toFixed(0)}%</td>
                  <td>{s.champion_ms.toFixed(1)}</td>
                  <td>{s.challenger_ms.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="quiet">
          {telemetry.challenger_version
            ? "No shadow scores yet."
            : "No challenger configured."}
        </p>
      )}
      <h3 className="section-title">Recent feedback</h3>
      {telemetry?.recent_feedback.length ? (
        telemetry.recent_feedback.map((f, i) => (
          <div className="log-entry" key={i}>
            <div>
              <b>{f.action}</b>
              <code>reward {f.reward}</code>
            </div>
            <p>
              {f.repo_full_name} · {f.user_id}
            </p>
            {f.reason && <p>{f.reason}</p>}
            <time>{f.created_at}</time>
          </div>
        ))
      ) : (
        <p className="quiet">
          {telemetryError
            ? "Feedback unavailable."
            : "No feedback received yet."}
        </p>
      )}
    </>
  );
}

const tabs = [
  ["layers", "RecSys", "RecSys & Bandit"],
  ["box", "Sandbox", "Docker Sandbox"],
  ["pulse", "Telemetry", "Telemetry & Trace"],
] as const;
type InspectorProps = {
  items: CandidateItem[];
  refreshed: CandidateItem[] | null;
  scoreError: string;
  reports: SandboxReport[];
  telemetry: RecSysTelemetry | null;
  trace: RunTraceResponse | null;
  traceError: boolean;
  telemetryError: boolean;
  close: () => void;
};

export function Inspector(props: InspectorProps) {
  const [tab, setTab] = useState(0);
  return (
    <aside id="inspector" className="inspector panel">
      <div className="inspector-head">
        <div className="eyebrow">Under the hood</div>
        <div className="flex items-center justify-between">
          <h2>Inspector</h2>
          <button
            className="icon-button"
            aria-label="Close inspector"
            onClick={props.close}
          >
            <Icon name="close" />
          </button>
        </div>
      </div>
      <nav className="tabs" aria-label="Inspector views">
        {tabs.map(([icon, label, full], i) => (
          <button
            key={label}
            aria-pressed={i === tab}
            title={full}
            onClick={() => setTab(i)}
          >
            <Icon name={icon} />
            {label}
          </button>
        ))}
      </nav>
      <div className="inspector-body">
        <div className="eyebrow tab-title">{tabs[tab][2]}</div>
        {tab === 0 ? (
          <Candidates {...props} />
        ) : tab === 1 ? (
          <Reports reports={props.reports} />
        ) : (
          <Telemetry {...props} />
        )}
      </div>
    </aside>
  );
}
