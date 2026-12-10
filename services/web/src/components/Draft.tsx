import MarkdownIt from "markdown-it";
import { useMemo, useState } from "react";
import type { ApprovalDecision } from "../lib/types";
import type { Pipeline } from "../lib/pipeline";
import { Icon } from "./Icon";

const markdown = new MarkdownIt({ html: false });
export function Draft({
  run,
  busy,
  decide,
}: {
  run: Pipeline;
  busy: boolean;
  decide: (decision: ApprovalDecision) => Promise<boolean>;
}) {
  const [feedback, setFeedback] = useState("");
  const html = useMemo(
    () => markdown.render(run.markdown || ""),
    [run.markdown],
  );
  async function submit(action: ApprovalDecision["action"]) {
    if (
      await decide({
        action,
        feedback: action === "approve" ? "" : feedback.trim(),
      })
    )
      setFeedback("");
  }
  return (
    <section className="panel draft">
      <div className="panel-title">
        <Icon name="file" />
        <h2>RFC draft</h2>
        {run.markdown && <span className="chip ml-auto">{run.approval}</span>}
      </div>
      {html ? (
        <article
          className="markdown"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      ) : (
        <div className="draft-empty">
          <span className="empty-icon">
            <Icon name="file" size={23} />
          </span>
          <div>
            <strong>Awaiting draft</strong>
            <p>The RFC will appear here after sandbox validation.</p>
          </div>
        </div>
      )}
      {run.issue && (
        <div className="issue">
          <Icon name="check" />
          {/^https?:\/\//i.test(run.issue) ? (
            <a href={run.issue} target="_blank" rel="noreferrer">
              {run.issue} ↗
            </a>
          ) : (
            <code>{run.issue}</code>
          )}
        </div>
      )}
      {run.status === "interrupted" && (
        <div className="review-bar">
          <label htmlFor="feedback">
            Review feedback{" "}
            <span className="quiet">Required for revision or rejection</span>
          </label>
          <textarea
            id="feedback"
            rows={2}
            value={feedback}
            onChange={(e) => setFeedback(e.target.value)}
            placeholder="Describe the revision or give a reason for rejecting this RFC."
          />
          <div className="review-actions">
            <button
              className="primary"
              disabled={busy}
              onClick={() => submit("approve")}
            >
              Approve &amp; Publish
            </button>
            <button
              disabled={busy || !feedback.trim()}
              onClick={() => submit("revise")}
            >
              Request Revision
            </button>
            <button
              className="reject"
              disabled={busy || !feedback.trim()}
              onClick={() => submit("reject")}
            >
              Reject
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
