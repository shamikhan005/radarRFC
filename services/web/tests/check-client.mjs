import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fetchRunTrace, streamRun, submitDecision } from "../src/lib/api.ts";
import {
  applyEvent,
  beginDecision,
  idle,
  stepStatus,
} from "../src/lib/pipeline.ts";

const fixture = JSON.parse(readFileSync(0, "utf8"));
const runPath = "/v1/runs/" + fixture.id;
const wire = fixture.wire.replaceAll("\n", "\r\n");
const bytes = new TextEncoder().encode(": heartbeat ✓\r\n\r\n" + wire);

globalThis.fetch = async (url, options) => {
  const path = new URL(url).pathname;
  if (path === "/v1/runs/stream") {
    assert.equal(options.method, "POST");
    assert.deepEqual(JSON.parse(options.body), fixture.request);
    // Split every delimiter, field and multibyte character across reads.
    let index = 0;
    return new Response(
      new ReadableStream({
        pull(controller) {
          if (index < bytes.length)
            controller.enqueue(bytes.subarray(index, ++index));
          else controller.close();
        },
      }),
    );
  }
  if (path === runPath + "/decision") {
    assert.equal(options.method, "POST");
    const { action, feedback } = JSON.parse(options.body);
    assert.equal(feedback, "Clarify tradeoffs");
    return Response.json(fixture[action]);
  }
  assert.equal(path, runPath + "/trace");
  return Response.json(fixture.trace);
};

let state = { ...idle, status: "running", current: "profile_target_repo" };
const history = [];
await streamRun(fixture.request, (frame) => {
  state = applyEvent(state, frame);
  history.push(state);
});
assert.equal(state.id, fixture.id);
assert.equal(
  (await fetchRunTrace(state.id)).spans[0].node,
  "profile_target_repo",
);
if (fixture.outcome === "error") {
  assert.equal(stepStatus(state, "profile_target_repo"), "Failed");
} else if (fixture.outcome === "exhausted") {
  assert.equal(state.status, "failed");
  assert.equal(stepStatus(state, "critic_router"), "Failed");
  assert.equal(state.reports.length, 1);
} else {
  assert(history.some((s) => stepStatus(s, "sandbox_validate") === "Retrying"));
  assert.equal(stepStatus(state, "sandbox_validate"), "Retried");
  assert.equal(stepStatus(state, "approval_gate"), "Paused");
  assert.deepEqual(
    state.reports.map((r) => r.license_ok),
    [false, true],
  );
  assert.equal(state.candidates.length, 2);
  for (const action of ["revise", fixture.outcome]) {
    state = beginDecision(state, action);
    const data = await submitDecision(state.id, {
      action,
      feedback: "Clarify tradeoffs",
    });
    state = applyEvent(state, {
      event: action === "revise" ? "interrupt" : "complete",
      data,
    });
    if (action === "revise") {
      assert.equal(stepStatus(state, "approval_gate"), "Paused");
      assert.match(state.markdown, /Clarify tradeoffs/);
    }
  }
  assert.equal(state.status, "completed");
  assert.equal(
    stepStatus(state, "execute_github_rfc"),
    fixture.outcome === "approve" ? "Passed" : "Pending",
  );
  assert.equal(state.issue, fixture[fixture.outcome].github_issue_url);
}
globalThis.fetch = () => Promise.resolve(new Response(": heartbeat\n\n"));
await assert.rejects(
  streamRun(fixture.request, () => {}),
  /closed before/,
);
