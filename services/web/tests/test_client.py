"""Exercise the TypeScript client against frames from the checkpointed FastAPI graph."""

import json
import subprocess
from importlib import import_module
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.agent.api import create_agent_app
from services.agent.ports import AgentDependencies

WEB = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("outcome", ["approve", "reject", "exhausted", "error"])
def test_stream_and_decision_client(tmp_path, monkeypatch, outcome):
    monkeypatch.syspath_prepend(str(WEB.parents[1] / "tests"))
    fakes = import_module("test_agent_graph")
    first, second = fakes.FIRST, fakes.SECOND
    deps = AgentDependencies(
        fakes.FakeRepoProfiler(),
        fakes.FakeRecSysClient([first, second]),
        fakes.FakeSandboxRunner([fakes.report(first, license_ok=False), fakes.report(second)]),
        fakes.FakeRFCDrafter(),
        fakes.FakeGitHubPublisher(),
    )
    if outcome == "error":

        def fail_profile(*args):
            raise RuntimeError("Profile unavailable")

        monkeypatch.setattr(deps.profiler, "profile", fail_profile)

    request = {**fakes.INPUT, "max_attempts": 1 if outcome == "exhausted" else 2}
    with TestClient(create_agent_app(deps, tmp_path / "agent.db")) as client:
        response = client.post("/v1/runs/stream", json=request)
        response.raise_for_status()
        wire = response.text
        run_id = json.loads(wire.strip().splitlines()[-1].removeprefix("data: "))["run_id"]
        path = "/v1/runs/" + run_id
        payload = {"wire": wire, "outcome": outcome, "request": request, "id": run_id}
        if outcome in {"approve", "reject"}:
            for action in ["revise", outcome]:
                decision = client.post(
                    path + "/decision", json={"action": action, "feedback": "Clarify tradeoffs"}
                )
                decision.raise_for_status()
                payload[action] = decision.json()
        payload["trace"] = client.get(path + "/trace").json()
        subprocess.run(
            ["node", "--experimental-strip-types", "tests/check-client.mjs"],
            cwd=WEB,
            input=json.dumps(payload),
            text=True,
            check=True,
        )
