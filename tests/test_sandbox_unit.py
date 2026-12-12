import io
import json
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from docker.errors import APIError
from requests.exceptions import ReadTimeout

from services.agent.sandbox import DockerSandboxRunner
from shared.schemas import CandidateItem, TargetRepoProfile

PREFIX = b"__RADAR_SANDBOX_JSON__:"
RESULT = {
    "import_time_ms": 1.25,
    "peak_memory_mb": 12.5,
    "smoke_test_passed": True,
    "error": None,
}
SMOKE = "import packaging"


@pytest.fixture
def case():
    profile = TargetRepoProfile(repo_url="https://example.org/repo", dependencies=["attrs==24.2.0"])
    item = CandidateItem(
        repo_full_name="pypa/packaging",
        package_name="packaging==24.2",
        license="mit",
        recsys_score=1,
        final_score=1,
        source_url="https://github.com/pypa/packaging",
    )
    return profile, item


@pytest.fixture
def engine():
    client = Mock()
    client.volumes.create.return_value.name = "ephemeral-volume"
    containers = [Mock() for _ in range(3)]
    client.containers.create.side_effect = containers
    for container in containers:
        container.wait.return_value = {"StatusCode": 0}
        container.logs.return_value = b""
    containers[-1].logs.return_value = b"smoke output\n" + PREFIX + json.dumps(RESULT).encode()
    return client, containers


@pytest.mark.parametrize("license_name", [None, "MIT-0", " MIT"])
def test_rejects_license_before_opening_client(case, license_name):
    profile, item = case
    item.license = license_name
    with patch("services.agent.sandbox.docker.from_env") as connect:
        report = DockerSandboxRunner().validate(profile, item, SMOKE)
    connect.assert_not_called()
    assert not report.license_ok and not report.dependency_conflict
    assert not report.smoke_test_passed and report.exit_code == 1 and report.raw_logs


def test_runs_hardened_phases_and_reads_measurements(case, engine):
    client, containers = engine
    with patch("services.agent.sandbox.docker.from_env", return_value=client):
        report = DockerSandboxRunner().validate(*case, SMOKE)
    assert report.license_ok and report.smoke_test_passed and not report.dependency_conflict
    assert (report.import_time_ms, report.peak_memory_mb, report.exit_code) == (1.25, 12.5, 0)
    phase_calls = client.containers.create.call_args_list
    for i, creation in enumerate(phase_calls):
        opts = creation.kwargs
        assert opts["mem_limit"] == opts["memswap_limit"] == "512m"
        assert opts["nano_cpus"] == 1_000_000_000 and opts["pids_limit"] == 64
        assert opts["cap_drop"] == ["ALL"] and opts["security_opt"] == ["no-new-privileges:true"]
        assert opts["read_only"] and opts["tmpfs"] == {"/tmp": "size=256m"}
        assert opts.get("network_disabled", False) == (i == 2)
        assert opts["volumes"] == {
            "ephemeral-volume": {"bind": "/sandbox_venv", "mode": "ro" if i == 2 else "rw"}
        }
        containers[i].remove.assert_called_once_with(force=True)
        containers[i].wait.assert_called_once_with(timeout=120)
        containers[i].kill.assert_not_called()
    assert phase_calls[0].kwargs["command"][:3] == ["uv", "pip", "compile"]
    assert phase_calls[2].kwargs["command"] == [
        "/sandbox_venv/venv/bin/python",
        "/harness/measure.py",
        "/sandbox_venv/_inputs/smoke.py",
        "packaging==24.2",
    ]
    path, archive = containers[0].put_archive.call_args.args
    assert path == "/sandbox_venv/_inputs"
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        assert set(bundle.getnames()) == {"target_reqs.txt", "smoke.py"}
        assert bundle.extractfile("smoke.py").read().decode() == SMOKE
        assert bundle.extractfile("target_reqs.txt").read().decode().splitlines() == [
            "attrs==24.2.0",
            "packaging==24.2",
        ]
    client.volumes.create.return_value.remove.assert_called_once_with(force=True)
    client.close.assert_called_once_with()


@pytest.mark.parametrize(
    "output",
    [
        b"",
        PREFIX + b"{",
        PREFIX + b"[]",
        PREFIX + b"{}",
        PREFIX + json.dumps({**RESULT, "smoke_test_passed": "false"}).encode(),
        PREFIX + json.dumps({**RESULT, "peak_memory_mb": float("nan")}).encode(),
        PREFIX + json.dumps(RESULT).encode() + b"\n" + PREFIX + b"invalid",
    ],
)
def test_invalid_measurement_fails_closed(case, engine, output):
    client, containers = engine
    containers[-1].logs.return_value = output
    report = DockerSandboxRunner(client=client).validate(*case, SMOKE)
    assert report.license_ok and not report.dependency_conflict
    assert not report.smoke_test_passed and report.exit_code > 0 and report.raw_logs


@pytest.mark.parametrize("index", [0, 1, 2])
def test_nonzero_exit_classified_by_stage(case, engine, index):
    client, containers = engine
    containers[index].wait.return_value = {"StatusCode": 2}
    containers[index].logs.return_value = b"stage failed"
    report = DockerSandboxRunner(client=client).validate(*case, SMOKE)
    assert report.dependency_conflict == (index == 0)
    assert report.conflict_log == ("stage failed" if index == 0 else None)
    assert report.license_ok and not report.smoke_test_passed and report.exit_code == 2
    assert len(client.containers.create.call_args_list) == index + 1


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("operation", ["start", "wait", "logs"])
def test_engine_failure_cleans_up(case, engine, index, operation):
    client, containers = engine
    getattr(containers[index], operation).side_effect = TimeoutError("engine timeout")
    report = DockerSandboxRunner(client=client, timeout=7).validate(*case, SMOKE)
    assert not report.smoke_test_passed and not report.dependency_conflict
    assert report.exit_code and "engine timeout" in report.raw_logs
    if operation == "wait":
        assert containers[index].wait.call_args == call(timeout=7)
    for container in containers[: index + 1]:
        container.remove.assert_called_once_with(force=True)
    client.volumes.create.return_value.remove.assert_called_once_with(force=True)
    client.close.assert_not_called()


@pytest.mark.parametrize("index, stage", [(0, "resolve"), (1, "install"), (2, "smoke")])
def test_docker_wait_timeout_kills_and_removes_container(case, engine, index, stage):
    client, containers = engine
    stalled = containers[index]
    stalled.wait.side_effect = ReadTimeout()
    if stage == "install":
        stalled.kill.side_effect = APIError("container already stopped")

    report = DockerSandboxRunner(client=client, timeout=7).validate(*case, SMOKE)

    assert report.license_ok and not report.dependency_conflict
    assert report.conflict_log is None
    assert report.exit_code == 124 and report.smoke_test_passed is False
    assert f"[{stage}] Sandbox timeout (7s)" in report.raw_logs
    assert client.containers.create.call_count == index + 1
    assert stalled.method_calls[-3:] == [
        call.wait(timeout=7),
        call.kill(),
        call.remove(force=True),
    ]
    client.volumes.create.return_value.remove.assert_called_once_with(force=True)


@pytest.mark.parametrize("timeout", [0, -1, float("inf")])
def test_runner_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        DockerSandboxRunner(timeout=timeout)


@pytest.mark.parametrize(
    "bad_requirement", ["attrs\n-r /etc/passwd", "--index-url https://invalid"]
)
def test_rejects_requirement_file_directives(case, engine, bad_requirement):
    client, _ = engine
    case[0].dependencies = [bad_requirement]
    report = DockerSandboxRunner(client=client).validate(*case, SMOKE)
    assert not report.smoke_test_passed and report.exit_code
    client.volumes.create.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "passed"),
    [
        (None, True),
        (RuntimeError("bad import"), False),
        (SystemExit(1), False),
        (SystemExit(0), True),
    ],
)
def test_harness_emits_one_terminal_record(monkeypatch, capsys, exception, passed):
    resource = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=5120))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "resource", resource)
    from services.agent.sandbox_harness import measure

    run_script = Mock(side_effect=exception)
    monkeypatch.setattr(measure.runpy, "run_path", run_script)
    monkeypatch.setattr(measure.time, "perf_counter", Mock(side_effect=[2.0, 2.125]))
    monkeypatch.setattr(sys, "argv", ["measure.py", "example.py", "packaging==24.2"])
    assert measure.main() == (0 if passed else 1)
    run_script.assert_called_once_with("example.py", run_name="__main__")
    records = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith(PREFIX.decode())
    ]
    assert len(records) == 1
    data = json.loads(records[0].removeprefix(PREFIX.decode()))
    assert data["import_time_ms"] == 125.0 and data["peak_memory_mb"] == 5.0
    assert data["smoke_test_passed"] is passed and (data["error"] is None) == passed
