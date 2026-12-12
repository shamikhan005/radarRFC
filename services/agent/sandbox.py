import io
import json
import math
import tarfile
from contextlib import ExitStack, suppress

import docker
from docker.types import LogConfig
from requests.exceptions import Timeout

from shared.schemas import CandidateItem, SandboxReport, TargetRepoProfile

IMAGE = "radar-rfc-sandbox:py312"
VOLUME_PATH = "/sandbox_venv"
INPUTS = f"{VOLUME_PATH}/_inputs"
LOCK = f"{VOLUME_PATH}/build/resolved.txt"
PYTHON = f"{VOLUME_PATH}/venv/bin/python"
SENTINEL = "__RADAR_SANDBOX_JSON__:"


def _input_archive(requirements: list[str], smoke_script: str) -> bytes:
    for requirement in requirements:
        # Each entry must occupy a single requirement line, never a uv directive.
        if (
            not requirement.strip()
            or not requirement.lstrip()[0].isalnum()
            or requirement.splitlines() != [requirement]
            or requirement.rstrip().endswith("\\")
        ):
            raise ValueError("Expected one named package requirement per entry")
    files = {"target_reqs.txt": "\n".join(requirements) + "\n", "smoke.py": smoke_script}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in files.items():
            data = content.encode()
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o444
            archive.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


def _read_measurement(logs: str, report: SandboxReport) -> None:
    lines = logs.rstrip().splitlines()
    if not lines or not lines[-1].startswith(SENTINEL):
        raise ValueError("Missing final measurement record")
    record = json.loads(lines[-1][len(SENTINEL) :])
    if not isinstance(record, dict) or type(record.get("smoke_test_passed")) is not bool:
        raise ValueError("Invalid measurement status")
    for key in ("import_time_ms", "peak_memory_mb"):
        value = record.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid measurement: {key}")
    passed = record["smoke_test_passed"]
    if "error" not in record or (
        record["error"] is not None and not isinstance(record["error"], str)
    ):
        raise ValueError("Invalid measurement error field")
    if passed != (record["error"] is None):
        raise ValueError("Measurement status and error disagree")
    report.import_time_ms = record["import_time_ms"]
    report.peak_memory_mb = record["peak_memory_mb"]
    report.smoke_test_passed = passed and report.exit_code == 0
    if not report.smoke_test_passed and report.exit_code == 0:
        report.exit_code = 1


class DockerSandboxRunner:
    def __init__(
        self, client: docker.DockerClient | None = None, *, image: str = IMAGE, timeout: int = 120
    ) -> None:
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("Sandbox timeout must be finite and positive")
        self.client = client
        self.image = image
        self.timeout = timeout

    def _run_container(
        self,
        client: docker.DockerClient,
        volume: str,
        command: list[str],
        *,
        air_gapped: bool,
        inputs: bytes | None,
    ) -> tuple[int, str]:
        container = client.containers.create(
            self.image,
            command=command,
            labels={"radarrfc.sandbox": "true"},
            volumes={volume: {"bind": VOLUME_PATH, "mode": "ro" if air_gapped else "rw"}},
            network_disabled=air_gapped,
            network_mode="none" if air_gapped else "bridge",
            use_config_proxy=False,
            mem_limit="512m",
            memswap_limit="512m",
            nano_cpus=1_000_000_000,
            pids_limit=64,
            cap_drop=["ALL"],
            security_opt=["no-new-privileges:true"],
            read_only=True,
            tmpfs={"/tmp": "size=256m"},
            log_config=LogConfig(type="json-file", config={"max-size": "1m", "max-file": "1"}),
        )
        timed_out = False
        try:
            if inputs is not None and not container.put_archive(INPUTS, inputs):
                raise RuntimeError("Could not stage sandbox inputs")
            container.start()
            status = container.wait(timeout=self.timeout)["StatusCode"]
            return status, container.logs().decode("utf-8", errors="replace")
        except (TimeoutError, Timeout):
            timed_out = True
            raise
        finally:
            if timed_out:
                # The process may have exited between Docker's wait timeout and kill.
                # Force removal is still required if the daemon rejects the kill.
                with suppress(docker.errors.DockerException, OSError):
                    container.kill()
            container.remove(force=True)

    def validate(
        self, profile: TargetRepoProfile, candidate: CandidateItem, smoke_script: str
    ) -> SandboxReport:
        license_ok = candidate.license is not None and candidate.license.casefold() in {
            license_name.casefold() for license_name in profile.allowed_licenses
        }
        report = SandboxReport(
            repo_full_name=candidate.repo_full_name,
            package_name=candidate.package_name,
            license_ok=license_ok,
            dependency_conflict=False,
            smoke_test_passed=False,
            exit_code=1,
        )
        if not license_ok:
            report.raw_logs = f"License rejected: {candidate.license!r}"
            return report

        # Separate resolver and installer exit statuses, including uv's original code.
        stages = [
            (
                "resolve",
                [
                    "uv",
                    "pip",
                    "compile",
                    "--python",
                    "/usr/local/bin/python3.12",
                    "--output-file",
                    LOCK,
                    f"{INPUTS}/target_reqs.txt",
                ],
            ),
            (
                "install",
                [
                    "sh",
                    "-ec",
                    (
                        "uv venv --python /usr/local/bin/python3.12 /sandbox_venv/venv && "
                        'exec uv pip install --python "$1" --constraint "$2" -- "$3"'
                    ),
                    "install",
                    PYTHON,
                    LOCK,
                    candidate.package_name,
                ],
            ),
            (
                "smoke",
                [PYTHON, "/harness/measure.py", f"{INPUTS}/smoke.py", candidate.package_name],
            ),
        ]
        stage = "setup"
        try:
            inputs = _input_archive([*profile.dependencies, candidate.package_name], smoke_script)
            with ExitStack() as resources:
                client = self.client
                if client is None:
                    client = docker.from_env(timeout=self.timeout)
                    resources.callback(client.close)
                volume = client.volumes.create(labels={"radarrfc.sandbox": "true"})
                resources.callback(volume.remove, force=True)
                for stage, command in stages:
                    status, logs = self._run_container(
                        client,
                        volume.name,
                        command,
                        air_gapped=stage == "smoke",
                        inputs=inputs if stage == "resolve" else None,
                    )
                    report.exit_code = status
                    report.raw_logs += f"[{stage}]\n{logs}\n"
                    if stage == "smoke":
                        _read_measurement(logs, report)
                    if status:
                        if stage == "resolve":
                            report.dependency_conflict = True
                            report.conflict_log = logs.strip() or f"uv pip compile exited {status}"
                        break
        except (TimeoutError, Timeout) as exc:
            report.raw_logs += f"[{stage}] Sandbox timeout ({self.timeout}s): {exc}"
            report.smoke_test_passed = False
            report.exit_code = 124
        except (
            docker.errors.DockerException,
            OSError,
            RuntimeError,
            ValueError,
            OverflowError,
        ) as exc:
            report.raw_logs += f"[{stage}] {type(exc).__name__}: {exc}"
            report.smoke_test_passed = False
            report.exit_code = report.exit_code or 1
        return report
