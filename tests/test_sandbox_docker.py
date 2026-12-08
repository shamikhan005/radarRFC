from textwrap import dedent

import docker
import pytest

from services.agent.sandbox import IMAGE, DockerSandboxRunner
from shared.schemas import CandidateItem, TargetRepoProfile

pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def runner():
    try:
        client = docker.from_env(timeout=10)
    except docker.errors.DockerException as exc:
        pytest.skip(f"Docker daemon unavailable: {exc}")
    try:
        try:
            client.images.get(IMAGE)
        except docker.errors.ImageNotFound:
            pytest.fail(f"Build {IMAGE} with infra/sandbox.Dockerfile before running Docker tests")
        yield DockerSandboxRunner(client=client)
    finally:
        client.close()


def candidate(package, license_name):
    return CandidateItem(
        repo_full_name="integration/package",
        package_name=package,
        license=license_name,
        recsys_score=1,
        final_score=1,
        source_url="https://pypi.org",
    )


def test_compatible_package(runner):
    profile = TargetRepoProfile(repo_url="https://example.org/target")
    script = "import packaging\nassert packaging.__version__ == '24.2'\nprint('ok', end='')"
    report = runner.validate(profile, candidate("packaging==24.2", "Apache-2.0"), script)
    assert report.license_ok and not report.dependency_conflict
    assert report.smoke_test_passed and report.exit_code == 0, report.raw_logs
    assert report.import_time_ms > 0 and report.peak_memory_mb > 0


def test_incompatible_target_dependency(runner):
    profile = TargetRepoProfile(
        repo_url="https://example.org/target", dependencies=["pydantic==1.10.18"]
    )
    report = runner.validate(
        profile, candidate("pydantic-settings>=2.6.0", "MIT"), "import pydantic_settings"
    )
    assert report.license_ok and report.dependency_conflict, report.raw_logs
    assert not report.smoke_test_passed and report.exit_code > 0
    assert "pydantic" in report.conflict_log and "unsatisfiable" in report.conflict_log.lower()


def test_phase_b_has_no_external_network(runner):
    profile = TargetRepoProfile(repo_url="https://example.org/target")
    script = dedent("""\
        import socket
        from urllib.request import urlopen

        assert {name for _, name in socket.if_nameindex()} == {"lo"}
        with urlopen("https://example.com", timeout=3) as response:
            response.read(1)
    """)
    report = runner.validate(profile, candidate("packaging==24.2", "Apache-2.0"), script)
    assert report.license_ok and not report.dependency_conflict
    assert not report.smoke_test_passed and report.exit_code == 1, report.raw_logs
    assert report.import_time_ms > 0 and report.peak_memory_mb > 0, report.raw_logs
    assert "urllib.error.URLError" in report.raw_logs, report.raw_logs
