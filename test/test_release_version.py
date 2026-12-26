"""Tests for release tag validation and destination selection."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/release_version.py"
release_type = runpy.run_path(str(SCRIPT))["release_type"]


@pytest.mark.parametrize(
    ("ref", "version", "expected"),
    [
        ("refs/tags/v7.1.0rc1", "7.1.0rc1", "candidate"),
        ("refs/tags/v7.1.0", "7.1.0", "final"),
        ("refs/heads/main", "7.1.0", "none"),
    ],
)
def test_release_destinations(ref, version, expected):
    assert release_type(ref, version) == expected


@pytest.mark.parametrize(
    ("ref", "version"),
    [
        ("refs/tags/v7.1.0", "7.1.0rc1"),
        ("refs/tags/v7.1.0rc2", "7.1.0rc1"),
        ("refs/tags/RC7.1.0", "7.1.0"),
        ("refs/tags/v7.1.0rc0", "7.1.0rc0"),
        ("refs/tags/v7.1.0+local", "7.1.0+local"),
    ],
)
def test_invalid_or_mismatched_tags(ref, version):
    with pytest.raises(ValueError):
        release_type(ref, version)


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit(repo):
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release-test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        "Test commit",
    )
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def release_repo(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "--initial-branch=main")
    version = upstream / "src/turnkeyml/version.py"
    version.parent.mkdir(parents=True)
    version.write_text('__version__ = "7.1.0"\n', encoding="utf-8")
    commit(upstream)
    checkout = tmp_path / "checkout"
    git(tmp_path, "clone", "--no-local", str(upstream), str(checkout))
    git(checkout, "checkout", "--detach")
    return upstream, checkout


def run_release(repo, tmp_path, ref="refs/tags/v7.1.0"):
    output = tmp_path / "github-output"
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=repo,
        env={**os.environ, "GITHUB_REF": ref, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    return result, output.read_text(encoding="utf-8") if output.exists() else ""


@pytest.mark.parametrize("advance_main", [False, True])
def test_release_accepts_main_tip_or_ancestor(release_repo, tmp_path, advance_main):
    upstream, checkout = release_repo
    if advance_main:
        commit(upstream)
    result, output = run_release(checkout, tmp_path)
    assert result.returncode == 0, result.stderr
    assert output == "release_type=final\n"
    assert git(checkout, "rev-parse", "origin/main") == git(
        upstream, "rev-parse", "main"
    )


def test_release_rejects_unmerged_commit(release_repo, tmp_path):
    _, checkout = release_repo
    commit(checkout)
    result, output = run_release(checkout, tmp_path)
    assert result.returncode != 0
    assert "Release tag must point to a commit on origin/main" in result.stderr
    assert output == ""


def test_release_accepts_newly_merged_candidate(release_repo, tmp_path):
    upstream, checkout = release_repo
    version = upstream / "src/turnkeyml/version.py"
    version.write_text('__version__ = "7.1.0rc1"\n', encoding="utf-8")
    candidate = commit(upstream)
    # Fetch the commit without updating origin/main, as with a tag checkout.
    git(checkout, "fetch", "origin", candidate)
    git(checkout, "checkout", "--detach", "FETCH_HEAD")
    assert git(checkout, "rev-parse", "origin/main") != candidate
    result, output = run_release(checkout, tmp_path, "refs/tags/v7.1.0rc1")
    assert result.returncode == 0, result.stderr
    assert output == "release_type=candidate\n"
    assert git(checkout, "rev-parse", "origin/main") == candidate


def test_release_rejects_commit_removed_from_main(release_repo, tmp_path):
    upstream, checkout = release_repo
    original = git(upstream, "rev-parse", "HEAD")
    removed = commit(upstream)
    git(checkout, "fetch", "origin")
    git(checkout, "checkout", "--detach", removed)
    git(upstream, "reset", "--hard", original)
    result, output = run_release(checkout, tmp_path)
    assert result.returncode != 0
    assert "Release tag must point to a commit on origin/main" in result.stderr
    assert output == ""
    assert git(checkout, "rev-parse", "origin/main") == original


def test_release_fails_closed_when_fetch_fails(release_repo, tmp_path):
    _, checkout = release_repo
    git(checkout, "remote", "set-url", "origin", str(tmp_path / "missing-repository"))
    result, output = run_release(checkout, tmp_path)
    assert result.returncode != 0
    assert output == ""


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/pull/42/merge"])
def test_non_release_build_does_not_need_origin(tmp_path, ref):
    version = tmp_path / "src/turnkeyml/version.py"
    version.parent.mkdir(parents=True)
    version.write_text('__version__ = "7.1.0"\n', encoding="utf-8")
    result, output = run_release(tmp_path, tmp_path, ref)
    assert result.returncode == 0, result.stderr
    assert output == "release_type=none\n"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
