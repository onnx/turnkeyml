"""Validate version tags and select the package publication target."""

import os
import re
import runpy
import subprocess
from pathlib import Path

VERSION = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:rc[1-9]\d*)?")


def release_type(ref, version):
    if not ref.startswith("refs/tags/"):
        return "none"
    if not VERSION.fullmatch(version) or ref != f"refs/tags/v{version}":
        raise ValueError(
            "Release tag must be vX.Y.Z or vX.Y.ZrcN and match the package version"
        )
    return "candidate" if "rc" in version else "final"


def validate_release_commit():
    """Require the checked-out release commit to be on freshly fetched main."""
    subprocess.run(
        [
            "git",
            "fetch",
            "--no-tags",
            "origin",
            "+refs/heads/main:refs/remotes/origin/main",
        ],
        check=True,
    )
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "HEAD", "refs/remotes/origin/main"],
        check=False,
    )
    if result.returncode == 1:
        raise ValueError("Release tag must point to a commit on origin/main")
    result.check_returncode()


def main():
    version = runpy.run_path("src/turnkeyml/version.py")["__version__"]
    result = release_type(os.environ.get("GITHUB_REF", ""), version)
    if result != "none":
        validate_release_commit()
    print(f"Release type: {result}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(f"release_type={result}\n")


if __name__ == "__main__":
    main()
