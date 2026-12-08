"""Tests for release tag validation and destination selection."""

import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
release_type = runpy.run_path(str(ROOT / ".github/scripts/release_version.py"))[
    "release_type"
]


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
