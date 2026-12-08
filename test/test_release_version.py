"""Tests for release tag validation and destination selection."""

import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
release_type = runpy.run_path(str(ROOT / ".github/scripts/release_version.py"))[
    "release_type"
]


class TestReleaseVersion(unittest.TestCase):
    def test_release_destinations(self):
        self.assertEqual(release_type("refs/tags/v7.1.0rc1", "7.1.0rc1"), "candidate")
        self.assertEqual(release_type("refs/tags/v7.1.0", "7.1.0"), "final")
        self.assertEqual(release_type("refs/heads/main", "7.1.0"), "none")

    def test_invalid_or_mismatched_tags(self):
        for ref, version in [
            ("refs/tags/v7.1.0", "7.1.0rc1"),
            ("refs/tags/v7.1.0rc2", "7.1.0rc1"),
            ("refs/tags/RC7.1.0", "7.1.0"),
            ("refs/tags/v7.1.0rc0", "7.1.0rc0"),
            ("refs/tags/v7.1.0+local", "7.1.0+local"),
        ]:
            with self.subTest(ref=ref, version=version), self.assertRaises(ValueError):
                release_type(ref, version)


if __name__ == "__main__":
    unittest.main()
