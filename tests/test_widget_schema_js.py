"""Run the pure JS widget-schema migration tests when Node.js is available."""

import os
import shutil
import subprocess

import pytest

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_widget_schema_migration_js():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not available")
    script = os.path.join(_PKG, "tests", "js", "test_widget_schema.mjs")
    subprocess.run([node, script], check=True, cwd=_PKG,
                   capture_output=True, text=True)
