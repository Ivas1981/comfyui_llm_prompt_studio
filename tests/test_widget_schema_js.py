"""Run the pure JS widget-schema migration tests when Node.js is available."""

import os
import shutil
import subprocess

import pytest

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_node_test(script_name):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not available")
    script = os.path.join(_PKG, "tests", "js", script_name)
    subprocess.run([node, script], check=True, cwd=_PKG,
                   capture_output=True, text=True)


def test_widget_schema_migration_js():
    _run_node_test("test_widget_schema.mjs")


def test_graph_link_origin_js():
    _run_node_test("test_graph_links.mjs")
