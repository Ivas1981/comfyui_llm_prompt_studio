"""Path-safety tests for local model resolvers."""

import os
import sys

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PARENT = os.path.dirname(_PKG)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from comfyui_llm_prompt_studio.nodes._latent_upscaler import (  # noqa: E402
    safe_local_model_path,
)


def test_safe_local_model_path_accepts_plain_file(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    good = root / "good.pt"
    good.write_bytes(b"x")
    assert safe_local_model_path(str(root), "good.pt", (".pt",)) == str(good)


def test_safe_local_model_path_rejects_traversal(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    outside = tmp_path / "evil.pt"
    outside.write_bytes(b"x")
    assert safe_local_model_path(str(root), "..\\evil.pt", (".pt",)) is None
    assert safe_local_model_path(str(root), "../evil.pt", (".pt",)) is None
    assert safe_local_model_path(str(root), "evil.txt", (".pt",)) is None
    assert safe_local_model_path(str(root), "", (".pt",)) is None
