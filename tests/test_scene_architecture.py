import os
import sys

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PARENT = os.path.dirname(_PKG)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from comfyui_llm_prompt_studio.nodes.scene_builder import _architecture_label  # noqa: E402


def test_architecture_label_defaults_to_sdxl():
    assert _architecture_label("") == "SDXL"
    assert _architecture_label("  ") == "SDXL"


def test_architecture_label_is_architecture_aware():
    assert _architecture_label("sdxl") == "SDXL"
    assert _architecture_label("SD15") == "SD1.5"
    assert _architecture_label("sd3") == "SD3"
    assert _architecture_label("Flux") == "Flux"
    assert _architecture_label("pony") == "Pony"
    assert _architecture_label("illustrious") == "Illustrious"
    assert _architecture_label("qwen_image") == "Qwen-Image"
    assert _architecture_label("customarch") == "CUSTOMARCH"
