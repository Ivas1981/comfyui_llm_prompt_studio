"""Tests for graph metadata collection used by Smart Save filenames/EXIF."""

import os
import sys

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PARENT = os.path.dirname(_PKG)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from comfyui_llm_prompt_studio.model_meta import (  # noqa: E402
    collect_generation_meta, collect_generation_meta_split,
)


def _prompt(lora_name="styleA.safetensors"):
    return {
        "loader": {
            "class_type": "LLMPromptStudioSmartLoader",
            "inputs": {
                "ckpt_name": "models/modelX.safetensors",
                "lora_name": lora_name,
            },
        },
        "lora": {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": "detail.safetensors", "model": ["loader", 0]},
        },
        "sampler": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["lora", 0],
                "seed": 42,
                "steps": 30,
                "cfg": 6.0,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "denoise": 1.0,
            },
        },
        "save": {
            "class_type": "LLMPromptStudioSmartSave",
            "inputs": {"image": ["sampler", 0]},
        },
    }


def test_smart_loader_lora_is_excluded_from_filename_list_only():
    ckpt, filename_loras, all_loras, gen = collect_generation_meta_split(
        _prompt(), "save")
    assert ckpt == "models/modelX.safetensors"
    assert "detail.safetensors" in filename_loras
    assert "styleA.safetensors" not in filename_loras
    assert set(all_loras) == {"detail.safetensors", "styleA.safetensors"}
    assert gen["seed"] == 42
    assert gen["steps"] == 30


def test_placeholder_lora_is_ignored_entirely():
    ckpt, filename_loras, all_loras, _gen = collect_generation_meta_split(
        _prompt(lora_name="[none]"), "save")
    assert ckpt == "models/modelX.safetensors"
    assert filename_loras == ["detail.safetensors"]
    assert all_loras == ["detail.safetensors"]


def test_legacy_wrapper_keeps_all_loras():
    ckpt, loras, _gen = collect_generation_meta(_prompt(), "save")
    assert ckpt == "models/modelX.safetensors"
    assert set(loras) == {"detail.safetensors", "styleA.safetensors"}


def test_primary_sampler_follows_the_image_chain():
    # Two samplers in the graph: the one feeding VAE Decode -> Smart Save must win,
    # even if a DFS would visit the base sampler first.
    prompt = {
        "base_sampler": {
            "class_type": "KSampler",
            "inputs": {"seed": 1, "steps": 20, "cfg": 5.0, "sampler_name": "euler",
                       "scheduler": "normal", "denoise": 1.0},
        },
        "upscale": {
            "class_type": "LatentUpscale",
            "inputs": {"samples": ["base_sampler", 0]},
        },
        "hires_sampler": {
            "class_type": "KSampler",
            "inputs": {"seed": 2, "steps": 12, "cfg": 4.0, "sampler_name": "dpmpp_2m",
                       "scheduler": "karras", "denoise": 0.5,
                       "latent_image": ["upscale", 0]},
        },
        "vae": {"class_type": "VAEDecode", "inputs": {"samples": ["hires_sampler", 0]}},
        "save": {"class_type": "LLMPromptStudioSmartSave",
                 "inputs": {"image": ["vae", 0]}},
    }
    _ckpt, _fn, _all, gen = collect_generation_meta_split(prompt, "save")
    assert gen["seed"] == 2
    assert gen["steps"] == 12
    assert gen["sampler_name"] == "dpmpp_2m"
