from types import SimpleNamespace

import pytest

from comfyui_llm_prompt_studio.nodes import critic


def test_critic_rejects_batch_instead_of_saving_unverified_frames():
    image = SimpleNamespace(shape=(2, 8, 8, 3))
    with pytest.raises(ValueError, match="batch"):
        critic.LLMPromptStudioCritic()._run(
            image, "prompt", "http://localhost:1234/v1", "", "m", 8192, 1.0,
            "critic", 7, 1024, 0.7, 256, True, False, 2, unique_id="1",
        )
