# QA Checklist — ComfyUI LLM Prompt Studio

Manual / smoke checks for the major features. Automated coverage lives in
`pytest tests/ -v` (in a worktree whose folder name differs from the package, add
`--import-mode=importlib`). Tested against ComfyUI 0.19.3 (classic).

## Phase 1 — Debug logging
- [ ] `LLM_PROMPT_STUDIO_DEBUG_LEVEL` unset and `debug.py` `DEBUG_LEVEL = "OFF"` (default): no
      `llm_prompt_studio.log` file is created even after running nodes.
- [ ] `DEBUG_LEVEL = "MINIMAL"`: log contains `NODE_ENTER` / `NODE_EXIT` / `NODE_ERROR` for each
      node `execute()`.
- [ ] `DEBUG_LEVEL = "FULL"`: log additionally contains `HTTP_REQUEST` / `HTTP_RESPONSE` /
      `PARSE_ATTEMPT`.
- [ ] An `Authorization: Bearer <token>` header in the log shows as `Bearer ***...<last4>`.
- [ ] A `base64` image blob or `data:<mime>;base64,...` URL is logged as `<base64 N chars>` /
      `<data-url N chars>`, never the raw data, at any nesting depth.
- [ ] The log rotates when it reaches `LOG_MAX_SIZE_MB`.

## Phase 2 — LM Studio v1 API
- [ ] Model loads via the native `/api/v1/models/load` endpoint (flash attention / KV-cache GPU
      offload honored when supported); legacy endpoints are used as fallback. The v1 body does
      not contain `gpu_offload`; a non-default ratio is honored only on legacy endpoints.
- [ ] `reasoning` (`low` / `medium` / `high` / `on` / `off`) maps to the model's allowed options;
      `low` does not silently become `high` on a gradation-capable model.
- [ ] Native temperature above 1.0 is clamped to 1.0; the OpenAI fallback accepts up to 2.0.
- [ ] OpenAI fallback and `fetch_models` work when `server_url` has no `/v1` suffix.
- [ ] A stale in-process load cache is detected when the server no longer lists the model, and the
      model is reloaded.
- [ ] `repeat_penalty` visibly affects output when set away from 1.0.
- [ ] `instance_id` from a successful load is stored for later use.
- [ ] Default generation uses the native v1 chat path when available; the OpenAI
      `/chat/completions` fallback still works for structured output/vision on servers without v1.
- [ ] An API key used to load a model is reused by sampler-side `release_before_sample` (visible in
      the unload request / successful unload on an authenticated LM Studio).

## Phase 3 — Style presets
- [ ] Package import mirrors/merges `Styles/` into `llm_prompt_studio_styles/` (works with only
      Critic/Scene Builder nodes too).
- [ ] An older user copy gains new preset files, new presets in existing direction files, and missing
      `system_prompts.json` keys without overwriting edits.
- [ ] 210 presets are listed in the `style_preset` combobox (`Category > Name`).
- [ ] Selecting a preset appends its style tags to `positive`/`negative`; in no-negative mode the
      negative tags are skipped.
- [ ] A preset with `disabled_in_no_negative_mode` is skipped automatically in no-negative mode.
- [ ] "Reload Styles" refreshes the `style_preset` combo after editing a `Styles/` file.
- [ ] "Reset Styles" restores the shipped Styles/; "Copy styles path" puts the folder path on the
      clipboard.
- [ ] A broken `presets` JSON file falls back to defaults without crashing.
- [ ] The preset system prompt is used only when a preset is selected and
      `use_preset_system_prompt` is on; with no preset the `system_prompt` widget is used.

## Phase 4 — Tests
- [ ] `python -m pytest tests/ -v` is green (CI matrix py3.10–3.13; use
      `--import-mode=importlib` in a differently-named worktree).
- [ ] `test_debug.py`, `test_presets.py`, `test_parsing_property.py`, `test_multi_clip.py`,
      `test_generation_meta.py`, `test_widget_schema_js.py` are present and passing.
      `test_stream_ws_push.py` must NOT exist (streaming removed).
- [ ] `node --check` passes on `web/js/llm_prompt_studio_actions.js`,
      `web/js/llm_prompt_studio_bridge.js`, `web/js/llm_prompt_studio_schema.js`, and
      `web/js/llm_prompt_studio_graph.js`.
- [ ] `node tests/js/test_widget_schema.mjs` and `node tests/js/test_graph_links.mjs` pass
      (both are wrapped by Python tests when Node exists).

## Phase 5 — Model profiles, Advanced settings & streaming removal
- [ ] `load_model_profile` combobox is always present (default `auto`) on Writer / Image Critic /
      Scene Builder, right under `model`.
- [ ] «⚙ Advanced settings» button is located reliably (element refs + DOM fallback) on ComfyUI
      0.19.3; clicking toggles `context_length` / `gpu_offload` / `flash_attention` /
      `offload_kv_cache_to_gpu`.
- [ ] Collapsing / expanding Advanced settings keeps widget values and does not shrink the node
      width.
- [ ] With `load_model_profile != custom`, the sampling widgets are overridden and the node logs
      `profile '<name>' overrides widget sampling params`.
- [ ] Model-size heuristic `(\d+(?:\.\d+)?)b` resolves real model ids (e.g. `qwen2.5-14b-instruct`
      → 14B); an unrecognized size falls back to `baseline` + log.
- [ ] No `stream` / `generation_view` / live-token UI remains; generation returns the full result
       once at completion.

## Phase 6 — VRAM release
- [ ] `release_vram_after_run` boolean widget (default `true`) is the **last** `optional` key on
      Writer / Image Critic / Scene Builder and appears inside ⚙ Advanced settings.
- [ ] A full run Writer → Smart Loader → Multi-Clip → KSampler Hires Fix → Face Detailer → Smart
      Save completes; the console shows LLM release free-VRAM lines (`before-llm-release` /
      `after-llm-release`) with free VRAM rising by roughly the LLM size at the release point, and
      the ComfyUI checkpoint stays loaded throughout (no `after-comfy-unload` line anymore).
- [ ] The LLM model disappears from LM Studio before the KSampler pass and reloads for the next LLM
      node (watch `nvidia-smi -l 1` or LM Studio's model panel).
- [ ] `release_vram_after_run = false` keeps the model loaded through the sampler pass (proves the
      widget and the sampler-side skip both work).
- [ ] `LLM_PROMPT_STUDIO_KEEP_MODEL_LOADED=1` (restart ComfyUI) disables all release.
- [ ] A LAN/remote `server_url` still releases the remote LM Studio model, while the ComfyUI
      checkpoint is never evicted (the plugin no longer touches diffusion VRAM).
- [ ] Stopping LM Studio mid-run so the unload POST fails → the node logs a warning and finishes, not
      raises.
- [ ] An Image Critic after the sampler loads its vision model successfully (previously OOM / CPU
      fallback).
- [ ] A saved workflow with stray trailing `widgets_values` still reads `release_vram_after_run` as
      **true** (Python coercion + JS `configure` guard), and `system_prompt` / `idea` / `seed` /
      `server_status` are unchanged.
- [ ] `python -m pytest tests/test_vram.py tests/test_vram_nodes.py -v` is green; `node --check`
      passes on both JS files.

## Phase 7 — 1.3.0 regression checks
- [ ] Critic `auto_loop` with two Writer nodes in the graph sends notes to the Writer actually
      connected to its `prompt` input (not the first Writer).
- [ ] While a model-list refresh / status poll / YOLO class scan runs, the ComfyUI UI and other
      HTTP routes stay responsive (blocking work runs in worker threads).
- [ ] Writer with `face_positive` generated and an architecture default negative produces a
      `face_negative` that includes the architecture guardrails (or falls back to the full main
      negative).
- [ ] Scene Builder stage 2 mentions the wired architecture (Flux/SD1.5/etc.), not always SDXL.
- [ ] Smart Save failed disk write leaves no 0-byte JPEG; a corrupt library restores from `.bak`.
- [ ] Refresh models with LM Studio stopped keeps the currently selected model in every node.
- [ ] Hires `latent (model)` with no model logs a warning and uses latent interpolation.

## Phase 8 - 1.3.2 regression checks
- [ ] Critic with a 2+ image batch raises a clear error before loading the LLM or calling Smart Save.
- [ ] Corrupt library main + valid .bak + new save preserves both old and new scenes.
- [ ] Corrupt library main + corrupt .bak refuses to save and leaves both files untouched.
- [ ] Writer `reuse_last_prompt` with `auto`: SDXL base -> Turbo regenerates; same-policy family spelling change reuses.
- [ ] README no longer promises generic OpenAI-compatible servers or mandatory preloading.
