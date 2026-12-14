"""aiohttp routes exposed to the web JS bridge (/llm_prompt_studio/*)."""
import asyncio
import json
import logging
import os
import threading

from aiohttp import web
from server import PromptServer

logger = logging.getLogger("llm_prompt_studio")

from .library import load_library, resolve_library_path, save_prompt_to_library
from .lm_http import cache_models, fetch_models, server_status
from .model_meta import detect_checkpoint_family

# Persistent cache of a model's class list so repeated widget refreshes (and
# ComfyUI restarts) don't reload every model. Stored next to the weights as a
# JSON file; new or replaced models are inspected and the cache is augmented.
_MODEL_CLASS_CACHE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "ultralytics", ".class_cache.json",
)
_MODEL_CLASS_CACHE = {}        # (kind, filename) -> (mtime_ns, size, [(index, name), ...])
_MODEL_CLASS_LOCK = threading.Lock()


def _load_class_cache_file():
    try:
        with open(_MODEL_CLASS_CACHE_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001 - missing/corrupt cache -> empty
        return {}


def _save_class_cache_file(data):
    try:
        os.makedirs(os.path.dirname(_MODEL_CLASS_CACHE_FILE), exist_ok=True)
        with open(_MODEL_CLASS_CACHE_FILE, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
    except Exception as e:  # noqa: BLE001 - caching is best-effort
        logger.warning("could not persist model class cache: %s", e)


def _safe_model_path(filename, kind):
    """Resolve a model filename inside ``models/ultralytics/<kind>`` safely.

    Rejects path separators, ``..`` traversal and unexpected extensions before touching
    the optional ultralytics loader (which executes torch weight loading).
    """
    if not isinstance(filename, str):
        return None
    filename = filename.strip()
    if not filename or filename in (".", "..") or filename == "(none)":
        return None
    if os.path.basename(filename) != filename:
        return None
    if not filename.lower().endswith((".pt", ".pth")):
        return None
    root = os.path.dirname(os.path.abspath(__file__))
    base = os.path.realpath(os.path.join(root, "models", "ultralytics", kind))
    path = os.path.realpath(os.path.join(base, filename))
    try:
        if os.path.commonpath([base, path]) != base:
            return None
    except ValueError:
        return None
    return path


def _model_class_names(filename, kind):
    """Return ``[(index, name), ...]`` for an ultralytics model, or ``[]``.

    ``kind`` is one of ``"seg"`` / ``"gender"`` / ``"bbox"`` and selects the
    models sub-folder. ``ultralytics`` is an optional dependency, so failures
    degrade to an empty list (the front-end keeps its current options).

    Results are cached in memory and on disk. A model is re-inspected only when
    it is first seen or its file mtime/size changed, so adding new models (or
    replacing existing ones) augments the cache automatically."""
    if kind not in ("seg", "gender", "bbox"):
        return []
    path = _safe_model_path(filename, kind)
    if path is None:
        return []
    key = (kind, filename)
    with _MODEL_CLASS_LOCK:
        if not os.path.isfile(path):
            _MODEL_CLASS_CACHE.pop(key, None)
            return []
        stat = os.stat(path)
        hit = _MODEL_CLASS_CACHE.get(key)
        if hit is not None and hit[0] == stat.st_mtime_ns and hit[1] == stat.st_size:
            return hit[2]
        cache = _load_class_cache_file()
        ckey = f"{kind}:{filename}"
        entry = cache.get(ckey)
        disk_ns = entry.get("mtime_ns") if entry is not None else None
        if entry is not None and (
            (disk_ns == stat.st_mtime_ns if disk_ns is not None
             else entry.get("mtime") == stat.st_mtime)
            and entry.get("size") == stat.st_size
        ):
            out = [
                (int(d["index"]), str(d["name"]))
                for d in entry.get("names", [])
            ]
            _MODEL_CLASS_CACHE[key] = (stat.st_mtime_ns, stat.st_size, out)
            return out
        try:
            from ultralytics import YOLO
            model = YOLO(path)
            names = getattr(getattr(model, "model", None), "names", None) or {}
            out = [(int(i), str(n)) for i, n in sorted(names.items())]
        except Exception as e:  # noqa: BLE001 - optional dep / bad file -> empty
            logger.warning("model class list failed for %s/%s: %s", kind, filename, e)
            out = []
        cache[ckey] = {
            "names": [{"index": i, "name": n} for i, n in out],
            "mtime": stat.st_mtime,
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
        }
        _save_class_cache_file(cache)
        _MODEL_CLASS_CACHE[key] = (stat.st_mtime_ns, stat.st_size, out)
        return out


def _library_save(library_path, scene_name, positive, negative,
                  face_positive, face_negative):
    lib = resolve_library_path(library_path)
    return save_prompt_to_library(lib, scene_name, positive, negative,
                                  face_positive, face_negative)


def _library_scenes(library_path):
    lib = resolve_library_path(library_path)
    entries = load_library(lib)
    return [str(e.get("name")) for e in entries
            if isinstance(e, dict) and e.get("name")]


def _styles_payload():
    from .styles import reload_styles, get_style_labels, get_styles_dir
    reload_styles()  # drop the in-memory cache so disk edits are picked up
    names = [lbl for lbl in get_style_labels() if lbl != "— none —"]
    return {"names": names, "path": get_styles_dir()}


def _reset_styles():
    from .styles import reset_styles
    reset_styles()


def _sampler_params(family, preset, ckpt, arch):
    from .nodes._distilled_presets import recommend
    return recommend(family, preset, ckpt, architecture=arch)


@PromptServer.instance.routes.get("/llm_prompt_studio/model_classes")
async def llm_prompt_studio_model_classes(request):
    """Class list of a selected ultralytics model, for dynamic widget combos.

    Query params: ``model`` (filename) and ``kind`` (seg|gender|bbox). Returns
    ``{"names": [{"index": i, "name": n}, ...]}``; ``names`` is empty when the
    model is ``(none)`` or cannot be inspected."""
    model = request.query.get("model", "")
    kind = request.query.get("kind", "")
    if kind not in ("seg", "gender", "bbox"):
        return web.json_response({"names": []})
    try:
        classes = await asyncio.to_thread(_model_class_names, model, kind)
        names = [{"index": i, "name": n} for i, n in classes]
    except Exception as e:  # noqa: BLE001
        logger.error("model_classes route failed: %s", e)
        names = []
    return web.json_response({"names": names})


@PromptServer.instance.routes.post("/llm_prompt_studio/models")
async def llm_prompt_studio_models(request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    server_url = data.get("server_url", "http://localhost:1234/v1")
    api_key = data.get("api_key", "")
    try:
        models = await asyncio.to_thread(fetch_models, server_url, api_key)
        await asyncio.to_thread(cache_models, server_url, api_key, models)
        return web.json_response({"models": models})
    except Exception as e:
        logger.error("models fetch failed: %s", e)
        return web.json_response({"models": [], "error": "Failed to fetch models"})


@PromptServer.instance.routes.get("/llm_prompt_studio/status")
async def llm_prompt_studio_status(request):
    """Report LM Studio reachability and what is loaded, for the front-end indicator.

    Reads ``server_url`` from the query string and ``api_key`` from the
    ``Authorization: Bearer <key>`` header (the JS widget no longer puts the key in
    the URL, which would leak it into browser history / server logs). ``server_status``
    never raises, so this route always returns a JSON object the JS widget can render
    directly."""
    server_url = request.query.get("server_url", "http://localhost:1234/v1")
    auth = request.headers.get("Authorization", "")
    api_key = ""
    if auth.lower().startswith("bearer "):
        api_key = auth[len("Bearer "):].strip()
    elif auth:
        api_key = auth.strip()
    try:
        status = await asyncio.to_thread(server_status, server_url, api_key)
    except Exception as e:  # noqa: BLE001 - never let the route crash
        status = {"reachable": False, "loaded_models": [], "error": str(e)}
    return web.json_response(status)


@PromptServer.instance.routes.post("/llm_prompt_studio/library/save")
async def llm_prompt_studio_library_save(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    library_path = data.get("library_path", "")
    scene_name = data.get("scene_name", "")
    positive = data.get("positive", "")
    negative = data.get("negative", "")
    face_positive = data.get("face_positive", "")
    face_negative = data.get("face_negative", "")
    try:
        name, added = await asyncio.to_thread(
            _library_save, library_path, scene_name, positive, negative,
            face_positive, face_negative,
        )
        return web.json_response({"name": name, "added": added})
    except Exception as e:
        logger.error("library save failed: %s", e)
        return web.json_response({"error": "Failed to save to library"}, status=500)


@PromptServer.instance.routes.get("/llm_prompt_studio/styles")
async def llm_prompt_studio_styles(request):
    try:
        payload = await asyncio.to_thread(_styles_payload)
        return web.json_response(payload)
    except Exception as e:
        return web.json_response({"names": [], "error": str(e)})


@PromptServer.instance.routes.post("/llm_prompt_studio/styles/reset")
async def llm_prompt_studio_styles_reset(request):
    try:
        await asyncio.to_thread(_reset_styles)
        return web.json_response({"ok": True})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)})


@PromptServer.instance.routes.get("/llm_prompt_studio/library/scenes")
async def llm_prompt_studio_library_scenes(request):
    library_path = request.query.get("library_path", "")
    try:
        names = await asyncio.to_thread(_library_scenes, library_path)
        return web.json_response({"scenes": names})
    except Exception as e:
        return web.json_response({"scenes": [], "error": str(e)})


@PromptServer.instance.routes.get("/llm_prompt_studio/sampler_params")
async def llm_prompt_studio_sampler_params(request):
    """Recommend sampler parameters for a checkpoint family / preset.

    Query params: ``family``, ``preset`` (balanced|speed|quality|user),
    ``ckpt`` (filename), ``arch`` (base architecture). The studio KSampler supports
    the full scheduler list (standard + AYS SD1/SDXL/SVD + GITS), so there is no
    ``target`` parameter - the returned scheduler always matches the destination.
    """
    family = request.query.get("family", "")
    preset = request.query.get("preset", "balanced")
    ckpt = request.query.get("ckpt", "")
    arch = request.query.get("arch", "")
    # When the front-end can't supply a concrete family (no detected_family / family_override
    # wired), it sends "auto". The checkpoint metadata/filename carries the real family;
    # without a checkpoint, resolve to base instead of feeding "auto" to recommend() (which
    # would treat it as an unknown family and force the 6-step fallback).
    if not family or family == "auto":
        family = await asyncio.to_thread(detect_checkpoint_family, ckpt or "")
    try:
        rec = await asyncio.to_thread(
            _sampler_params, family, preset, ckpt or "", arch or "",
        )
        return web.json_response(rec)
    except Exception as e:
        logger.error("sampler params failed: %s", e)
        return web.json_response({"error": "Failed to recommend sampler params"}, status=500)


