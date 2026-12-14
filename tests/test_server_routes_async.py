"""The HTTP routes must not run blocking network/file work on the event loop."""

import asyncio
import json
import sys
import time
import types
from types import SimpleNamespace

if "server" not in sys.modules:
    _server = types.ModuleType("server")

    class _PromptServer:
        instance = SimpleNamespace(
            routes=SimpleNamespace(
                get=lambda *a, **k: (lambda fn: fn),
                post=lambda *a, **k: (lambda fn: fn),
            )
        )

    _server.PromptServer = _PromptServer
    sys.modules["server"] = _server

from comfyui_llm_prompt_studio import server_routes  # noqa: E402


class _Request:
    def __init__(self, payload=None, query=None, headers=None):
        self._payload = payload or {}
        self.query = query or {}
        self.headers = headers or {}

    async def json(self):
        return self._payload


def test_models_route_does_not_block_event_loop(monkeypatch):
    def slow_fetch(server_url, api_key=""):
        time.sleep(0.2)
        return ["model-a"]

    monkeypatch.setattr(server_routes, "fetch_models", slow_fetch)
    monkeypatch.setattr(server_routes, "cache_models", lambda *a, **k: None)

    async def scenario():
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(10):
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(ticker())
        response = await server_routes.llm_prompt_studio_models(
            _Request({"server_url": "http://localhost:1234/v1", "api_key": ""})
        )
        await task
        return json.loads(response.body), ticks

    body, ticks = asyncio.run(scenario())
    assert body == {"models": ["model-a"]}
    assert ticks >= 8

def test_model_class_cache_reinspects_replaced_file(tmp_path, monkeypatch):
    path = tmp_path / "face.pt"
    path.write_bytes(b"old")
    st = path.stat()
    disk = {"bbox:face.pt": {
        "names": [{"index": 0, "name": "old"}],
        "mtime": st.st_mtime,
        "mtime_ns": st.st_mtime_ns,
        "size": st.st_size,
    }}
    server_routes._MODEL_CLASS_CACHE.clear()
    monkeypatch.setattr(server_routes, "_safe_model_path", lambda *a: str(path))
    monkeypatch.setattr(server_routes, "_load_class_cache_file", lambda: disk)
    monkeypatch.setattr(server_routes, "_save_class_cache_file", lambda *a: None)
    try:
        assert server_routes._model_class_names("face.pt", "bbox") == [(0, "old")]
        # Replace the file under the same name. The mtime/size change must invalidate
        # the in-memory hit, not only the first (disk) lookup.
        path.write_bytes(b"replacement with a different size")
        st2 = path.stat()
        disk["bbox:face.pt"] = {
            "names": [{"index": 0, "name": "new"}],
            "mtime": st2.st_mtime,
            "mtime_ns": st2.st_mtime_ns,
            "size": st2.st_size,
        }
        assert server_routes._model_class_names("face.pt", "bbox") == [(0, "new")]
    finally:
        server_routes._MODEL_CLASS_CACHE.clear()
