"""Loads Kōbō without ComfyUI: a stand-in folder_paths, server and torch, and a temporary user / output folder."""
import importlib.util
import os
import sys
import tempfile
import types
from unittest.mock import MagicMock

from aiohttp import web

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = tempfile.TemporaryDirectory(prefix="kobo-tests-")


def _folder(name):
    path = os.path.join(BASE.name, name)
    os.makedirs(path, exist_ok=True)
    return path


def load():
    """The package, imported once under the name "kobo" (the repo's folder name needn't be a Python name)."""
    if "kobo" in sys.modules:
        return sys.modules["kobo"]
    for m in ("torch", "torch.nn", "torch.nn.functional", "safetensors", "safetensors.torch", "comfy", "comfy.utils", "comfy.cli_args",
              "comfy_api", "comfy_api.latest", "comfy_extras", "comfy_extras.nodes_save_3d"):
        sys.modules[m] = MagicMock()
    fp = types.ModuleType("folder_paths")
    fp.models_dir = _folder("models")
    for kind in ("user", "output", "input", "temp"):
        setattr(fp, f"get_{kind}_directory", lambda kind=kind: _folder(kind))
    fp.get_directory_by_type = lambda t: _folder(t) if t in ("output", "input", "temp") else None
    fp.get_folder_paths = lambda k: [_folder(os.path.join("models", k))]
    fp.get_filename_list = lambda k: []
    fp.get_full_path = lambda k, n: None
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(
        routes=web.RouteTableDef(), app=web.Application(), prompt_queue=MagicMock(), add_on_prompt_handler=lambda f: None))
    sys.modules.update(folder_paths=fp, server=server)
    spec = importlib.util.spec_from_file_location("kobo", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO])
    mod = sys.modules["kobo"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def app():
    """A fresh aiohttp app with all of Kōbō's routes (an app only runs in one event loop, and every test has its own)."""
    load()
    ps = sys.modules["server"].PromptServer.instance
    out = web.Application(middlewares=list(ps.app.middlewares))
    out.add_routes(ps.routes)
    return out


def app_js():
    with open(os.path.join(REPO, "web", "app.js"), encoding="utf-8") as f:
        return f.read()
