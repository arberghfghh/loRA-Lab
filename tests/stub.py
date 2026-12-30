"""Loads Kōbō with a stand-in for PyTorch, and a temporary folder for models, pictures and saved data."""
import os
import sys
import tempfile
from unittest.mock import MagicMock

from aiohttp import web

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import kobo_app

BASE = tempfile.TemporaryDirectory(prefix="kobo-tests-")


def load():
    """The package, imported once under the name "kobo" (the repo's folder name needn't be a Python name)."""
    if "kobo" in sys.modules:
        return sys.modules["kobo"]
    for m in ("torch", "torch.nn", "torch.nn.functional", "safetensors", "safetensors.torch"):
        sys.modules[m] = MagicMock()
    kobo_app.engine_module("paths").setup(BASE.name)
    server = kobo_app.engine_module("server")
    server.INSTANCE = server.Server()
    return kobo_app.package()


def app():
    """A fresh aiohttp app with all of Kōbō's routes (an app only runs in one event loop, and every test has its own)."""
    load()
    s = kobo_app.engine_module("server").INSTANCE
    out = web.Application(middlewares=list(s.app.middlewares))
    out.add_routes(s.routes)
    return out


def app_js():
    with open(os.path.join(REPO, "web", "app.js"), encoding="utf-8") as f:
        return f.read()
