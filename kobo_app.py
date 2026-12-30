"""Starts Kōbō:  python kobo_app.py

It keeps models, pictures and everything you save in one folder: Kobo in your home folder, or the one --data names."""
import argparse
import importlib
import importlib.util
import logging
import os
import socket
import subprocess
import sys
import threading
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
RESTART = 75   # the ↻ Restart button ends the server with this code


def options():
    p = argparse.ArgumentParser(prog="kobo_app.py", description="Kōbō: draw pictures on your own computer")
    p.add_argument("--data", help="folder for models, pictures and saved data (default: Kobo in your home folder)")
    p.add_argument("--models", help="models folder, when it isn't inside --data")
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS", help="0.0.0.0 lets phones and other PCs on your network open Kōbō (default: this PC only)")
    p.add_argument("--name", action="append", default=[], help="another name this PC is opened by, e.g. in Tailscale")
    p.add_argument("--cpu", action="store_true", help="draw without the graphics card (very slow)")
    p.add_argument("--vram", type=float, metavar="GB", help="memory of the graphics card, when Kōbō gets it wrong (it's shown at the start; not used with PyTorch)")
    p.add_argument("--card", metavar="NAME", help='the graphics card to draw on with stable-diffusion.cpp, such as "RX 580" (default: the one with the most memory, then the fastest)')
    p.add_argument("--no-browser", action="store_true", help="don't open the page")
    return p.parse_args()


def package(name="kobo"):
    """This folder as a package called "kobo", whatever the folder's own name."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "__init__.py"), submodule_search_locations=[HERE])
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def engine_module(name):
    """engine/<name>.py. A package of its own, because the rest of Kōbō can only be imported once there's a server."""
    if "kobo_engine" not in sys.modules:
        spec = importlib.util.spec_from_file_location("kobo_engine", os.path.join(HERE, "engine", "__init__.py"),
                                                      submodule_search_locations=[os.path.join(HERE, "engine")])
        sys.modules["kobo_engine"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["kobo_engine"])
    return importlib.import_module("kobo_engine." + name)


def drawing_engine(cpu=False, vram=None, card=None):
    """PyTorch on newer NVIDIA cards and Macs, stable-diffusion.cpp on other cards when it's there, otherwise PyTorch on the processor.
    With stable-diffusion.cpp there, naming a card picks it over PyTorch."""
    own, nvidia, vulkan = engine_module("sd").Engine(cpu), engine_module("nvidia"), engine_module("vulkan")
    gpu = own.device.type == "cuda"
    if cpu or own.device.type == "mps" or gpu and nvidia.half() and not card:
        return own
    folder = os.path.join(engine_module("paths").base, vulkan.FOLDER)
    os.makedirs(folder, exist_ok=True)
    program = vulkan.find()
    try:
        if program:
            return vulkan.Engine(program, vram, card)
        steps = f"download stable-diffusion.cpp for Vulkan from {vulkan.PAGE}\n       and unpack it into {folder}, then start Kōbō again. README.md has the steps."
        if not gpu:
            logging.warning("[Kobo] PyTorch can't draw on this PC's graphics card, so Kōbō uses the processor: minutes per picture.\n"
                            "       With an NVIDIA RTX card, do step 2 of the install in README.md again.\n"
                            "       For an AMD, Intel or older NVIDIA card (GTX), %s", steps)
        elif card:
            logging.warning("[Kobo] --card only works with stable-diffusion.cpp. To use it, %s", steps)
        else:   # drawing at half precision gives black pictures
            logging.warning("[Kobo] This card needs twice the memory with PyTorch. If that's too much, %s", steps)
    except vulkan.Unusable as e:
        logging.warning("[Kobo] The graphics card can't be used with stable-diffusion.cpp: %s\n       Drawing %s.", e, "with PyTorch instead" if gpu else "on the processor instead, which takes minutes per picture")
    return own


def make_app(data=None, models=None, port=8188, listen="127.0.0.1", names=(), cpu=False, vram=None, card=None):
    """(web app, server): the whole of Kōbō, ready to run."""
    paths = engine_module("paths")
    paths.setup(data, models)
    engine_module("graph")
    server = engine_module("server")
    s = server.Server(port, listen, names)
    server.INSTANCE = s   # the package adds its routes to this one
    package()
    nodes = engine_module("nodes")
    s.engine = nodes.ENGINE = drawing_engine(cpu, vram, card)
    s.abilities = {**s.abilities, "engines": s.engine.engines}
    nodes.VERSION = server.VERSION
    return s.build(os.path.join(HERE, "web"), "/extensions/" + os.path.basename(HERE) + "/index.html"), s


def serve(o):
    if sys.version_info < (3, 11):
        sys.exit(f"Kōbō needs Python 3.11 or newer; this is {sys.version.split()[0]}.")
    needed = ("aiohttp", "torch", "diffusers", "transformers", "peft", "accelerate", "spandrel", "scipy", "PIL", "numpy", "safetensors")
    missing = [m for m in needed if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit("Kōbō needs a few Python packages first (missing: " + ", ".join(missing) + ").\nInstall them with:  "
                 f'"{sys.executable}" -m pip install -r "{os.path.join(HERE, "requirements-app.txt")}"')
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1" if o.listen in ("0.0.0.0", "::") else o.listen, o.port)) == 0:
            sys.exit(f"Something is already running on port {o.port} (Kōbō itself?). Close it, or start Kōbō with --port {o.port + 1}.")
    from aiohttp import web
    app, s = make_app(o.data, o.models, o.port, o.listen, o.name, o.cpu, o.vram, o.card)
    url = f"http://{'127.0.0.1' if o.listen in ('0.0.0.0', '::') else o.listen}:{o.port}/kobo"
    logging.info("[Kobo] drawing on: %s", s.engine.devices()[0]["name"])
    logging.info("[Kobo] models and pictures: %s", engine_module("paths").base)
    logging.info("[Kobo] open %s", url)
    if not o.no_browser and os.environ.get("KOBO_RESTARTED") != "1":
        threading.Timer(1.5, webbrowser.open, [url]).start()
    web.run_app(app, host=o.listen, port=o.port, print=None)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    if os.environ.get("LORALAB_LAUNCHER") == "1":
        return serve(options())
    # The server runs in a process of its own, so ↻ Restart can start it afresh with the newest code.
    options()   # a wrong option is reported once, here
    env = {**os.environ, "LORALAB_LAUNCHER": "1"}
    while True:
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env=env)
        while True:
            try:
                code = child.wait()
                break
            except KeyboardInterrupt:   # Ctrl+C reaches the server too: let it finish
                continue
        if code != RESTART:
            return sys.exit(code)
        env["KOBO_RESTARTED"] = "1"


if __name__ == "__main__":
    main()
