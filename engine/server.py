"""The web server: runs jobs one at a time, tells the page how they're going, and serves pictures and model lists.
The page sends each picture as a list of steps and hears about it on a WebSocket."""
import asyncio
import collections
import contextlib
import ipaddress
import json
import logging
import mimetypes
import os
import re
import socket
import struct
import threading
import time
import types
import uuid
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from . import graph, paths

VERSION = "0.1"
HISTORY = 1000   # finished jobs remembered until Kōbō closes
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}   # shown in the browser; anything else is only downloaded


class Queue:
    """Jobs waiting, running and done. The page's routes in ../__init__.py use it too."""
    def __init__(self):
        self.lock = threading.Condition()
        self.waiting, self.running, self.history = collections.deque(), None, collections.OrderedDict()
        self.flags, self.count = {}, 0

    def put(self, job):
        with self.lock:
            job.number, self.count = self.count, self.count + 1
            self.waiting.append(job)
            self.lock.notify()

    def get_tasks_remaining(self):
        with self.lock:
            return len(self.waiting) + (self.running is not None)

    def set_flag(self, name, value):
        with self.lock:
            self.flags[name] = value
            self.lock.notify()

    def get_history(self, prompt_id=None, max_items=None):
        with self.lock:
            if prompt_id is not None:
                return {prompt_id: self.history[prompt_id]} if prompt_id in self.history else {}
            items = list(self.history.items())
        return dict(items[-max_items:] if max_items else items)

    def delete(self, ids):
        with self.lock:
            gone = [j for j in self.waiting if j.id in ids]
            self.waiting = collections.deque(j for j in self.waiting if j.id not in ids)
        return gone

    def stop(self, prompt_id=None):
        """Stops the running job; with an id only if that's the one running."""
        with self.lock:
            if self.running and prompt_id in (None, self.running.id):
                self.running.stopped = True

    def next(self):
        """The next job, or the flags (free memory…) once nothing is waiting."""
        with self.lock:
            while not self.waiting and not self.flags:
                self.lock.wait()
            if self.waiting:
                self.running = self.waiting.popleft()
                return self.running, {}
            flags, self.flags = self.flags, {}
            return None, flags

    def finish(self, job, entry):
        with self.lock:
            self.running = None
            self.history[job.id] = entry
            while len(self.history) > HISTORY:
                self.history.popitem(last=False)


class Job:
    """One picture being made; the steps use it to report progress and to notice Stop."""
    def __init__(self, server, steps, client, extra):
        self.server, self.graph, self.client, self.extra = server, steps, client, extra
        self.id, self.number, self.stopped, self.outputs, self.node = str(uuid.uuid4()), 0, False, {}, None

    def entry(self):
        return [self.number, self.id, self.graph, self.extra, []]

    def send(self, kind, **data):
        self.server.send(kind, {"prompt_id": self.id, **data}, self.client)

    def check(self):
        if self.stopped:
            raise graph.Interrupted()

    def executing(self, node):
        self.node = node
        self.send("executing", node=node, display_node=node)

    def progress(self, value, total):
        self.check()
        self.send("progress", value=value, max=total, node=self.node)

    def preview(self, jpeg):
        self.server.send_bytes(struct.pack(">II", 1, 1) + jpeg, self.client)

    def saved(self, images):
        self.outputs[self.node] = {"images": images}
        self.send("executed", node=self.node, display_node=self.node, output={"images": images})


INSTANCE = None   # the server in use, for the routes in ../__init__.py
ABILITIES = {"engines": ["sdxl", "sd15"], "off": ["3d", "train"]}   # what the page offers: model types, and tabs it hides


def lora_family(layers):
    """The model type a LoRA fits, from its layers: {name: {"shape": ...}}."""
    for name, about in layers.items():
        if re.search(r"(?:^|[._])blocks[._]\d+[._](?:cross|self)_attn[._](?:[qkv]|output)_proj\.", name):
            return "anima"
        if re.search(r"(?:down|up|input|output|mid|middle)_blocks?[._].*attn2[._]to_k\.lora_(?:down|A)\.", name):   # as wide as the model's text encoders
            return {768: "sd15", 2048: "sdxl"}.get(about["shape"][-1])
    return None


class Server:
    """The web server. ../__init__.py adds its own routes to .routes and .app.middlewares."""
    def __init__(self, port=8188, listen="127.0.0.1", names=()):
        self.abilities = ABILITIES
        self.port, self.listen, self.names = port, listen, {n.lower() for n in names}
        self.routes, self.prompt_queue, self.handlers = web.RouteTableDef(), Queue(), []
        self.app = types.SimpleNamespace(middlewares=[])
        self.sockets, self.loop, self.runner, self.engine = {}, None, graph.Runner(), None

    def add_on_prompt_handler(self, fn):
        self.handlers.append(fn)

    # ---------- messages to the page ----------
    def send(self, kind, data, client=None):
        self._push(client, lambda ws: ws.send_str(json.dumps({"type": kind, "data": data})))

    def send_bytes(self, data, client=None):
        self._push(client, lambda ws: ws.send_bytes(data))

    def _push(self, client, send):
        async def go():
            for ws in [self.sockets[client]] if client in self.sockets else list(self.sockets.values()) if client is None else []:
                with contextlib.suppress(ConnectionError, RuntimeError):   # that page has just been closed
                    await send(ws)
        if self.loop:
            with contextlib.suppress(RuntimeError):   # the server is shutting down
                asyncio.run_coroutine_threadsafe(go(), self.loop)

    def status(self):
        return {"status": {"exec_info": {"queue_remaining": self.prompt_queue.get_tasks_remaining()}}}

    # ---------- the worker ----------
    def work(self):
        """Runs jobs for ever, in a thread of its own."""
        while True:
            job, flags = self.prompt_queue.next()
            if job is None:
                if flags.get("unload_models") or flags.get("free_memory"):
                    self.forget()
                continue
            self.run(job)

    def forget(self):
        self.runner.clear()
        if self.engine:
            self.engine.free()

    def run(self, job):
        messages, state = [], "success"

        def tell(kind, **data):
            messages.append([kind, {"prompt_id": job.id, "timestamp": int(time.time() * 1000), **data}])
            job.send(kind, **data)
        tell("execution_start")
        try:
            self.runner.run(job.graph, job)
        except graph.Interrupted:
            state = "error"
            tell("execution_interrupted", node_id=job.node)
        except Exception as e:
            state = "error"
            logging.exception("[Kobo] a picture failed")
            self.runner.clear()   # nothing half-made is kept for the next one
            if self.engine:
                e = self.engine.explain(e)
            tell("execution_error", node_id=job.node, node_type=job.graph.get(job.node, {}).get("class_type"),
                 exception_type="" if type(e) is ValueError else type(e).__name__, exception_message=str(e))
        self.prompt_queue.finish(job, {"prompt": job.entry(), "outputs": job.outputs,
                                       "status": {"status_str": state, "completed": state == "success", "messages": messages}})
        if state == "success":
            tell("execution_success")
        job.send("executing", node=None)
        self.send("status", self.status())

    # ---------- the web app ----------
    def own_address(self, host):
        """Is this Host header an address of this PC? A web site that points its own name at this PC gets no answer."""
        try:
            name = (urlsplit("//" + host).hostname or "").lower()
        except ValueError:
            return False
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            pc = socket.gethostname().lower()
            return name in {"localhost", pc, pc.split(".")[0], pc.split(".")[0] + ".local"} | self.names

    @web.middleware
    async def guard(self, request, handler):
        """Only Kōbō's own page may use this server from a browser, not other web sites open on the same PC."""
        origin = request.headers.get("Origin")
        if not self.own_address(request.host):
            return web.json_response({"error": f"Kōbō doesn't answer to the name {request.host[:100]}. Start it with --name to allow it."}, status=403)
        if (origin is not None and urlsplit(origin).netloc.lower() != request.host.lower()) or \
                (request.method != "GET" and request.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none")):
            return web.json_response({"error": "Requests from other web sites aren't allowed"}, status=403)
        return await handler(request)

    def build(self, web_dir, page):
        app = web.Application(middlewares=[self.guard, *self.app.middlewares], client_max_size=200 * 2**20)
        r = web.RouteTableDef()
        for name in ("ws", "prompt", "queue", "history", "view", "upload", "models", "object_info", "metadata", "interrupt", "free", "stats"):
            getattr(self, "add_" + name)(r)
        app.add_routes(r)
        app.add_routes(self.routes)

        async def home(request):
            raise web.HTTPFound("/kobo")
        app.router.add_get("/", home)
        app.router.add_static(page.rsplit("/", 1)[0] + "/", web_dir)

        async def start(app):
            self.loop = asyncio.get_running_loop()
            threading.Thread(target=self.work, name="kobo-drawing", daemon=True).start()

        async def stop(app):
            self.prompt_queue.stop()
            for ws in list(self.sockets.values()):
                await ws.close()
        app.on_startup.append(start)
        app.on_shutdown.append(stop)
        return app

    def add_ws(self, r):
        @r.get("/ws")
        async def ws(request):
            sock = web.WebSocketResponse(heartbeat=30)
            await sock.prepare(request)
            client = request.query.get("clientId") or uuid.uuid4().hex
            old, self.sockets[client] = self.sockets.get(client), sock
            if old is not None:
                await old.close()
            await sock.send_json({"type": "status", "data": {**self.status(), "sid": client}})
            try:
                async for msg in sock:
                    if msg.type == WSMsgType.ERROR:
                        break
            finally:
                if self.sockets.get(client) is sock:
                    del self.sockets[client]
            return sock

    def add_prompt(self, r):
        @r.post("/prompt")
        async def prompt(request):
            body = await _json(request)
            for fn in self.handlers:
                body = fn(body)
            steps = body.get("prompt")
            try:
                await asyncio.get_running_loop().run_in_executor(None, graph.check, steps)   # lists model folders
            except graph.GraphError as e:
                return web.json_response(e.body, status=400)
            job = Job(self, steps, body.get("client_id"), body.get("extra_data") or {})
            self.prompt_queue.put(job)
            self.send("status", self.status())
            return web.json_response({"prompt_id": job.id, "number": job.number, "node_errors": {}})

    def add_queue(self, r):
        @r.get("/queue")
        async def queue(request):
            q = self.prompt_queue
            with q.lock:
                return web.json_response({"queue_running": [q.running.entry()] if q.running else [], "queue_pending": [j.entry() for j in q.waiting]})

        @r.post("/queue")
        async def change(request):
            body = await _json(request)
            with self.prompt_queue.lock:
                ids = [j.id for j in self.prompt_queue.waiting] if body.get("clear") else body.get("delete") or []
            self.prompt_queue.delete(set(map(str, ids)))
            self.send("status", self.status())
            return web.json_response({})

    def add_history(self, r):
        @r.get("/history")
        async def history(request):
            n = request.query.get("max_items", "")
            return web.json_response(self.prompt_queue.get_history(max_items=int(n) if n.isdigit() else None))

        @r.get("/history/{id}")
        async def one(request):
            return web.json_response(self.prompt_queue.get_history(prompt_id=request.match_info["id"]))

    def add_view(self, r):
        @r.get("/view")
        async def view(request):
            q = request.query
            root = paths.get_directory_by_type(q.get("type", "output"))
            path = root and q.get("filename") and paths.inside(root, q.get("subfolder", ""), q["filename"])
            if not path or not os.path.isfile(path):
                return web.Response(status=404)
            name, shown = os.path.basename(path), os.path.splitext(path)[1].lower() in PICTURES
            headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache",
                       "Content-Type": (mimetypes.guess_type(path)[0] if shown else None) or "application/octet-stream"}
            if not shown or q.get("download"):
                headers["Content-Disposition"] = 'attachment; filename="' + re.sub(r'[^\w .()\[\]+-]', "_", name, flags=re.A) + '"'
            return web.FileResponse(path, headers=headers)

    def add_upload(self, r):
        @r.post("/upload/image")
        async def upload(request):
            form = await request.post()
            up = form.get("image")
            if not isinstance(up, web.FileField):
                return web.json_response({"error": "No picture in this upload"}, status=400)
            name = os.path.basename((up.filename or "").replace("\\", "/"))
            kind = form.get("type") if form.get("type") in ("input", "temp", "output") else "input"
            sub = str(form.get("subfolder") or "")
            folder = paths.inside(paths.get_directory_by_type(kind), sub)
            if not name or not folder or os.path.splitext(name)[1].lower() not in PICTURES:
                return web.json_response({"error": "Only .png, .jpg, .webp and .gif pictures can be used"}, status=400)
            data = up.file.read()

            def write():
                os.makedirs(folder, exist_ok=True)
                stem, ext = os.path.splitext(name)
                out, n = name, 1
                while form.get("overwrite") not in ("true", "1") and os.path.exists(os.path.join(folder, out)):
                    with open(os.path.join(folder, out), "rb") as f:
                        if f.read() == data:
                            return out   # the same picture again
                    out, n = f"{stem} ({n}){ext}", n + 1
                with open(os.path.join(folder, out), "wb") as f:
                    f.write(data)
                return out
            return web.json_response({"name": await asyncio.get_running_loop().run_in_executor(None, write), "subfolder": sub, "type": kind})

    def add_models(self, r):
        @r.get("/models/{kind}")
        async def models(request):
            kind = request.match_info["kind"]
            if not re.fullmatch(r"\w+", kind):
                return web.json_response([], status=404)
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, paths.get_filename_list, kind))

    def add_object_info(self, r):
        @r.get("/object_info/{name}")
        async def info(request):
            spec = graph.find(request.match_info["name"])
            if not spec:
                return web.json_response({})   # the page hides what isn't there
            need = {k: [list(get())] for k, get in spec.choices.items()}
            return web.json_response({request.match_info["name"]: {"input": {"required": need}, "output_node": spec.output}})

    def add_metadata(self, r):
        """The training notes in a LoRA, with "kobo_family" when its layers tell which model type it's for: not every trainer notes that."""
        @r.get("/view_metadata/{kind}")
        async def metadata(request):
            path = paths.get_full_path(request.match_info["kind"], request.query.get("filename", ""))
            if not path or not path.lower().endswith(".safetensors"):
                return web.Response(status=404)

            def read():
                with open(path, "rb") as f:
                    size = struct.unpack("<Q", f.read(8))[0]
                    head = json.loads(f.read(size)) if size < 100_000_000 else {}
                meta, family = head.pop("__metadata__", None) or {}, lora_family(head)
                return meta | {"kobo_family": family} if family else meta
            try:
                meta = await asyncio.get_running_loop().run_in_executor(None, read)
            except (OSError, ValueError, struct.error, TypeError, AttributeError, LookupError):   # not a whole file
                meta = None
            return web.json_response(meta) if meta else web.Response(status=404)

    def add_interrupt(self, r):
        @r.post("/interrupt")
        async def interrupt(request):
            body = await _json(request) if request.can_read_body else {}
            self.prompt_queue.stop(body.get("prompt_id"))
            return web.json_response({})

    def add_free(self, r):
        @r.post("/free")
        async def free(request):
            self.prompt_queue.set_flag("unload_models", True)
            return web.json_response({})

    def add_stats(self, r):
        @r.get("/system_stats")
        async def stats(request):
            return web.json_response({"system": {"kobo_version": VERSION}, "devices": self.engine.devices() if self.engine else []})


async def _json(request):
    """The JSON body as a dict. Plain form posts from other sites never get this far."""
    if request.content_type != "application/json":
        raise web.HTTPBadRequest(text=json.dumps({"error": "Bad request"}), content_type="application/json")
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text=json.dumps({"error": "Bad request"}), content_type="application/json")
    return body
