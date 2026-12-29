"""Runs one picture's steps: {id: {"class_type": ..., "inputs": {name: value or [id, output number]}}}."""
import hashlib
import json

NODES = {}     # step name -> Node
MISSING = {    # steps the page can ask for that this engine can't do yet -> what to tell the user
    "TrainLoraNode": "Training a LoRA", "SaveGLB": "Image to 3D", "ASALabFaceCrop": "Fix face", "UltimateSDUpscale": "Upscale + redraw",
    "RemoveBackground": "Removing the background", "PCTextEncode": "Two people with their own prompts",
    "IPAdapterAdvanced": "Copying a face or style from a picture on SDXL", "ControlNetApplyAdvanced": "Following a sketch or pose on SDXL",
    "Flux2Scheduler": "Drawing with Klein", "EmptySD3LatentImage": "Drawing with Z-Image", "UNETLoader": "Drawing with Anima, Klein or Z-Image",
    "UnetLoaderGGUF": "Drawing with .gguf models", "DetailDaemonSamplerNode": "Extra detail",
}


class Interrupted(Exception):
    pass


class GraphError(Exception):
    """The steps can't run; .body is the answer in the shape the page shows."""
    def __init__(self, message, node_errors=None):
        super().__init__(message)
        self.body = {"error": {"type": "invalid_prompt", "message": message, "details": ""}, "node_errors": node_errors or {}}


class Node:
    def __init__(self, fn, output, choices, stamp, ready):
        self.fn, self.output, self.choices, self.stamp, self.ready = fn, output, choices, stamp, ready


def node(name, output=False, choices=None, stamp=None, ready=lambda: True):
    """Registers fn(job, **inputs) -> tuple of outputs. output: a step that saves something. choices: {input: () -> list}.
    stamp: inputs -> something that changes when a file the step reads has changed. ready: whether the engine in use can do it."""
    def add(fn):
        NODES[name] = Node(fn, output, choices or {}, stamp, ready)
        return fn
    return add


def find(name):
    n = NODES.get(name)
    return n if n and n.ready() else None


def is_link(v):
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


def _same(a, b):
    return str(a).replace("\\", "/") == str(b).replace("\\", "/")


def check(graph):
    """Raises GraphError when a step is unknown, isn't connected, or names a file or option that isn't there."""
    if not isinstance(graph, dict) or not graph or not all(isinstance(n, dict) and isinstance(n.get("inputs", {}), dict) for n in graph.values()):
        raise GraphError("No steps to run")
    unknown = {n.get("class_type") for n in graph.values() if not find(n.get("class_type"))}
    if unknown:
        what = next((text for k, text in MISSING.items() if k in unknown), None)
        raise GraphError(f"{what} isn't in Kōbō yet." if what
                         else "Kōbō can't do this yet: " + ", ".join(sorted(map(str, unknown))))
    if not any(NODES[n["class_type"]].output for n in graph.values()):
        raise GraphError("Nothing in this job saves a picture")
    errors = {}
    for i, n in graph.items():
        bad = []
        for k, v in n.get("inputs", {}).items():
            if is_link(v) and v[0] not in graph:
                bad.append({"message": "Not connected", "details": k})
        for k, get in NODES[n["class_type"]].choices.items():
            v = n.get("inputs", {}).get(k)
            if not is_link(v) and not any(_same(v, c) for c in get()):
                bad.append({"message": "Not found" if v else "Nothing picked", "details": f"{k}: {v}" if v else k})
        if bad:
            errors[i] = {"class_type": n["class_type"], "errors": bad}
    if errors:
        raise GraphError("This job can't run", errors)
    _order(graph)


def _order(graph):
    """Ids in an order where every step comes after the steps it uses, counting only what the saving steps need."""
    done, busy, order = set(), set(), []

    def visit(i):
        if i in done:
            return
        if i in busy:
            raise GraphError("These steps go round in a circle")
        busy.add(i)
        for v in graph[i].get("inputs", {}).values():
            if is_link(v):
                visit(v[0])
        done.add(i)
        order.append(i)
    for i, n in graph.items():
        if NODES[n["class_type"]].output:
            visit(i)
    return order


class Runner:
    """Runs jobs one after another and keeps the last job's results, so a second picture with only another seed doesn't
    load the model or read the prompt again."""
    def __init__(self):
        self.kept = {}

    def clear(self):
        self.kept.clear()

    def run(self, graph, job):
        keys, order = {}, _order(graph)
        for i in order:
            n, spec = graph[i], NODES[graph[i]["class_type"]]
            inputs = n.get("inputs", {})
            step = json.dumps([n["class_type"], spec.stamp(inputs) if spec.stamp else None,
                               sorted((k, ["link", keys[v[0]], v[1]] if is_link(v) else v) for k, v in inputs.items())])
            keys[i] = hashlib.sha256(step.encode()).hexdigest()
        # Let go of what this job doesn't use first: two checkpoints at once may not fit in memory.
        wanted = set(keys.values())
        self.kept = {k: v for k, v in self.kept.items() if k in wanted}
        for i in order:
            job.check()
            spec = NODES[graph[i]["class_type"]]
            if not spec.output and keys[i] in self.kept:
                continue
            job.executing(i)
            args = {k: self.kept[keys[v[0]]][v[1]] if is_link(v) else v for k, v in graph[i].get("inputs", {}).items()}
            self.kept[keys[i]] = spec.fn(job, **args)
