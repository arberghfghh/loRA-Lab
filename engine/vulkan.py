"""Drawing on graphics cards sd.py can't use: AMD ones, also old (RX 400/500, Vega), and Intel's, through
stable-diffusion.cpp's program sd-cli (MIT, https://github.com/leejet/stable-diffusion.cpp). The user downloads it; Kōbō starts it
once per picture. Its other program, a server, isn't used: any web site open on the same PC could give it orders.

sd-cli goes from prompt to finished picture in one run, so the steps before it only note what's wanted, and the picture is
drawn when VAEDecode asks for it."""
import atexit
import glob
import io
import json
import logging
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import tempfile
import threading

import torch
from PIL import Image

from . import nodes, paths, sampling, text

GB = 2 ** 30
FOLDER = "sdcpp"   # in the data folder: where the user unpacks the program
PAGE = "https://github.com/leejet/stable-diffusion.cpp/releases"
DESKTOP = 1.2      # GB of graphics memory left for Windows and the browser
VAE_WORK = 6656    # bytes of graphics memory the VAE needs per pixel (measured: 104 MB for 128 x 128)
NO_CARD = "No devices found"   # what sd-cli says before it goes on without a graphics card
NEEDED = {"--sigmas", "--diffusion-fa", "--offload-to-cpu", "--vae-tiling", "--lora-model-dir", "--lora-apply-mode", "--max-vram"}
PROJECTION = "conditioner.embedders.1.model.text_projection"
SAMPLERS = {"euler": "euler", "euler_ancestral": "euler_a", "heun": "heun", "dpmpp_2s_ancestral": "dpm++2s_a", "dpmpp_2m": "dpm++2m",
            "er_sde": "er_sde", "lcm": "lcm", "ddim": "euler"}


class OutOfMemory(ValueError):
    pass


class Unusable(Exception):
    """This PC can't draw this way; the text says why."""


def find(folder=None):
    """The sd-cli program in Kōbō's data folder, however deep it was unpacked, or one installed on the PC."""
    name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    found = glob.glob(os.path.join(glob.escape(folder or os.path.join(paths.base, FOLDER)), "**", name), recursive=True)
    found = max(found, key=os.path.getmtime) if found else shutil.which("sd-cli")
    return found and os.path.abspath(found)


def card():
    """(name, bytes of memory) of the biggest graphics card, or None when the system doesn't say."""
    cards = []
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}") as root:
                for i in range(winreg.QueryInfoKey(root)[0]):
                    try:
                        with winreg.OpenKey(root, winreg.EnumKey(root, i)) as k:
                            cards.append((str(winreg.QueryValueEx(k, "DriverDesc")[0]), int(winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0])))
                    except (OSError, ValueError, TypeError):   # not a card, or one that shares the PC's memory
                        continue
        else:
            for f in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
                with open(f) as x:
                    cards.append(("Graphics card", int(x.read())))
    except (OSError, ValueError):
        pass
    return max(cards, key=lambda c: c[1], default=None)


def ended(code):
    """Why the program couldn't even start, from Windows' own codes; None when it just reported an error."""
    code &= 0xFFFFFFFF
    if code == 0xC0000135:
        return "Windows is missing Microsoft's Visual C++ files. Install https://aka.ms/vs/17/release/vc_redist.x64.exe and start Kōbō again."
    if code == 0xC000001D:
        return "this processor is too old for that download of stable-diffusion.cpp."
    return None


def tensors(path):
    """{name: shape} of a model file, read without loading it."""
    if path.lower().endswith(".safetensors"):
        with open(path, "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        return {k: v["shape"] for k, v in head.items() if k != "__metadata__"}
    if path.lower().endswith((".ckpt", ".pt", ".pth", ".bin")):
        d = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        return {k: list(v.shape) for k, v in d.get("state_dict", d).items() if hasattr(v, "shape")}
    raise ValueError(f"{os.path.basename(path)}: only .safetensors and .ckpt files work on this graphics card so far.")


def one_tensor(path, name):
    if path.lower().endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            return f.get_tensor(name)
    d = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return d.get("state_dict", d)[name]


def file_arg(path):
    """A file as the program gets it: seen from the data folder it runs in, so the folder's own name doesn't matter."""
    try:
        path = os.path.relpath(path, paths.base)
    except ValueError:   # another drive
        pass
    if os.name == "nt" and not path.isascii():
        raise ValueError(f"{os.path.basename(path)}: rename this file (or the folder it's in) so it only has plain letters like a-z. "
                         "The drawing program for this graphics card can't open it otherwise.")
    return path.replace("\\", "/")


def prompt_arg(prompt):
    """The prompt written so that sd-cli gives every part the same weight as Kōbō's own engine does. In sd-cli [ ] weaken
    words, BREAK starts a new part, "\\)" keeps its backslash, and <lora:…> loads a file; none of that is wanted from a prompt."""
    out = ""
    for part, weight in text.weighted(prompt.replace("\0", "")):
        part = re.sub(r"[\[\]]", "", part).replace("<lora:", "< lora:").replace("BREAK", "break")
        part = re.sub(r"(:[+-]?[.\d]+)\)", r"\1 )", part).replace("(", "\\(")
        if weight == 1:
            out += part
        elif ")" in part:   # would end the weighted part too early
            out += "".join(p if p == ")" else f"({p}:{weight:.3f})" for p in re.split(r"(\))", part) if p.strip())
        else:
            out += f"({part}:{weight:.3f})"
    return out


class Engine:
    """Has what nodes.py and server.py use of sd.Engine."""
    samplers = list(SAMPLERS)
    device = torch.device("cpu")   # for the steps that still use PyTorch

    def __init__(self, program, memory=None):
        """memory: GB on the graphics card, when the user says so."""
        self.program, self.checkpoint, self.running = program, None, None
        try:
            r = subprocess.run([program, "--help"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Unusable(f"{program} doesn't start: {e}") from e
        self.options = set(re.findall(r"--[a-z][\w-]*", r.stdout.decode("utf-8", "replace")))
        if not self.options:
            raise Unusable(ended(r.returncode) or f"{program} ended with code {r.returncode}")
        if not NEEDED <= self.options:
            raise Unusable(f"this stable-diffusion.cpp has no {', '.join(sorted(NEEDED - self.options))}. Download another version from {PAGE}")
        name, size = card() or ("Graphics card", 4 * GB)
        self.name, self.memory = name, memory or max(1, round(size / GB, 1))
        self.budget = max(1.0, self.memory - DESKTOP)
        atexit.register(self.stop)

    def devices(self):
        return [{"name": f"{self.name} ({self.memory:g} GB, Vulkan)", "type": "vulkan", "vram_total": int(self.memory * GB)}]

    def load(self, path):
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        if not self.checkpoint or self.checkpoint.key != key:
            self.checkpoint = Checkpoint(self, path, key)
        return self.checkpoint

    def vae(self, path, name):
        return Vae(self, path)

    def free(self):
        self.checkpoint = None   # nothing stays on the card between pictures

    def bring(self, module, work):
        return True

    def explain(self, e):
        return e

    def stop(self):
        p = self.running
        if p and p.poll() is None:
            p.kill()

    # ---------- running it ----------
    def flag(self, *args):
        """Options that make it nicer but that an older or newer version may not have."""
        return list(args) if args[0] in self.options else []

    def run(self, job, args, on_line=lambda line: None, watch=lambda: None):
        """Runs sd-cli and returns what it wrote; raises when it fails. Stops it as soon as the job is stopped."""
        job.check()
        lines, new = [], queue.Queue()
        self.running = p = subprocess.Popen([self.program, *args], cwd=paths.base, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        def read():   # progress bars end in \r, not in \n
            rest = b""
            while part := p.stdout.read1(65536):
                *whole, rest = re.split(rb"[\r\n]", rest + part)
                for w in whole:
                    new.put(w.decode("utf-8", "replace"))
            new.put(rest.decode("utf-8", "replace"))
            new.put(None)
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while True:
                job.check()
                watch()
                try:
                    line = new.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                if line.strip():
                    lines.append(line)
                    on_line(line)
            code = p.wait()
        finally:
            self.stop()
            p.wait()
            reader.join()
            p.stdout.close()
        log = "\n".join(lines)
        if NO_CARD in log:   # it went on without the card, very slowly
            raise ValueError("The graphics driver has no Vulkan. Install the newest driver for your card from its maker's site, then try again.")
        if code:
            logging.info("[Kobo] sd-cli ended with code %s:\n%s", code, "\n".join(x for x in lines if "|" not in x)[-4000:])
            if re.search(r"OutOf(?:Device|Host)Memory|[Ff]ailed to allocate|alloc\w* .*failed|allocation .*failed", log):
                raise OutOfMemory("The graphics card ran out of memory. Try a smaller picture, or close other programs that use the graphics card.")
            raise ValueError(self.reason(code, log))
        return log

    def reason(self, code, log):
        if ended(code):
            return "Drawing couldn't start: " + ended(code)
        if "DeviceLost" in log:
            return "The graphics driver stopped working in the middle of the picture. Try a smaller picture; if it happens again, install the newest driver."
        errors = re.findall(r"\[ERROR\].*? - +(.+)", log)
        return "Drawing failed: " + (errors[-1].strip()[:300] if errors else f"sd-cli ended with code {code}. Kōbō's window shows more.")

    # ---------- upscaling ----------
    def upscale(self, job, path, images):
        """4x with a Real-ESRGAN model."""
        big = []
        with tempfile.TemporaryDirectory(prefix="draw-", dir=paths.get_temp_directory()) as tmp:
            for i, im in enumerate(nodes.to_images(images)):
                job.progress(i, len(images))
                a, b = os.path.join(tmp, "in.png"), os.path.join(tmp, "out.png")
                im.convert("RGB").save(a)

                def step(line):
                    m = re.search(r"\| (\d+)/(\d+) - .*(?:it/s|s/it)", line)
                    if m:
                        job.progress(int(m[1]) + i * int(m[2]), int(m[2]) * len(images))
                self.run(job, ["-M", "upscale", "--upscale-model", file_arg(path), "-i", file_arg(a), "-o", file_arg(b), "--offload-to-cpu"], step)
                big.append(read(b))
                os.remove(b)
        return torch.cat(big)


def read(path):
    try:
        with Image.open(path) as im:
            return nodes.to_tensor(im.convert("RGB"))
    except OSError as e:
        raise ValueError("Drawing failed: the drawing program didn't save a picture.") from e


class Checkpoint:
    def __init__(self, engine, path, key):
        self.engine, self.path, self.key, self.name = engine, path, key, os.path.basename(path)
        names = tensors(path)
        self.turn = PROJECTION in names
        if "conditioner.embedders.1.model.ln_final.weight" in names:
            self.family = "sdxl"
        elif any(k.startswith("cond_stage_model.transformer.") for k in names):
            self.family = "sd15"
        else:
            raise ValueError(f"{self.name} isn't an SD 1.5 or SDXL checkpoint, the only kinds Kōbō can load so far.")
        if names.get("model.diffusion_model.input_blocks.0.0.weight", [0, 0])[1] != 4:
            raise ValueError(f"{self.name} is an inpainting or other special checkpoint, which Kōbō can't use yet.")
        # sd-cli always counts its steps along SD's ordinary noise levels, also for models trained up to pure noise.
        self.noise = sampling.Noise(v_prediction="v_pred" in names)
        self.vae = Vae(engine, None if any("decoder.conv_out.weight" in k for k in names) else "", self.name)
        self.type = "f16"
        if self.family == "sdxl" and memory_of_pc() < 12 * GB:   # needs 6.5 GB of it uncompressed, 3.9 GB like this
            self.type = "q8_0"

    def encode(self, prompt, loras, skip):
        # sd-cli leaves out an empty text on SDXL instead of reading it as one, which gives another picture.
        return {"prompt": prompt_arg(prompt) or " ", "loras": loras, "skip": skip}

    def sample(self, job, loras, positive, negative, latent, seed, cfg, sampler, sigmas, add_noise=True):
        if len(sigmas) < 2:
            return latent
        if not add_noise:
            raise ValueError("Drawing without new noise doesn't work on this graphics card.")
        if any(a != b for _, a, b in loras) or any(c["loras"] != loras for c in (positive, negative)):
            raise ValueError("On this graphics card a LoRA needs the same strength for the picture and the prompt.")
        for path, *_ in loras:
            check_lora(path)
        return {"wanted": dict(loras=loras, positive=positive, negative=negative, latent=latent, seed=seed, cfg=cfg, sampler=sampler,
                               sigmas=[float(s) for s in sigmas]), "checkpoint": self}

    def draw(self, job, vae, **wanted):
        e = self.engine
        while True:
            try:
                return self.try_draw(job, vae, **wanted)
            except OutOfMemory:
                if e.budget <= 1:
                    raise
                e.budget = max(1.0, e.budget * 0.6)   # also for the next pictures
                logging.info("[Kobo] The graphics card ran out of memory. Trying again in smaller parts (%.1f GB).", e.budget)

    def projection(self, path):
        """SDXL's text projection in a file of its own, turned the way sd-cli uses it: it reads the one in the checkpoint
        the wrong way round, which draws another picture than the prompt should give."""
        from safetensors.torch import save_file
        save_file({"text_projection.weight": one_tensor(self.path, PROJECTION).T.contiguous().clone()}, path)

    def try_draw(self, job, vae, loras, positive, negative, latent, seed, cfg, sampler, sigmas):
        e, f = self.engine, "{:.6g}".format
        start = None if "samples" in latent else vae.decode(latent, job)
        count = len(latent["samples"]) if start is None else 1
        h, w = (d * 8 for d in latent["samples"].shape[-2:]) if start is None else start.shape[1:3]
        # It only draws sizes that divide by 64: draw a little more and cut it off.
        width, height = (math.ceil(d / 64) * 64 for d in (w, h))
        pixels, steps = width * height, len(sigmas) - 1
        root = paths.get_folder_paths("loras")[0]
        budget = e.budget
        # Working a LoRA into the model takes as much graphics memory as the layers it changes: too much for SDXL on small cards.
        # There it's added layer by layer while drawing instead, and stays on the card next to the model.
        merge = self.family == "sd15" or (self.type == "f16" and e.budget > 6)
        if not merge:
            budget = max(1.0, budget - sum(os.path.getsize(path) for path in {path for path, *_ in loras}) / GB)
        tags = "".join(f"<lora:{lora_arg(path, root)}:{strength:.4f}>" for path, strength, _ in loras)
        pictures = []
        for n in range(len(start) if start is not None else 1):
            with tempfile.TemporaryDirectory(prefix="draw-", dir=paths.get_temp_directory()) as tmp:
                file = lambda name: file_arg(os.path.join(tmp, name))
                args = ["-m", file_arg(self.path), "--type", self.type, "-p", positive["prompt"] + tags, "-n", negative["prompt"],
                        "--lora-model-dir", file_arg(root), "-W", str(width), "-H", str(height), "-s", str((seed + n) % 2 ** 63), "-b", str(count),
                        "--cfg-scale", f(cfg), "--sampling-method", SAMPLERS[sampler], "--steps", str(steps), "--sigmas", ",".join(map(f, sigmas)),
                        # Flash attention: without it SD 1.5 at 512 x 768 takes 4 GB instead of 1.8 GB.
                        "--diffusion-fa", "--offload-to-cpu", "--max-vram", f(budget), "-o", file("out_%03d.png"), "-v",
                        *e.flag("--rng", "cpu"),   # the same first noise as Kōbō's other engine
                        *e.flag("--disable-image-metadata"), *e.flag("--preview", "proj", "--preview-path", file("preview.png"))]
                if loras:
                    args += ["--lora-apply-mode", "immediately" if merge else "at_runtime"]
                if self.turn and "--clip_g" in e.options:
                    self.projection(os.path.join(tmp, "projection.safetensors"))
                    args += ["--clip_g", file("projection.safetensors")]
                if positive["skip"]:
                    args += ["--clip-skip", str(positive["skip"])]
                if vae.path:
                    args += ["--vae", file_arg(vae.path)]
                    if self.family == "sdxl":   # keeps SDXL's VAE from giving black pictures
                        args += e.flag("--force-sdxl-vae-conv-scale")
                if VAE_WORK * pixels / GB > e.budget * 0.6:   # comes last: running out of memory here would waste the whole drawing
                    side = 64 if VAE_WORK * 512 * 512 / GB < e.budget * 0.6 else 32
                    args += ["--vae-tiling", *e.flag("--vae-tile-size", f"{side}x{side}"), *e.flag("--vae-tile-overlap", "0.25")]
                if start is not None:
                    fill = lambda x: torch.nn.functional.pad(x[None].float(), (0, width - w, 0, height - h), mode="replicate")[0]
                    im = fill(start[n].permute(2, 0, 1)).permute(1, 2, 0)
                    next(nodes.to_images(im[None])).save(os.path.join(tmp, "start.png"))
                    args += ["-i", file("start.png"), "--strength", "1"]   # the noise levels already say how much is redrawn
                    if latent.get("mask") is not None:
                        m = latent["mask"][min(n, len(latent["mask"]) - 1)][None, None].float()
                        m = fill(torch.nn.functional.interpolate(m, size=(h, w), mode="bilinear")[0])[0]
                        next(nodes.to_images(m[None, ..., None])).save(os.path.join(tmp, "mask.png"))
                        args += ["--mask", file("mask.png")]
                log = e.run(job, args, Progress(job, steps, count), Preview(job, os.path.join(tmp, "preview.png")))
                check_applied(log, loras)
                pictures += [read(os.path.join(tmp, f"out_{i:03}.png"))[:, :h, :w] for i in range(count)]
        return torch.cat(pictures)


class Progress:
    """Turns sd-cli's progress bars into Kōbō's. It also shows bars for loading and for the VAE's tiles; those don't count."""
    def __init__(self, job, steps, count):
        self.job, self.steps, self.count, self.done, self.drawing = job, steps, count, 0, False
        job.progress(0, steps * count)

    def __call__(self, line):
        if "sampling using" in line or "generating image" in line:
            self.drawing = True
        elif "sampling completed" in line:
            self.done += 1
        m = re.search(r"\| (\d+)/(\d+) - .*(?:it/s|s/it)", line)
        if m and self.drawing and self.done < self.count and int(m[2]) == self.steps:
            self.job.progress(self.done * self.steps + int(m[1]), self.steps * self.count)


class Preview:
    """Shows the half-made picture sd-cli saves after each step."""
    def __init__(self, job, path):
        self.job, self.path, self.seen = job, path, None

    def __call__(self):
        try:
            seen = os.stat(self.path).st_mtime_ns
            if seen == self.seen:
                return
            with Image.open(self.path) as im:
                im = im.convert("RGB")   # fails while it's still being written: next time, then
        except (OSError, SyntaxError):
            return
        self.seen = seen
        k = max(1, 512 // max(im.size))
        buf = io.BytesIO()
        im.resize((im.width * k, im.height * k), Image.BILINEAR).save(buf, "JPEG", quality=80)
        self.job.preview(buf.getvalue())


class Vae:
    """path None: the checkpoint's own. "": it has none."""
    def __init__(self, engine, path, name="this checkpoint"):
        self.engine, self.path, self.name = engine, path, name

    def decode(self, latent, job=None):
        if "pixels" in latent:
            return latent["pixels"]
        if "wanted" not in latent:
            raise ValueError("There's nothing drawn yet to show.")
        if self.path == "":
            raise ValueError(f"There's no VAE in {self.name}: pick one next to VAE in the Model panel.")
        return latent["checkpoint"].draw(job, self, **latent["wanted"])

    def encode(self, pixels):
        h, w = (d // 8 * 8 for d in pixels.shape[1:3])
        return {"pixels": pixels[:, :h, :w, :3]}


# ---------- LoRAs ----------
def lora_arg(path, root):
    name = os.path.relpath(path, root).replace("\\", "/")
    if re.search(r"[:>]", name) or (os.name == "nt" and not name.isascii()):
        raise ValueError(f"The LoRA {os.path.basename(path)}: rename it so it only has plain letters like a-z. "
                         "The drawing program for this graphics card can't open it otherwise.")
    return name


def check_lora(path):
    names = tensors(path)
    kind = next((n for part, n in (("dora_scale", "DoRA"), ("oft_", "OFT")) if any(part in k for k in names)), None)
    if kind:   # sd-cli would use only part of it, without a word
        raise ValueError(f"The LoRA {os.path.basename(path)} can't be used: it's a {kind} file, and those don't work yet.")


def check_applied(log, loras):
    """sd-cli goes on without a LoRA that doesn't fit the model; the user has to hear about it."""
    for path, *_ in loras:
        file = os.path.basename(path)
        used = [int(n) for n in re.findall(r"\((\d+) / \d+\) LoRA tensors have been applied, lora_file_path = [^\n]*" + re.escape(file), log)]
        if not any(used):
            raise ValueError(f"The LoRA {file} can't be used with this model: no layer of the model matches it.")


def memory_of_pc():
    try:
        import psutil
        return psutil.virtual_memory().total
    except ImportError:
        return float("inf")
