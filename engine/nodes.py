"""What each step the page sends does. Pictures are [count, height, width, channels] from 0 to 1, masks [count, height, width]."""
import dataclasses
import json
import os
import re

import numpy
import torch
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from . import paths, sampling, sd
from .graph import node

ENGINE = None   # the sd.Engine or vulkan.Engine, set by kobo_app.py
VERSION = ""


@dataclasses.dataclass(frozen=True)
class Model:
    checkpoint: sd.Checkpoint
    loras: tuple = ()
    guess: bool = False   # work out part of the steps from the others


@dataclasses.dataclass(frozen=True)
class Clip:
    checkpoint: sd.Checkpoint
    loras: tuple = ()
    skip: int = 0   # 0: the model's usual layer


def files(kind, gguf=None):
    return lambda: [f for f in paths.get_filename_list(kind) if gguf in (None, f.lower().endswith(".gguf"))]


def stamp(kind, key):
    """Changes when the file is replaced, so an updated model or LoRA is read again."""
    def get(inputs):
        path = paths.get_full_path(kind, inputs.get(key))
        return os.stat(path).st_mtime_ns if path else None
    return get


# ---------- models ----------
@node("CheckpointLoaderSimple", choices={"ckpt_name": files("checkpoints")}, stamp=stamp("checkpoints", "ckpt_name"))
def load_checkpoint(job, ckpt_name):
    ck = ENGINE.load(paths.get_full_path("checkpoints", ckpt_name))
    return Model(ck), Clip(ck), ck.vae


def apart():
    """Whether the engine can draw with models whose parts are files of their own (Anima)."""
    return hasattr(ENGINE, "text_encoder")


@node("UNETLoader", choices={"unet_name": files("diffusion_models", False)}, stamp=stamp("diffusion_models", "unet_name"), ready=apart)
@node("UnetLoaderGGUF", choices={"unet_name": files("diffusion_models", True)}, stamp=stamp("diffusion_models", "unet_name"), ready=apart)
def load_model(job, unet_name, weight_dtype="default"):
    return (Model(ENGINE.diffusion(paths.get_full_path("diffusion_models", unet_name))),)


@node("CLIPLoader", choices={"clip_name": files("text_encoders")}, stamp=stamp("text_encoders", "clip_name"), ready=apart)
def load_text_encoder(job, clip_name, type="stable_diffusion", device="default"):
    return (Clip(ENGINE.text_encoder(paths.get_full_path("text_encoders", clip_name))),)


@node("LoraLoader", choices={"lora_name": files("loras")}, stamp=stamp("loras", "lora_name"))
def load_lora(job, model, clip, lora_name, strength_model=1.0, strength_clip=1.0):
    lora = (paths.get_full_path("loras", lora_name), float(strength_model), float(strength_clip))
    if not lora[1] and not lora[2]:
        return model, clip
    return dataclasses.replace(model, loras=(*model.loras, lora)), dataclasses.replace(clip, loras=(*clip.loras, lora))


@node("LoraLoaderModelOnly", choices={"lora_name": files("loras")}, stamp=stamp("loras", "lora_name"))
def load_lora_model(job, model, lora_name, strength_model=1.0):
    return (load_lora(job, model, Clip(model.checkpoint), lora_name, strength_model, 0)[0],)


@node("CLIPSetLastLayer")
def clip_skip(job, clip, stop_at_clip_layer=-1):
    return (dataclasses.replace(clip, skip=max(1, min(12, -int(stop_at_clip_layer)))),)


@node("VAELoader", choices={"vae_name": files("vae")}, stamp=stamp("vae", "vae_name"))
def load_vae(job, vae_name):
    return (ENGINE.vae(paths.get_full_path("vae", vae_name), vae_name),)


@node("CLIPTextEncode")
def encode_prompt(job, text, clip):
    return (clip.checkpoint.encode(str(text), clip.loras, clip.skip),)


# ---------- latents ----------
@node("EmptyLatentImage")
def empty_latent(job, width, height, batch_size=1):
    w, h = (max(64, min(4096, int(v))) // 8 for v in (width, height))
    return ({"samples": torch.zeros(max(1, min(int(batch_size), 16)), 4, h, w)},)


@node("VAEEncode")
def vae_encode(job, pixels, vae):
    return (vae.encode(pixels),)


@node("VAEDecode")
def vae_decode(job, samples, vae):
    return (vae.decode(samples, job),)


@node("SetLatentNoiseMask")
def noise_mask(job, samples, mask):
    return ({**samples, "mask": mask},)


# ---------- drawing ----------
SAMPLING = {"sampler_name": lambda: list(ENGINE.samplers), "scheduler": lambda: list(sampling.SCHEDULERS)}


def _seed(v):
    return int(v) % 2 ** 64


@node("GuessSteps", ready=lambda: getattr(ENGINE, "guesses", True))
def guess_steps(job, model):
    """Balanced: about half the work for nearly the same picture."""
    return (dataclasses.replace(model, guess=True),)


@node("KSampler", choices=SAMPLING)
def ksampler(job, model, positive, negative, latent_image, seed, steps, cfg, sampler_name, scheduler, denoise=1.0):
    ck = model.checkpoint
    sigmas = sampling.schedule(ck.noise, scheduler, max(1, min(int(steps), 1000)), float(denoise))
    return (ck.sample(job, model.loras, positive, negative, latent_image, _seed(seed), float(cfg), sampler_name, sigmas, guess=model.guess),)


@node("KSamplerSelect", choices={"sampler_name": SAMPLING["sampler_name"]})
def pick_sampler(job, sampler_name):
    return (sampler_name,)


@node("BasicScheduler", choices={"scheduler": SAMPLING["scheduler"]})
def pick_schedule(job, model, scheduler, steps, denoise=1.0):
    return (sampling.schedule(model.checkpoint.noise, scheduler, max(1, min(int(steps), 1000)), float(denoise)),)


@node("SamplerCustom")
def sampler_custom(job, model, positive, negative, sampler, sigmas, latent_image, noise_seed, cfg, add_noise=True):
    out = model.checkpoint.sample(job, model.loras, positive, negative, latent_image, _seed(noise_seed), float(cfg), sampler, sigmas, bool(add_noise), model.guess)
    return out, out


# ---------- pictures ----------
def picture_path(ref):
    """"folder/name.png [output]" -> its path; without the bracket it's in the input folder."""
    m = re.fullmatch(r"(.*?)(?: \[(input|output|temp)\])?", str(ref or ""), re.S)
    path = paths.inside(paths.get_directory_by_type(m[2] or "input"), m[1].replace("\\", "/")) if m[1] else None
    if not path or not os.path.isfile(path):
        raise ValueError(f"The picture {m[1] or ''} isn't there any more. Pick it again.")
    return path


def _file_time(inputs):
    try:
        return os.stat(picture_path(inputs.get("image"))).st_mtime_ns
    except ValueError:
        return None


def to_tensor(im):
    return torch.from_numpy(numpy.asarray(im, dtype=numpy.float32) / 255)[None]


def to_images(pixels):
    for p in pixels:
        a = (p.clamp(0, 1) * 255).round().byte().numpy()
        yield Image.fromarray(a[..., 0] if a.shape[-1] == 1 else a)


@node("LoadImage", stamp=_file_time)
def load_image(job, image):
    with Image.open(picture_path(image)) as im:
        im = ImageOps.exif_transpose(im)
        alpha = im.convert("RGBA").getchannel("A") if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else None
        pixels = to_tensor(im.convert("RGB"))
    return pixels, 1 - to_tensor(alpha) if alpha else torch.zeros(1, *pixels.shape[1:3])


RESIZE = {"nearest-exact": Image.NEAREST, "bilinear": Image.BILINEAR, "area": Image.BOX, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}


def resize(pixels, width, height, method="lanczos", crop="disabled"):
    h, w = pixels.shape[1:3]
    box = None
    if crop == "center":   # cut to the new shape first, so nothing is stretched
        cw, ch = min(w, h * width / height), min(h, w * height / width)
        box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
    return torch.cat([to_tensor(im.resize((width, height), RESIZE.get(method, Image.LANCZOS), box)) for im in to_images(pixels)])


@node("ImageScale")
def image_scale(job, image, width, height, upscale_method="lanczos", crop="disabled"):
    h, w = image.shape[1:3]
    width, height = int(width), int(height)
    if not width and not height:
        return (image,)
    width, height = width or max(1, round(w * height / h)), height or max(1, round(h * width / w))
    return (resize(image, min(width, 8192), min(height, 8192), upscale_method, crop),)


@node("ImageScaleToTotalPixels")
def image_scale_total(job, image, megapixels=1.0, upscale_method="lanczos", resolution_steps=1):
    h, w = image.shape[1:3]
    by, step = (float(megapixels) * 2 ** 20 / (w * h)) ** 0.5, max(1, int(resolution_steps))
    return (resize(image, *(max(step, round(d * by / step) * step) for d in (w, h)), upscale_method),)


@node("ImageCrop")
def image_crop(job, image, width, height, x=0, y=0):
    x, y = min(int(x), image.shape[2] - 1), min(int(y), image.shape[1] - 1)
    return (image[:, y:y + int(height), x:x + int(width)],)


@node("ImageInvert")
def image_invert(job, image):
    return (1 - image,)


@node("ImageUpscaleWithModel")
def upscale(job, upscale_model, image):
    """In overlapping tiles, each fading into the next, so big pictures fit on small cards."""
    if isinstance(upscale_model, str):
        return (ENGINE.upscale(job, upscale_model, image[..., :3]),)
    m, x, tile, lap = upscale_model, image[..., :3].permute(0, 3, 1, 2), 512, 32
    s, (h, w) = m.scale, x.shape[-2:]
    if not ENGINE.bring(m.model, 2 * sd.GB):
        tile = 256
        if not ENGINE.bring(m.model, sd.GB // 2):
            raise torch.OutOfMemoryError()
    spots = [(y, z) for y in range(0, max(1, h - lap), tile - lap) for z in range(0, max(1, w - lap), tile - lap)]
    out, weight = torch.zeros(len(x), 3, h * s, w * s), torch.zeros(1, 1, h * s, w * s)
    with torch.no_grad():
        for i, (y, z) in enumerate(spots):
            job.progress(i, len(spots))
            part = x[..., y:y + tile, z:z + tile]
            big = m(part.to(ENGINE.device)).float().cpu()
            ramps = [torch.minimum(r, r.flip(0)).clamp(max=1) for r in (torch.arange(1, n + 1) / (lap * s) for n in big.shape[-2:])]
            fade = ramps[0][:, None] * ramps[1][None]
            at = (..., slice(y * s, y * s + big.shape[-2]), slice(z * s, z * s + big.shape[-1]))
            out[at] += big * fade
            weight[at] += fade
    job.progress(len(spots), len(spots))
    return ((out / weight).clamp(0, 1).permute(0, 2, 3, 1),)


@node("UpscaleModelLoader", choices={"model_name": files("upscale_models")}, stamp=stamp("upscale_models", "model_name"))
def load_upscaler(job, model_name):
    from spandrel import ImageModelDescriptor, ModelLoader
    path = paths.get_full_path("upscale_models", model_name)
    m = ModelLoader().load_from_file(path)
    if not isinstance(m, ImageModelDescriptor) or m.output_channels != 3:
        raise ValueError(f"{model_name} isn't an upscaler for pictures")
    if hasattr(ENGINE, "upscale") and m.architecture.id == "ESRGAN" and m.scale == 4:
        return (path,)   # the engine's own way is faster, but it only knows this kind
    return (m.eval(),)


@node("SaveImage", output=True)
def save_image(job, images, filename_prefix="Kobo"):
    out = paths.get_output_directory()
    prefix = re.sub(r'[<>:"|?*\x00-\x1f]', "_", str(filename_prefix).replace("\\", "/")).strip("/ ") or "Kobo"
    folder, name = os.path.split(paths.inside(out, prefix) or "")
    if not name:
        raise ValueError("Pictures can only be saved in the output folder")
    os.makedirs(folder, exist_ok=True)
    taken = (re.fullmatch(re.escape(name) + r"_(\d+)_?\..+", f, re.I) for f in os.listdir(folder))
    n = max((int(m[1]) for m in taken if m), default=0)
    info = PngInfo()
    info.add_text("prompt", json.dumps(job.graph))   # how it was made, for the Info tab
    info.add_text("kobo", VERSION)
    saved = []
    for im in to_images(images):
        n += 1
        file = f"{name}_{n:05}_.png"
        im.save(os.path.join(folder, file), pnginfo=info, compress_level=4)
        sub = os.path.relpath(folder, out)
        saved.append({"filename": file, "subfolder": "" if sub == "." else sub, "type": "output"})
    job.saved(saved)
    return ()
