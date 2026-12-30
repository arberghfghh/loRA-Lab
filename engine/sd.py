"""SD 1.5 and SDXL checkpoints through Hugging Face diffusers: the drawing model, CLIP, VAE, LoRAs and where they sit in memory."""
import collections
import gc
import io
import json
import logging
import os
import struct
import time

import torch
from PIL import Image

from . import nvidia, sampling, text

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
GB = 2 ** 30
MAX_LORAS = 8   # LoRAs kept loaded, so a run over several LoRAs doesn't read each file again for every picture
# Rough colours of a half-made picture, straight from the 4 latent channels.
PREVIEW = {"sd15": ([[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350], [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]], [0, 0, 0]),
           "sdxl": ([[0.3651, 0.4232, 0.4341], [-0.2533, -0.0042, 0.1068], [0.1076, 0.1111, -0.0362], [-0.3165, -0.2492, -0.2188]],
                    [0.1084, -0.0175, -0.0011])}


def size_of(module):
    return sum(p.numel() * p.element_size() for p in module.parameters())


class Engine:
    """The graphics card and the one checkpoint that's loaded."""
    samplers = list(sampling.SAMPLERS)
    engines = ["sdxl", "sd15"]   # the model types it draws with, by the page's names

    def __init__(self, cpu=False):
        self.device = torch.device("cpu" if cpu else "cuda" if nvidia.usable() else "mps" if torch.backends.mps.is_available() else "cpu")
        half = self.device.type == "mps" or self.device.type == "cuda" and nvidia.half()
        self.dtype = torch.float16 if half else torch.float32
        # SDXL's own VAE gives black pictures in fp16.
        self.vae_dtype = torch.bfloat16 if self.device.type == "cuda" and half and torch.cuda.is_bf16_supported() else torch.float32
        self.checkpoint, self.placed = None, {}

    def devices(self):
        if self.device.type != "cuda":
            return [{"name": self.device.type.upper(), "type": self.device.type}]
        free, total = torch.cuda.mem_get_info()
        return [{"name": torch.cuda.get_device_name(), "type": "cuda", "vram_total": total, "vram_free": free}]

    def load(self, path):
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        if not self.checkpoint or self.checkpoint.key != key:
            self.free()
            self.checkpoint = Checkpoint(self, path, key)
        return self.checkpoint

    def vae(self, path, name):
        from diffusers.loaders.single_file_utils import load_single_file_checkpoint
        # SD 1.5 and SDXL VAEs look alike inside; the picture's own checkpoint says which one it's used with.
        return Vae(self, self.checkpoint.family if self.checkpoint else "sdxl", load_single_file_checkpoint(path), name)

    def free(self):
        self.checkpoint = None
        self.placed.clear()
        self.sweep()

    def sweep(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def room(self):
        """Bytes free on the graphics card, counting what PyTorch holds but doesn't use."""
        if self.device.type != "cuda":
            return float("inf")
        return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    def bring(self, module, work):
        """Puts a model on the graphics card with `work` bytes to spare, sending others back to normal memory if they're in
        the way. False when it still doesn't fit (then the caller decides)."""
        if self.device.type == "cpu":
            return True
        here = self.placed.get(id(module))
        need = work + (0 if here else size_of(module))
        for i in [i for i in self.placed if i != id(module)]:
            if self.room() >= need:
                break
            self.placed.pop(i).to("cpu")
            self.sweep()
        if self.room() < need:
            if here:
                self.placed.pop(id(module)).to("cpu")
                self.sweep()
            return False
        if not here:
            module.to(self.device)
            self.placed[id(module)] = module
        return True

    def explain(self, e):
        """An error in words that help."""
        if isinstance(e, torch.OutOfMemoryError):
            self.free()
            return ValueError("The graphics card ran out of memory. Try a smaller picture, or close other programs that use the graphics card.")
        return e


def _metadata(path):
    if not path.lower().endswith(".safetensors"):
        return {}
    with open(path, "rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0])).get("__metadata__") or {}


class Checkpoint:
    def __init__(self, engine, path, key):
        from diffusers import UNet2DConditionModel
        from diffusers.loaders.single_file_utils import create_diffusers_clip_model_from_ldm, load_single_file_checkpoint
        from transformers import CLIPTextModel, CLIPTextModelWithProjection
        self.engine, self.key, self.name = engine, key, os.path.basename(path)
        logging.info("[Kobo] loading %s", self.name)
        weights = load_single_file_checkpoint(path)
        if "conditioner.embedders.1.model.ln_final.weight" in weights:
            self.family = "sdxl"
        elif any(k.startswith("cond_stage_model.transformer.") for k in weights):
            self.family = "sd15"
        else:
            raise ValueError(f"{self.name} isn't an SD 1.5 or SDXL checkpoint, the only kinds Kōbō can load so far.")
        first = weights.get("model.diffusion_model.input_blocks.0.0.weight")
        if first is None or first.shape[1] != 4:
            raise ValueError(f"{self.name} is an inpainting or other special checkpoint, which Kōbō can't use yet.")
        self.noise = sampling.Noise(v_prediction="v_pred" in weights, zero_snr="ztsnr" in weights)
        config = os.path.join(CONFIGS, self.family)
        self.unet = UNet2DConditionModel.from_single_file(weights, config=config, subfolder="unet", torch_dtype=engine.dtype, local_files_only=True)
        clip = lambda cls, part: create_diffusers_clip_model_from_ldm(cls, weights, subfolder=part, config=config, torch_dtype=engine.dtype,
                                                                      local_files_only=True)
        self.clips = [clip(CLIPTextModel, "text_encoder")]
        if self.family == "sdxl":
            self.clips.append(clip(CLIPTextModelWithProjection, "text_encoder_2"))
        self.vae = Vae(engine, self.family, weights)
        for m in (self.unet, *self.clips):
            m.requires_grad_(False).eval()
        self.loras = collections.OrderedDict()   # (file, time changed) -> adapter name, the last used at the end
        self.streamed, self.count = False, 0

    # ---------- LoRAs ----------
    def use_loras(self, chain):
        """Switches on exactly these LoRAs: [(path, strength for the picture, strength for the prompt)]."""
        from diffusers.utils import set_adapter_layers, set_weights_and_activate_adapters
        want = {}
        for path, model, clip in chain:
            name = self._lora(path)
            a, b = want.get(name, (0, 0))
            want[name] = (a + model, b + clip)   # the same LoRA twice adds up
        for i, m in enumerate((self.unet, *self.clips)):
            has = getattr(m, "peft_config", {})
            names = [n for n in want if n in has]
            if has:
                set_adapter_layers(m, enabled=bool(names))
            if names:
                set_weights_and_activate_adapters(m, names, [want[n][1 if i else 0] for n in names])

    def _lora(self, path):
        from diffusers.loaders import StableDiffusionLoraLoaderMixin, StableDiffusionXLLoraLoaderMixin
        from diffusers.utils import delete_adapter_layers
        key = (path, os.stat(path).st_mtime_ns)
        if key in self.loras:
            self.loras.move_to_end(key)
            return self.loras[key]
        name, file = f"kobo{self.count}", os.path.basename(path)
        self.count += 1
        mixin = StableDiffusionXLLoraLoaderMixin if self.family == "sdxl" else StableDiffusionLoraLoaderMixin
        models = [(self.unet, None), *zip(self.clips, ("text_encoder", "text_encoder_2"))]
        try:
            weights = _lora_weights(path, file)
            weights, alphas = mixin.lora_state_dict(weights, unet_config=self.unet.config)[:2]
            if any(k.startswith("unet.") for k in weights):
                mixin.load_lora_into_unet(weights, alphas, self.unet, adapter_name=name)
            for clip, prefix in models[1:]:
                if any(k.startswith(prefix + ".") for k in weights):
                    mixin.load_lora_into_text_encoder(weights, alphas, clip, prefix=prefix, adapter_name=name)
            if not any(name in getattr(m, "peft_config", {}) for m, _ in models):
                raise ValueError("no layer of this model matches it")
        except Exception as e:
            for m, _ in models:   # nothing of a half-loaded LoRA stays behind
                if name in getattr(m, "peft_config", {}):
                    delete_adapter_layers(m, name)
            logging.info("[Kobo] LoRA %s", file, exc_info=True)
            raise ValueError(f"The LoRA {file} can't be used with {self.name}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__}") from e
        self.loras[key] = name
        while len(self.loras) > MAX_LORAS:
            old = self.loras.popitem(last=False)[1]
            for m, _ in models:
                if old in getattr(m, "peft_config", {}):
                    delete_adapter_layers(m, old)
        return name

    # ---------- prompts ----------
    @torch.no_grad()
    def encode(self, prompt, loras, skip):
        self.use_loras(loras)
        parts, pooled = [], None
        for i, clip in enumerate(self.clips):
            self.engine.bring(clip, GB // 4)
            # CLIP-L fills up with its end mark, SDXL's second CLIP with 0; only SD 1.5 wants CLIP's last normalisation.
            x, p = text.encode(clip, prompt, 0 if i else text.END, skip or (2 if self.family == "sdxl" else 1), self.family == "sd15")
            parts.append(x.cpu())
            pooled = p.cpu() if p is not None else pooled
        return {"prompt": torch.cat(parts, -1), "pooled": pooled}

    # ---------- drawing ----------
    def _place(self, pixels):
        """Gets the drawing model ready; True when positive and negative prompt can be done in one go. A card with too little
        memory for it (SDXL on 6 GB) gets it layer by layer during each step instead."""
        work = GB * pixels / 2 ** 20
        if self.streamed:
            return False
        if self.engine.bring(self.unet, 2.5 * work):
            return True
        if self.engine.bring(self.unet, 1.3 * work):
            return False
        self.stream()
        return False

    def stream(self):
        logging.info("[Kobo] %s doesn't fit on the graphics card at once: sending it over layer by layer", self.name)
        self.engine.placed.pop(id(self.unet), None)
        self.unet.to("cpu")
        self.engine.sweep()
        self.unet.enable_group_offload(onload_device=self.engine.device, offload_device=torch.device("cpu"), offload_type="leaf_level",
                                       use_stream=self.engine.device.type == "cuda", low_cpu_mem_usage=True)
        self.streamed = True

    @torch.no_grad()
    def sample(self, job, loras, positive, negative, latent, seed, cfg, sampler, sigmas, add_noise=True, guess=False):
        try:
            return self._sample(job, loras, positive, negative, latent, seed, cfg, sampler, sigmas, add_noise, guess)
        except torch.OutOfMemoryError:
            if self.streamed:
                raise
        self.stream()   # outside the except, so the failed try's memory is let go first
        return self._sample(job, loras, positive, negative, latent, seed, cfg, sampler, sigmas, add_noise, guess)

    def _sample(self, job, loras, positive, negative, latent, seed, cfg, sampler, sigmas, add_noise, guess):
        if len(sigmas) < 2:
            return latent
        start = latent["samples"].float() * self.vae.scale
        h, w = start.shape[-2] * 8, start.shape[-1] * 8
        both = self._place(h * w)
        self.use_loras(loras)
        dev, dtype = self.engine.device, self.engine.dtype
        # The first noise is made on the CPU, so a seed means the same on every card.
        noise = torch.randn(start.shape, generator=torch.Generator().manual_seed(seed)) if add_noise else torch.zeros_like(start)
        start, noise = start.to(dev), noise.to(dev)
        mask = latent.get("mask")
        if mask is not None:
            mask = torch.nn.functional.interpolate(mask[:, None].float(), size=start.shape[-2:], mode="bilinear").to(dev)
        conds = [positive] if cfg == 1 else [positive, negative]
        if len({c["prompt"].shape[1] for c in conds}) > 1:
            both = False   # one prompt is longer than the other
        batches = [conds] if both else [[c] for c in conds]
        inputs = [{"encoder_hidden_states": torch.cat([c["prompt"] for c in b]).to(dev, dtype)} for b in batches]
        if self.family == "sdxl":
            for b, i in zip(batches, inputs):
                i["added_cond_kwargs"] = {"text_embeds": torch.cat([c["pooled"] for c in b]).to(dev, dtype),
                                          "time_ids": torch.tensor([[h, w, 0, 0, h, w]] * len(b), device=dev, dtype=dtype)}

        def unet(x, step):
            x = x.to(dtype)
            return torch.cat([self.unet(x.expand(len(b), -1, -1, -1), step, return_dict=False, **i)[0].float() for b, i in zip(batches, inputs)])

        total, shown = len(sigmas) - 1, [0.0]
        levels = [float(s) for s in sigmas]
        guess = sampling.Guess(total) if guess else None

        def model(x, sigma):
            done = sum(s > sigma + 1e-9 for s in levels)
            job.progress(min(done, total), total)
            if guess and guess.ready():
                clean = guess.next()
            else:
                if mask is not None:
                    x = x * mask + self.noise.add(start, noise, sigma) * (1 - mask)
                out = self.noise.clean(unet, x, sigma)
                clean = out if len(conds) == 1 else out[1:] + cfg * (out[:1] - out[1:])
                if guess:
                    guess.learn(clean)
            if mask is not None:
                clean = clean * mask + start * (1 - mask)
            if time.monotonic() - shown[0] > 0.4:   # often enough to watch, seldom enough not to slow it down
                shown[0] = time.monotonic()
                job.preview(self.preview(clean))
            return clean

        rng = torch.Generator(dev).manual_seed((seed + (dev.type == "cpu")) % 2 ** 64)   # not the first noise once more
        fresh = lambda x: torch.randn(x.shape, generator=rng, device=dev)
        x = sampling.SAMPLERS[sampler](model, self.noise.add(start, noise, levels[0]), sigmas, fresh)
        job.progress(total, total)
        if not torch.isfinite(x).all():
            raise ValueError("The picture came out empty (not a number). Try another sampler, a lower CFG or lower LoRA strengths.")
        return {**latent, "samples": (x / self.vae.scale).cpu()}

    def preview(self, latent):
        factors, bias = PREVIEW[self.family]
        rgb = latent[0].float().cpu().permute(1, 2, 0) @ torch.tensor(factors) + torch.tensor(bias)
        im = Image.fromarray(((rgb + 1) * 127.5).clamp(0, 255).byte().numpy())
        im = im.resize((im.width * 4, im.height * 4), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return buf.getvalue()


def _lora_weights(path, file):
    from diffusers.loaders.single_file_utils import load_single_file_checkpoint
    weights = load_single_file_checkpoint(path)
    kind = next((n for part, n in (("hada_", "LoHa"), ("lokr_", "LoKr"), ("dora_scale", "DoRA"), (".diff", "full-weight"), ("oft_", "OFT")) if any(part in k for k in weights)), None)
    if kind:
        raise ValueError(f"it's a {kind} file, and only LoRA and LoCon files work so far")
    return weights


class Vae:
    """Turns pictures into latents and back."""
    def __init__(self, engine, family, weights, name="this checkpoint"):
        from diffusers import AutoencoderKL
        self.engine = engine
        if not any("decoder.conv_out.weight" in k for k in weights):
            raise ValueError(f"There's no VAE in {name}: pick one next to VAE in the Model panel.")
        config = dict(config=os.path.join(CONFIGS, family), subfolder="vae", torch_dtype=engine.vae_dtype, local_files_only=True)
        self.model = AutoencoderKL.from_single_file(weights, **config).requires_grad_(False).eval()
        self.scale = self.model.config.scaling_factor

    @torch.no_grad()
    def _run(self, fn, x):
        """fn(x) on the graphics card; in tiles when the whole picture doesn't fit."""
        fits = self.engine.bring(self.model, 4 * GB * x.shape[-1] * x.shape[-2] * (64 if x.shape[1] == 4 else 1) / 2 ** 20)
        if not fits:
            self.model.enable_tiling()
            if not self.engine.bring(self.model, GB):
                raise torch.OutOfMemoryError()
        x = x.to(self.engine.device, self.engine.vae_dtype)
        try:
            return fn(x).float().cpu()
        except torch.OutOfMemoryError:
            if self.model.use_tiling:
                raise
        finally:
            self.model.use_tiling = False
        self.engine.sweep()
        self.model.enable_tiling()
        try:
            return fn(x).float().cpu()
        finally:
            self.model.use_tiling = False

    def decode(self, latent, job=None):
        out = self._run(lambda x: self.model.decode(x, return_dict=False)[0], latent["samples"])
        return (out.permute(0, 2, 3, 1) / 2 + 0.5).clamp(0, 1)

    def encode(self, pixels):
        h, w = (d // 8 * 8 for d in pixels.shape[1:3])
        x = pixels[:, :h, :w, :3].permute(0, 3, 1, 2) * 2 - 1
        return {"samples": self._run(lambda x: self.model.encode(x, return_dict=False)[0].mode(), x)}
