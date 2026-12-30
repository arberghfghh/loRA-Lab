"""Checks of Kōbō's own drawing engine with tiny random models (tiny.py). test_engine.py runs this in a process of its own,
because the other tests replace torch with a stand-in."""
import contextlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import types
import unittest
import unittest.mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kobo_app
import tiny

paths, graph, sampling = (kobo_app.engine_module(n) for n in ("paths", "graph", "sampling"))
sd, nodes, text, vulkan, nvidia = (kobo_app.engine_module(n) for n in ("sd", "nodes", "text", "vulkan", "nvidia"))
TMP = tempfile.TemporaryDirectory(prefix="kobo-engine-")
paths.setup(TMP.name)
sd.CONFIGS = tiny.configs(os.path.dirname(os.path.abspath(sd.__file__)), os.path.join(TMP.name, "configs"))
nodes.ENGINE = sd.Engine(cpu=True)


class Job:
    """Stands in for server.Job."""
    def __init__(self, stop_at=None):
        self.graph, self.images, self.steps, self.previews, self.ran, self.stop_at = {}, [], [], 0, [], stop_at

    def check(self):
        pass

    def executing(self, i):
        self.ran.append(i)

    def progress(self, value, total):
        self.steps.append((value, total))
        if self.stop_at == value:
            raise graph.Interrupted()

    def preview(self, jpeg):
        self.previews += jpeg[:2] == b"\xff\xd8"

    def saved(self, images):
        self.images += images


def model_file(family, name=None, seed=0, extra=()):
    path = os.path.join(paths.models_dir, "checkpoints", name or family + ".safetensors")
    parts = tiny.models(sd.CONFIGS, family, seed)
    return path, parts, tiny.checkpoint(path, parts, extra)


def picture(ckpt, loras=(), seed=1, prompt="1girl, blue hair", steps=3, cfg=5.0, sampler="euler", scheduler="normal", size=64, **more):
    """The steps the page builds for an SDXL / SD 1.5 picture."""
    g = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}}}
    model, clip = ["1", 0], ["1", 1]
    for i, (name, strength) in enumerate(loras):
        g[str(30 + i)] = {"class_type": "LoraLoader", "inputs": {"model": model, "clip": clip, "lora_name": name, "strength_model": strength, "strength_clip": strength}}
        model, clip = [str(30 + i), 0], [str(30 + i), 1]
    g.update({"3": {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip, "stop_at_clip_layer": -2}},
              "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["3", 0]}},
              "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["3", 0]}},
              "7": {"class_type": "EmptyLatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}},
              "8": {"class_type": "KSampler", "inputs": {"model": model, "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": seed,
                    "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1}},
              "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
              "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LoRA-Lab/2026-12/test", "images": ["9", 0]}}})
    g.update(more)
    return g


def draw(g, runner=None, job=None):
    from PIL import Image
    job = job or Job()
    job.graph = g
    graph.check(g)
    (runner or graph.Runner()).run(g, job)
    im = job.images[0]
    with Image.open(os.path.join(paths.get_output_directory(), im["subfolder"], im["filename"])) as f:
        return nodes.to_tensor(f.convert("RGB")), job, f.info


class Samplers(unittest.TestCase):
    def test_every_sampler_reaches_a_known_answer(self):
        """Pictures that are N(0.7, 0.5²) have an exact formula for the clean picture, so the spread at the end is known."""
        n = sampling.Noise()
        model = lambda x, s: (0.25 * x + s * s * 0.7) / (0.25 + s * s)
        for name, f in sampling.SAMPLERS.items():
            if name == "lcm":   # only right with models made for it
                continue
            with self.subTest(name):
                g = torch.Generator().manual_seed(1)
                s = sampling.schedule(n, "karras", 100)
                x = f(model, n.add(torch.zeros(100000), torch.randn(100000, generator=g), s[0]), s, lambda x: torch.randn(x.shape, generator=g))
                self.assertAlmostEqual(float(x.mean()), 0.7, delta=0.03)
                self.assertAlmostEqual(float(x.std()), 0.5, delta=0.025)

    def test_guessed_steps_are_the_ones_the_program_guesses(self):
        """The numbers are what stable-diffusion.cpp's own code (src/spectrum.hpp) makes of the same pictures."""
        g, plan, made = sampling.Guess(28), "", []
        for i in range(28):
            plan += "-" if g.ready() else "#"
            if plan[-1] == "-":
                made.append(g.next())
            else:
                g.learn(torch.tensor([1, math.sin(i * 0.3) * 2, i * i / 50]))
        self.assertEqual(plan, "####-#-#-#-#--#--#--#--#-###")
        self.assertEqual(len(made), 13)
        for i, want in ((0, (0.985343, 1.540479, 0.182456)), (5, (0.992091, -0.457850, 2.671344)), (12, (0.997274, 1.096380, 11.281730))):
            torch.testing.assert_close(made[i], torch.tensor(want), atol=1e-5, rtol=1e-5)

    def test_guessing_half_of_the_steps_ends_about_the_same(self):
        n = sampling.Noise()

        def end(f, guess):
            asked, g = [], torch.Generator().manual_seed(1)

            def model(x, s):
                if guess and guess.ready():
                    return guess.next()
                asked.append(s)
                clean = (0.25 * x + s * s * 0.7) / (0.25 + s * s)
                if guess:
                    guess.learn(clean)
                return clean
            s = sampling.schedule(n, "karras", 28)
            x = f(model, n.add(torch.zeros(100000), torch.randn(100000, generator=g), s[0]), s, lambda x: torch.randn(x.shape, generator=g))
            return len(asked), float(x.mean()), float(x.std())
        for name, f in sampling.SAMPLERS.items():
            if name in ("lcm", "heun", "dpmpp_2s_ancestral", "dpmpp_sde"):   # the last three are GUESS_NOT in web/app.js
                continue
            with self.subTest(name):
                (all_, mean, spread), (some, mean2, spread2) = end(f, None), end(f, sampling.Guess(28))
                self.assertEqual((all_, some), (28, 15))
                self.assertAlmostEqual(mean2, mean, delta=0.01)
                self.assertAlmostEqual(spread2, spread, delta=0.075)

    def test_schedules(self):
        n = sampling.Noise()
        self.assertAlmostEqual(n.max, 14.6146, places=3)   # the published range of SD's noise
        self.assertAlmostEqual(n.min, 0.0292, places=3)
        for name in sampling.SCHEDULERS:
            for steps in (1, 4, 28):
                with self.subTest(name, steps=steps):
                    s = sampling.schedule(n, name, steps).tolist()
                    self.assertEqual(s, sorted(s, reverse=True))
                    self.assertEqual(s[-1], 0)
                    self.assertTrue(all(map(math.isfinite, s)))
                    self.assertEqual(len(sampling.schedule(n, name, steps, 0.5)), steps + 1)

    def test_animas_noise_levels(self):
        n = sampling.Flow()
        for name in sampling.SCHEDULERS:
            s = sampling.schedule(n, name, 10).tolist()
            self.assertEqual((sorted(s, reverse=True), s[-1]), (s, 0), name)
            self.assertLessEqual(s[0], 1, name)
        torch.testing.assert_close(sampling.schedule(n, "simple", 4), torch.tensor([1, 0.9, 0.75, 0.5, 0]))
        torch.testing.assert_close(sampling.schedule(n, "simple", 2, 0.5), torch.tensor([0.75, 0.5, 0]))

    def test_v_prediction_is_the_same_picture_told_another_way(self):
        eps, v = sampling.Noise(), sampling.Noise(v_prediction=True)
        clean, noise, s = torch.randn(4), torch.randn(4), 2.0
        x = clean + noise * s
        a = 1 / math.sqrt(1 + s * s)
        torch.testing.assert_close(eps.clean(lambda x, t: noise, x, s), clean)
        torch.testing.assert_close(v.clean(lambda x, t: a * noise - s * a * clean, x, s), clean)


class Prompts(unittest.TestCase):
    def test_word_numbers_are_clips(self):
        self.assertEqual([i for i, _ in text.chunks("a photo of a cat", 0)[0]][:7], [49406, 320, 1125, 539, 320, 2368, 49407])

    def test_weights(self):
        self.assertEqual(text.weighted("a (b) ((c:1.5)) (d, e:0.8) \\(f\\) (open"),
                         [("a ", 1.0), ("b", 1.1), ("c", 1.5), ("d, e", 0.8), (" (f) (open", 1.0)])

    def test_long_prompts_take_more_rows(self):
        self.assertEqual([len(r) for r in text.chunks(", ".join(["blue hair"] * 40), 0)], [77, 77])


class Drawing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {f: model_file(f) for f in ("sdxl", "sd15")}

    def test_a_checkpoint_loads_exactly(self):
        for family, (path, parts, _) in self.files.items():
            ck = nodes.ENGINE.load(path)
            self.assertEqual(ck.family, family)
            for name, got in {"unet": ck.unet, "vae": ck.vae.model, "text_encoder": ck.clips[0], "text_encoder_2": ck.clips[-1]}.items():
                if name in parts:
                    with self.subTest(family, part=name):
                        got, want = got.state_dict(), parts[name].state_dict()
                        self.assertEqual(got.keys(), want.keys())
                        for k in want:
                            torch.testing.assert_close(got[k], want[k], msg=k)

    def test_the_same_picture_as_diffusers_own_pipeline(self):
        """The whole way from prompt to picture, against Hugging Face's own code for the same model, seed and settings."""
        from diffusers import EulerDiscreteScheduler, StableDiffusionPipeline, StableDiffusionXLPipeline
        for family, (path, parts, _) in self.files.items():
            with self.subTest(family):
                sched = EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", timestep_spacing="linspace")
                kit = dict(vae=parts["vae"], text_encoder=parts["text_encoder"], tokenizer=None, unet=parts["unet"], scheduler=sched)
                row = lambda s, pad: torch.tensor([[i for i, _ in text.chunks(s, pad)[0]]])
                if family == "sdxl":
                    pipe = StableDiffusionXLPipeline(**kit, text_encoder_2=parts["text_encoder_2"], tokenizer_2=None, add_watermarker=False)
                else:
                    pipe = StableDiffusionPipeline(**kit, safety_checker=None, feature_extractor=None, requires_safety_checker=False)

                def embed(s):
                    with torch.no_grad():
                        a = parts["text_encoder"](row(s, text.END), output_hidden_states=True)
                        if family == "sd15":
                            core = getattr(parts["text_encoder"], "text_model", parts["text_encoder"])
                            return core.final_layer_norm(a.hidden_states[-2]), None
                        b = parts["text_encoder_2"](row(s, 0), output_hidden_states=True)
                        return torch.cat([a.hidden_states[-2], b.hidden_states[-2]], -1), b.text_embeds
                (p, pp), (n, np) = embed("1girl, blue hair"), embed("blurry")
                more = dict(pooled_prompt_embeds=pp, negative_pooled_prompt_embeds=np) if family == "sdxl" else {}
                top = sampling.Noise().max   # diffusers leaves the 1 out of sqrt(1 + top²) for the first noise
                noise = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1)) * math.sqrt(1 + top ** 2) / top
                pipe.set_progress_bar_config(disable=True)
                want = pipe(prompt_embeds=p, negative_prompt_embeds=n, **more, latents=noise, num_inference_steps=10, guidance_scale=5.0,
                            height=64, width=64, output_type="latent").images / parts["vae"].config.scaling_factor
                ck = nodes.ENGINE.load(path)
                got = ck.sample(Job(), (), ck.encode("1girl, blue hair", (), 2), ck.encode("blurry", (), 2), {"samples": torch.zeros(1, 4, 8, 8)}, 1, 5.0,
                                "euler", sampling.schedule(ck.noise, "normal", 10))["samples"]   # 10 steps are whole training steps: no rounding
                torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3 * float(want.std()))

    def test_seeds(self):
        a, job, info = draw(picture("sdxl.safetensors"))
        b = draw(picture("sdxl.safetensors"))[0]
        c = draw(picture("sdxl.safetensors", seed=2))[0]
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertIn('"seed": 1', info["prompt"])   # what the Info tab reads
        self.assertEqual(job.steps[-1], (3, 3))
        self.assertGreater(job.previews, 0)

    def test_every_sampler_draws(self):
        for name in sampling.SAMPLERS:
            with self.subTest(name):
                self.assertTrue(torch.isfinite(draw(picture("sd15.safetensors", sampler=name, scheduler="karras"))[0]).all())

    def test_a_lora_changes_the_model_as_merging_it_would(self):
        for family in ("sdxl", "sd15"):
            _, _, weights = self.files[family]
            for part in ("unet", "clip", "conv"):
                self.one_lora(family, weights, part)

    def one_lora(self, family, weights, part):
        change = tiny.lora(os.path.join(paths.models_dir, "loras", family, "a.safetensors"), weights, unet=part == "unet", clip=part == "clip", conv=part == "conv")
        merged = {k: v + 0.8 * change[k] if k in change else v for k, v in weights.items()}
        tiny.save_file({k: v.contiguous().clone() for k, v in merged.items()}, os.path.join(paths.models_dir, "checkpoints", family + "-merged.safetensors"))
        with self.subTest(family, part=part):
            plain = draw(picture(family + ".safetensors"))[0]
            got = draw(picture(family + ".safetensors", [(family + "\\a.safetensors", 0.8)]))[0]   # as saved on Windows
            want = draw(picture(family + "-merged.safetensors"))[0]
            self.assertLess(float((got - want).abs().max()), 3 / 255)
            self.assertGreater(float((got - plain).abs().max()), 10 / 255)
            self.assertTrue(torch.equal(draw(picture(family + ".safetensors"))[0], plain))   # and it's gone again

    def test_balanced(self):
        ck, asked = nodes.ENGINE.load(self.files["sd15"][0]), []
        look = unittest.mock.patch.object(ck.unet, "forward", lambda x, *a, f=ck.unet.forward, **k: asked.append(len(x)) or f(x, *a, **k))
        g = picture("sd15.safetensors", steps=20)
        with look:
            best, job, _ = draw(g)
            self.assertEqual((sum(asked), job.steps[-1]), (40, (20, 20)))   # the prompt and the negative one
            asked.clear()
            g["sp"] = {"class_type": "GuessSteps", "inputs": {"model": ["1", 0]}}
            g["8"]["inputs"]["model"] = ["sp", 0]
            got, job, info = draw(g)
        self.assertEqual((sum(asked), job.steps[-1]), (24, (20, 20)))
        self.assertIn("GuessSteps", info["prompt"])   # so the Info tab knows
        self.assertFalse(torch.equal(got, best))
        self.assertLess(float((got - best).abs().mean()), 0.1)

    def test_a_speed_lora_reaches_every_layer(self):
        for family in ("sdxl", "sd15"):
            _, parts, weights = self.files[family]
            change = tiny.speed_lora(os.path.join(paths.models_dir, "loras", family + "-speed.safetensors"), parts["unet"])
            self.assertLessEqual(set(change), set(weights))
            tiny.save_file({k: (v + change[k] if k in change else v).contiguous().clone() for k, v in weights.items()}, os.path.join(paths.models_dir, "checkpoints", family + "-quick.safetensors"))
            fast = dict(steps=4, cfg=1.0, sampler="lcm", scheduler="sgm_uniform")
            with self.subTest(family):
                plain, want = (draw(picture(family + end + ".safetensors", **fast))[0] for end in ("", "-quick"))
                got = draw(picture(family + ".safetensors", [(family + "-speed.safetensors", 1)], **fast))[0]
                self.assertLess(float((got - want).abs().max()), 3 / 255)
                self.assertGreater(float((got - plain).abs().max()), 10 / 255)

    def test_two_loras_and_a_lora_for_another_model(self):
        w = self.files["sdxl"][2]
        tiny.lora(os.path.join(paths.models_dir, "loras", "x.safetensors"), w, seed=7)
        tiny.lora(os.path.join(paths.models_dir, "loras", "y.safetensors"), w, seed=8)
        tiny.lora(os.path.join(paths.models_dir, "loras", "sd15.safetensors"), self.files["sd15"][2])
        one = lambda *l: draw(picture("sdxl.safetensors", l))[0]
        both = one(("x.safetensors", 0.7), ("y.safetensors", 0.7))
        self.assertFalse(torch.equal(both, one(("x.safetensors", 0.7))))
        self.assertFalse(torch.equal(both, one(("y.safetensors", 0.7))))
        with self.assertRaisesRegex(ValueError, "sd15.safetensors can't be used with sdxl.safetensors"):
            one(("sd15.safetensors", 1))
        self.assertTrue(torch.equal(both, one(("x.safetensors", 0.7), ("y.safetensors", 0.7))))   # the failed one left nothing behind

    def test_only_what_changed_runs_again(self):
        runner = graph.Runner()
        draw(picture("sdxl.safetensors"), runner)
        self.assertEqual(draw(picture("sdxl.safetensors", seed=5), runner)[1].ran, ["8", "9", "10"])
        self.assertEqual(draw(picture("sdxl.safetensors", seed=5, prompt="1boy"), runner)[1].ran, ["5", "8", "9", "10"])

    def test_the_old_model_is_gone_before_the_next_one_loads(self):
        import weakref
        runner, seen, make = graph.Runner(), [], sd.Checkpoint
        draw(picture("sdxl.safetensors"), runner)
        old = weakref.ref(nodes.ENGINE.checkpoint)
        sd.Checkpoint = lambda *a: seen.append(old()) or make(*a)
        try:
            draw(picture("sd15.safetensors"), runner)
        finally:
            sd.Checkpoint = make
        self.assertEqual(seen, [None])

    def test_stop(self):
        with self.assertRaises(graph.Interrupted):
            draw(picture("sdxl.safetensors", steps=5), job=Job(stop_at=2))

    def test_from_a_picture_and_with_a_mask(self):
        from PIL import Image
        Image.new("RGB", (100, 80), (200, 30, 30)).save(os.path.join(paths.get_input_directory(), "ref.png"))
        load = {"20": {"class_type": "LoadImage", "inputs": {"image": "ref.png"}},
                "21": {"class_type": "ImageScale", "inputs": {"image": ["20", 0], "upscale_method": "lanczos", "width": 64, "height": 64, "crop": "center"}},
                "22": {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["1", 2]}}}
        g = picture("sd15.safetensors", **load)
        g["8"]["inputs"].update(latent_image=["22", 0], denoise=0.5)
        got, job, _ = draw(g)
        self.assertEqual(got.shape[1:3], (64, 64))
        self.assertEqual(job.steps[-1], (3, 3))
        ck = nodes.ENGINE.load(self.files["sd15"][0])
        start, mask = torch.randn(1, 4, 8, 8), torch.zeros(1, 64, 64)
        mask[:, :, 32:] = 1
        p = ck.encode("x", (), 2)
        out = ck.sample(Job(), (), p, p, {"samples": start, "mask": mask}, 3, 4.0, "euler", sampling.schedule(ck.noise, "normal", 4))["samples"]
        torch.testing.assert_close(out[..., :3], start[..., :3], atol=1e-4, rtol=1e-4)   # left half kept
        self.assertGreater(float((out[..., 5:] - start[..., 5:]).abs().mean()), 0.1)

    def test_drawing_layer_by_layer_gives_the_same_picture(self):
        """What cards too small for the whole model do."""
        g = picture("sd15.safetensors", [("sd15/a.safetensors", 0.8)])
        tiny.lora(os.path.join(paths.models_dir, "loras", "sd15", "a.safetensors"), self.files["sd15"][2])
        want = draw(g)[0]
        nodes.ENGINE.free()
        nodes.ENGINE.load(self.files["sd15"][0]).stream()
        self.assertTrue(nodes.ENGINE.checkpoint.streamed)
        self.assertLess(float((draw(g)[0] - want).abs().max()), 2 / 255)
        nodes.ENGINE.free()

    def test_a_vae_of_its_own(self):
        parts = tiny.models(sd.CONFIGS, "sd15", seed=9)
        os.makedirs(os.path.join(paths.models_dir, "vae"), exist_ok=True)
        full = tiny.checkpoint(os.path.join(TMP.name, "x.safetensors"), parts)
        vae = {k[len("first_stage_model."):]: v for k, v in full.items() if k.startswith("first_stage_model.")}
        tiny.save_file({k: v.contiguous().clone() for k, v in vae.items()}, os.path.join(paths.models_dir, "vae", "own.safetensors"))
        g = picture("sd15.safetensors", **{"4": {"class_type": "VAELoader", "inputs": {"vae_name": "own.safetensors"}}})
        g["9"]["inputs"]["vae"] = ["4", 0]
        self.assertFalse(torch.equal(draw(g)[0], draw(picture("sd15.safetensors"))[0]))

    def test_upscaling_in_tiles_has_no_seams(self):
        double = types.SimpleNamespace(scale=2, model=torch.nn.Identity())
        class Up:
            scale, model = 2, torch.nn.Identity()
            def __call__(self, x):
                return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        x = torch.rand(1, 700, 1100, 3)
        out, = nodes.upscale(Job(), Up(), x)
        torch.testing.assert_close(out, x.repeat_interleave(double.scale, 1).repeat_interleave(2, 2), atol=1e-4, rtol=0)

    def test_an_esrgan_file_upscales(self):
        from PIL import Image
        from spandrel.architectures.ESRGAN import ESRGAN
        torch.manual_seed(0)
        os.makedirs(os.path.join(paths.models_dir, "upscale_models"), exist_ok=True)
        torch.save(ESRGAN(num_filters=8, num_blocks=1, scale=4).state_dict(), os.path.join(paths.models_dir, "upscale_models", "4x_tiny.pth"))
        Image.new("RGB", (40, 24), (90, 120, 30)).save(os.path.join(paths.get_input_directory(), "small.png"))
        got = draw({"1": {"class_type": "LoadImage", "inputs": {"image": "small.png [input]"}},
                    "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x_tiny.pth"}},
                    "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
                    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LoRA-Lab/upscaled/small", "images": ["3", 0]}}})[0]
        self.assertEqual(got.shape, (1, 96, 160, 3))

    def test_files_it_cant_use_say_so(self):
        tiny.save_file({"double_blocks.0.x": torch.zeros(1)}, os.path.join(paths.models_dir, "checkpoints", "flux.safetensors"))
        with self.assertRaisesRegex(ValueError, "isn't an SD 1.5 or SDXL checkpoint"):
            draw(picture("flux.safetensors"))
        for part, kind in (("hada_w1_a", "LoHa"), ("lokr_w1", "LoKr"), ("dora_scale", "DoRA")):   # diffusers would skip these without a word
            tiny.save_file({"lora_unet_x." + part: torch.zeros(1)}, os.path.join(paths.models_dir, "loras", kind + ".safetensors"))
            with self.assertRaisesRegex(ValueError, kind):
                draw(picture("sdxl.safetensors", [(kind + ".safetensors", 1)]))


# What Kōbō uses of stable-diffusion.cpp's sd-cli: writes down what it was asked, shows progress and saves a gray picture.
SD_CLI = r"""#!%s
import json, os, re, sys, time
from PIL import Image
a = sys.argv[1:]
known = ("--sigmas --diffusion-fa --offload-to-cpu --vae-tiling --vae-tile-size --vae-tile-overlap --lora-model-dir --lora-apply-mode --max-vram --rng "
         "--preview --preview-path --clip_g --cache-mode --cache-option").split()
if a == ["--help"]:
    sys.exit(print("\n".join("  %%s <x>  words" %% o for o in known), "'ucache', 'spectrum'") or 1)
get = lambda name, other="": a[a.index(name) + 1] if name in a else other
with open(os.path.join(os.path.dirname(__file__), "asked.jsonl"), "a") as f:
    f.write(json.dumps(a + ["CARD", os.environ.get("GGML_VK_VISIBLE_DEVICES", "")]) + "\n")
say = lambda *t, end="\n": print(*t, end=end, flush=True)
if get("-M") == "upscale":
    im = Image.open(get("-i")); im.resize((im.width * 4, im.height * 4)).save(get("-o")); sys.exit()
prompt, steps = get("-p"), int(get("--steps"))
if "toobig" in prompt and float(get("--max-vram")) > 1.7:
    say("ggml_vulkan: Device memory allocation of size 2147483648 failed."); sys.exit(1)
if "broken" in prompt:
    say("[ERROR] stable-diffusion.cpp:12   - something broke"); sys.exit(1)
for name in re.findall("<lora:([^:>]+):", prompt):
    say("[INFO ] lora.hpp:9 - (%%d / 4) LoRA tensors have been applied, lora_file_path = loras/%%s" %% (0 if "other" in name else 4, name))
say("  |====| 3/3 - 9.1it/s", end="\r")   # loading, not drawing
for n in range(int(get("-b"))):
    say("[INFO ] sd.cpp:1 - generating image: %%d/2" %% n)
    for i in range(steps):
        if get("--preview-path"):
            Image.new("RGB", (8, 8), (i * 9, 0, 0)).save(get("--preview-path"))
        time.sleep(60 if "hang" in prompt else 0.15)
        say("  |==  | %%d/%%d - 1.2s/it" %% (i + 1, steps), end="\r")
    say("[INFO ] sd.cpp:1 - sampling completed")
    say("  |====| %%d/%%d - 9.1it/s" %% (steps, steps), end="\r")   # the VAE's tiles, by chance as many
    Image.new("RGB", (int(get("-W")), int(get("-H"))), (90 + n, 90, 90)).save(get("-o") %% n)
""" % sys.executable


@unittest.skipIf(os.name == "nt", "the stand-in for sd-cli is a script")
class OtherCards(unittest.TestCase):
    """vulkan.py, with a stand-in for the program that does the drawing."""
    @classmethod
    def setUpClass(cls):
        folder = os.path.join(paths.base, vulkan.FOLDER, "sd-master-win")
        os.makedirs(folder)
        cls.asked_file, program = os.path.join(folder, "asked.jsonl"), os.path.join(folder, "sd-cli")
        with open(program, "w", encoding="utf-8") as f:
            f.write(SD_CLI)
        os.chmod(program, 0o755)
        cls.weights = {f: model_file(f, f"v-{f}.safetensors")[2] for f in ("sd15", "sdxl")}
        loras = os.path.join(paths.models_dir, "loras")
        for f in ("sd15", "sdxl"):
            tiny.lora(os.path.join(loras, "my styles", f"v {f}.safetensors"), cls.weights[f])
        tiny.lora(os.path.join(loras, "v-other.safetensors"), cls.weights["sdxl"])
        cls.program = program

        folder = lambda kind, name: (os.makedirs(os.path.join(paths.models_dir, kind), exist_ok=True), os.path.join(paths.models_dir, kind, name))[1]
        layers = ("llm_adapter.blocks.0.cross_attn.q_proj", "blocks.0.cross_attn.q_proj", "blocks.0.self_attn.output_proj", "blocks.0.adaln_modulation_mlp.1")
        for kind, name, shapes in (("diffusion_models", "anima.safetensors", {f"net.{k}.weight": (2, 2) for k in layers}), ("diffusion_models", "klein.safetensors", {"img_in.weight": (2, 2)}),
                                   ("text_encoders", "qwen.safetensors", {"model.embed_tokens.weight": (3, 1024)}), ("text_encoders", "big.safetensors", {"model.embed_tokens.weight": (3, 2560)}),
                                   ("vae", "qwen.safetensors", {"decoder.conv1.weight": (2, 2)}), ("vae", "sd.safetensors", {"decoder.conv_in.weight": (2, 2)}),
                                   ("loras", "dots.safetensors", {f"diffusion_model.{layers[1]}.lora_A.weight": (1, 2), f"diffusion_model.{layers[1]}.lora_B.weight": (2, 1)}),
                                   ("loras", "gr\u00f6\u00dfe.safetensors", {"lora_unet_" + k.replace(".", "_") + end: (1, 2) for k in layers for end in (".lora_down.weight", ".lora_up.weight", ".alpha")}
                                    | {"lora_te_layers_0_mlp_up_proj.lora_down.weight": (1, 2)})):
            tiny.save_file({k: torch.zeros(s) for k, s in shapes.items()}, folder(kind, name))
        text_ = lambda t: struct.pack("<Q", len(t)) + t.encode()
        with open(folder("diffusion_models", "anima-Q4.gguf"), "wb") as f:   # two settings, one of them a list of words, then one layer
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + text_("general.quantization_version") + struct.pack("<II", 4, 2) + text_("words") + struct.pack("<IIQ", 9, 8, 2)
                    + text_("a") + text_("bc") + text_(f"net.{layers[0]}.weight") + struct.pack("<IQQIQ", 2, 1024, 512, 2, 0))
        with open(folder("diffusion_models", "anima-half.gguf"), "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + text_("general"))

    def anima(self, model="anima.safetensors", te="qwen.safetensors", vae="qwen.safetensors", loras=(), **more):
        """The steps the page builds for an Anima picture."""
        g = picture("", **more)
        g.update({"1": {"class_type": "UnetLoaderGGUF" if model.endswith("gguf") else "UNETLoader", "inputs": {"unet_name": model}},
                  "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "stable_diffusion", "device": "default"}}, "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae}}})
        for i, name in enumerate(loras):
            g[str(30 + i)] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": g["8"]["inputs"]["model"], "lora_name": name, "strength_model": 0.7}}
            g["8"]["inputs"]["model"] = [str(30 + i), 0]
        g["9"]["inputs"]["vae"] = ["4", 0]
        return g

    def setUp(self):
        self.addCleanup(setattr, nodes, "ENGINE", nodes.ENGINE)
        with unittest.mock.patch.object(vulkan, "cards", lambda: []), unittest.mock.patch.object(vulkan, "card", lambda: ("Radeon RX 580 Series", 4 * vulkan.GB)):
            nodes.ENGINE = self.engine = vulkan.Engine(vulkan.find())
        if os.path.exists(self.asked_file):
            os.remove(self.asked_file)

    def asked(self):
        with open(self.asked_file) as f:
            return [json.loads(x) for x in f]

    def value(self, name, run=-1):
        a = self.asked()[run]
        return a[a.index(name) + 1]

    def test_the_program_is_found_and_the_card_named(self):
        self.assertEqual(self.engine.program, self.program)
        self.assertEqual(self.engine.devices()[0]["name"], "Radeon RX 580 Series (4 GB, Vulkan)")
        self.assertNotIn("dpmpp_sde", nodes.SAMPLING["sampler_name"]())

    def test_two_cards(self):
        def one(index, name, units, gb=4, discrete=True, screen=None, usable=True):
            return {"index": index, "name": name, "discrete": discrete, "memory": int(gb * vulkan.GB), "units": units, "screen": screen, "usable": usable}

        def engine(*found, env="", **more):
            with unittest.mock.patch.object(vulkan, "cards", lambda: list(found)), unittest.mock.patch.object(vulkan, "card", lambda: ("From Windows", 2 * vulkan.GB)), unittest.mock.patch.dict(os.environ, {vulkan.VISIBLE: env}):
                return vulkan.Engine(self.program, **more)
        rx550, rx580, inside = one(0, "Radeon RX 550 Series", 8, 4.01), one(1, "AMD Radeon(TM) RX 580 Series", 36, 3.99), one(2, "Radeon Graphics", 2, 16, False)
        twice = one(3, "Microsoft Direct3D12 (Radeon RX 580 Series)", 0, 8)
        for found, more, want in (
                ((rx550, rx580), {}, ("AMD Radeon(TM) RX 580 Series", "1")), ((rx550, rx580, inside, twice), {}, ("AMD Radeon(TM) RX 580 Series", "1")),
                ((rx550, rx580), {"wanted": "rx550"}, ("Radeon RX 550 Series", "0")), ((rx550, rx580), {"env": "0"}, ("Radeon RX 550 Series", None)),
                ((one(0, "Radeon RX 570", 32, 8), rx580), {}, ("Radeon RX 570", "0")), ((rx580,), {}, ("AMD Radeon(TM) RX 580 Series", None)),
                ((inside,), {}, ("From Windows", None)), ((), {}, ("From Windows", None))):
            with self.subTest([c["name"] for c in found], **more):
                e = engine(*found, **more)
                self.assertEqual((e.name, e.env and e.env[vulkan.VISIBLE]), want)
        with self.assertRaisesRegex(SystemExit, "no graphics card called RX 480.*RX 550 Series, AMD"):
            engine(rx550, rx580, wanted="RX 480")
        old = one(4, "NVIDIA GeForce GTX 780", 12, 6, usable=False)
        self.assertEqual(engine(old, rx580).name, "AMD Radeon(TM) RX 580 Series")
        for found, more in (((old, inside), {}), ((old, rx580), {"wanted": "gtx 780"})):
            with self.assertRaisesRegex(vulkan.Unusable, "^NVIDIA GeForce GTX 780 is too old"):
                engine(*found, **more)
        for screen, budget in ((None, 2.8), (True, 2.8), (False, 3.5)):
            self.assertAlmostEqual(engine(rx550, {**rx580, "screen": screen}).budget, budget)
        nodes.ENGINE = engine(rx550, rx580)
        draw(picture("v-sd15.safetensors", steps=1))
        self.assertEqual(self.value("CARD"), "1")

    def test_asking_the_driver_for_the_cards(self):
        for c in vulkan.cards():   # none without a Vulkan driver
            self.assertEqual({k: type(v) for k, v in c.items() if k != "screen"}, {"index": int, "name": str, "discrete": bool, "memory": int, "units": int, "usable": bool})
            self.assertGreater(c["memory"], 0)
        with unittest.mock.patch.object(vulkan.subprocess, "run", side_effect=OSError):
            self.assertEqual(vulkan.cards(), [])

    def test_which_nvidia_cards_pytorch_draws_on(self):
        new, last, old = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], ["sm_37", "sm_50", "compute_120"]
        rtx, gtx16, gtx10, gtx9 = ("NVIDIA GeForce RTX 3060", (8, 6)), ("NVIDIA GeForce GTX 1650 SUPER", (7, 5)), ("NVIDIA GeForce GTX 1060 6GB", (6, 1)), ("NVIDIA GeForce GTX 970", (5, 2))
        made = []

        def choice(nv, codes, program="sd-cli", cuda="13.2", there=True, **more):
            """What drawing_engine() picks: a type of engine, where it draws and how exactly."""
            made.clear()
            name, able = nv
            with contextlib.ExitStack() as s, self.assertLogs(level="INFO") as log:
                kobo_app.logging.info("start")
                for what, value in (("is_available", there), ("get_device_capability", able), ("get_device_name", name), ("get_arch_list", codes), ("is_bf16_supported", True)):
                    s.enter_context(unittest.mock.patch.object(torch.cuda, what, lambda *a, value=value: value))
                s.enter_context(unittest.mock.patch.object(torch.version, "cuda", cuda))
                s.enter_context(unittest.mock.patch.object(torch.backends.mps, "is_available", lambda: False))
                s.enter_context(unittest.mock.patch.object(vulkan, "find", lambda: program))
                s.enter_context(unittest.mock.patch.object(vulkan, "Engine", lambda *a: made.append(a) or "vulkan"))
                e = kobo_app.drawing_engine(**more)
            return (e if e == "vulkan" else (e.device.type, str(e.dtype)[6:], str(e.vae_dtype)[6:])), "\n".join(log.output[1:])
        fast, exact, slow = ("cuda", "float16", "bfloat16"), ("cuda", "float32", "float32"), ("cpu", "float32", "float32")
        for card, codes, more, want, said in (
                (rtx, new, {}, fast, None), (rtx, new, {"program": None}, fast, None), (rtx, new, {"card": "RTX"}, "vulkan", None), (rtx, new, {"card": "RTX", "program": None}, fast, "--card only works"),
                (gtx10, new, {}, "vulkan", None), (gtx9, new, {}, "vulkan", None), (gtx10, new, {"program": None}, slow, "older NVIDIA card.*download"), (gtx10, new, {"cpu": True}, slow, None),
                (gtx10, last, {}, fast, None), (gtx9, last, {}, fast, None), (("NVIDIA TITAN V", (7, 0)), new, {}, "vulkan", None), (("NVIDIA GeForce RTX 6060", (13, 0)), new, {}, "vulkan", None),
                (("NVIDIA GeForce RTX 6060", (13, 0)), old, {}, fast, None), (gtx16, new, {}, "vulkan", None), (gtx16, new, {"program": None}, exact, "twice the memory"),
                (rtx, new, {"there": False}, "vulkan", None), (("AMD Radeon RX 7900", None), ["gfx1100"], {"cuda": None}, fast, None)):
            with self.subTest(card[0], codes=codes[0], **more):
                got, log = choice(card, codes, **more)
                self.assertEqual(got, want)
                self.assertRegex(log, "(?s)" + said) if said else self.assertEqual(log, "")
        choice(gtx10, new, vram=6, card="1060")
        self.assertEqual(made, [("sd-cli", 6, "1060")])
        for name, half in (("NVIDIA T1000", False), ("Quadro T2000 with Max-Q Design", False), ("NVIDIA GeForce MX450", False), ("NVIDIA GeForce GTX 1660 Ti", False), ("Tesla T4", True),
                           ("NVIDIA RTX A2000", True), ("NVIDIA GeForce GTX 1060", True), ("NVIDIA GeForce RTX 2060", True), ("NVIDIA GeForce GTX 1080 Ti", True)):
            with unittest.mock.patch.object(torch.cuda, "get_device_name", lambda i, name=name: name):
                self.assertEqual(nvidia.half(), half, name)

    def test_a_picture(self):
        got, job, info = draw(picture("v-sd15.safetensors", [("my styles/v sd15.safetensors", 0.8)], steps=4))
        self.assertEqual((tuple(got.shape), round(float(got.mean()) * 255)), ((1, 64, 64, 3), 90))
        self.assertEqual([s for s in job.steps if s[1] == 4], [(i, 4) for i in range(5)])   # not the bars for loading and the VAE
        self.assertGreater(job.previews, 1)
        self.assertIn("prompt", info)   # so the page can read the settings back
        self.assertEqual(self.value("-p"), "1girl, blue hair<lora:my styles/v sd15.safetensors:0.8000>")
        self.assertEqual((self.value("--clip-skip"), self.value("-s"), self.value("--sampling-method"), self.value("--type")), ("2", "1", "euler", "f16"))
        noise = sampling.schedule(sampling.Noise(), "normal", 4)
        torch.testing.assert_close(torch.tensor([float(x) for x in self.value("--sigmas").split(",")]), noise.float(), rtol=1e-4, atol=1e-4)
        self.assertNotIn("--disable-image-metadata", self.asked()[0])   # this one doesn't know it
        self.assertEqual(os.listdir(paths.get_temp_directory()), [])

    def test_balanced(self):
        g = picture("v-sd15.safetensors", steps=20)
        g["sp"] = {"class_type": "GuessSteps", "inputs": {"model": ["1", 0]}}
        g["8"]["inputs"]["model"] = ["sp", 0]
        draw(g)
        self.assertEqual((self.value("--cache-mode"), self.value("--cache-option")), ("spectrum", "warmup=4,window=2,flex=0.25,stop=0.9,w=0.4,m=1,lam=0.01"))
        draw(picture("v-sd15.safetensors", steps=20))
        self.assertNotIn("--cache-mode", self.asked()[-1])
        self.assertTrue(graph.find("GuessSteps"))
        self.engine.guesses = False   # an older program: the page doesn't offer it
        self.assertIsNone(graph.find("GuessSteps"))

    def test_two_pictures_in_a_strange_size(self):
        g = picture("v-sd15.safetensors", steps=2)
        g["7"]["inputs"].update(width=72, height=104, batch_size=2)
        got, job, _ = draw(g)
        self.assertEqual((self.value("-W"), self.value("-H"), self.value("-b")), ("128", "128", "2"))
        self.assertEqual(got.shape, (1, 104, 72, 3))
        self.assertEqual((len(job.images), job.steps[-1]), (2, (4, 4)))

    def test_sdxl_gets_its_text_projection_the_right_way_round(self):
        seen = []

        def look(engine, job, args, *a, run=vulkan.Engine.run):
            from safetensors.torch import load_file
            seen.append(load_file(os.path.join(paths.base, args[args.index("--clip_g") + 1])))
            return run(engine, job, args, *a)
        with unittest.mock.patch.object(vulkan.Engine, "run", look):
            draw(picture("v-sdxl.safetensors", [("my styles/v sdxl.safetensors", 1.0)]))
        torch.testing.assert_close(seen[0]["text_projection.weight"], self.weights["sdxl"][vulkan.PROJECTION].T)
        self.assertEqual(self.value("--lora-apply-mode"), "at_runtime")

    def test_a_small_pc_gets_sdxl_compressed(self):
        for ram, kind in ((8, "q8_0"), (16, "f16")):
            with unittest.mock.patch.object(vulkan, "memory_of_pc", lambda: ram * vulkan.GB):
                self.engine.free()
                self.assertEqual((self.engine.load(paths.get_full_path("checkpoints", "v-sdxl.safetensors")).type,
                                  self.engine.load(paths.get_full_path("checkpoints", "v-sd15.safetensors")).type), (kind, "f16"))

    def test_from_a_picture_and_with_a_mask(self):
        from PIL import Image
        Image.new("RGB", (72, 64), (200, 30, 30)).save(os.path.join(paths.get_input_directory(), "ref.png"))
        g = picture("v-sd15.safetensors", **{"20": {"class_type": "LoadImage", "inputs": {"image": "ref.png"}},
                    "21": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["22", 0], "mask": ["20", 1]}},
                    "22": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["1", 2]}}})
        g["8"]["inputs"].update(latent_image=["21", 0], denoise=0.5)
        self.assertEqual(draw(g)[0].shape, (1, 64, 72, 3))
        self.assertEqual((self.value("--strength"), self.value("-W")), ("1", "128"))
        self.assertIn("--mask", self.asked()[0])
        self.assertLess(float(self.value("--sigmas").split(",")[0]), 5)   # starts from the picture, not from pure noise

    def test_anima(self):
        g = self.anima(cfg=1.0, scheduler="simple", steps=4)
        g["7"]["inputs"].update(width=840, height=1216)
        self.assertEqual(draw(g)[0].shape, (1, 1216, 840, 3))
        a = self.asked()[0]
        self.assertEqual([self.value(k) for k in ("--diffusion-model", "--llm", "--vae", "--sigmas", "-W", "-H", "--type")],
                         ["models/diffusion_models/anima.safetensors", "models/text_encoders/qwen.safetensors", "models/vae/qwen.safetensors", "1,0.9,0.75,0.5,0", "848", "1216", "q8_0"])
        self.assertEqual(self.value("--vae-tile-size"), "56x56")
        for other in ("-m", "--clip-skip", "--clip_g", "--lora-apply-mode"):
            self.assertNotIn(other, a)
        self.assertEqual(self.engine.engines[-1], "anima")
        with unittest.mock.patch.object(vulkan, "cards", lambda: []), unittest.mock.patch.object(vulkan, "card", lambda: ("Radeon RX 7600", 8 * vulkan.GB)), unittest.mock.patch.object(vulkan, "memory_of_pc", lambda: 16 * vulkan.GB):
            self.assertEqual(vulkan.Engine(self.program).diffusion(paths.get_full_path("diffusion_models", "anima.safetensors")).type, "f16")   # it fits as it is

    def test_anima_compressed_by_someone_else(self):
        draw(self.anima("anima-Q4.gguf"))
        self.assertNotIn("--type", self.asked()[0])
        self.assertEqual(nodes.files("diffusion_models", True)(), ["anima-half.gguf", "anima-Q4.gguf"])
        self.assertEqual(nodes.files("diffusion_models", False)(), ["anima.safetensors", "klein.safetensors"])

    def test_animas_loras_reach_every_layer(self):
        seen = []

        def look(engine, job, args, *a, run=vulkan.Engine.run):
            folder = os.path.join(paths.base, args[args.index("--lora-model-dir") + 1])
            seen.extend(sorted(vulkan.tensors(os.path.join(folder, name))) for name in re.findall("<lora:([^:]+):0.7000>", args[args.index("-p") + 1]))
            return run(engine, job, args, *a)
        with unittest.mock.patch.object(vulkan.Engine, "run", look):
            draw(self.anima(loras=["dots.safetensors", "gr\u00f6\u00dfe.safetensors"]))
        q = "diffusion_model.blocks.0.cross_attn.q_proj"
        self.assertEqual(seen[0], [q + ".lora_A.weight", q + ".lora_B.weight"])
        self.assertEqual(sorted({k.rsplit(".lora_", 1)[0] for k in seen[1] if "lora_down" in k}),   # not the one for the text encoder
                         ["diffusion_model.blocks.0.adaln_modulation_mlp.1", q, "diffusion_model.blocks.0.self_attn.output_proj", "diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj"])
        self.assertEqual((len(seen[1]), self.value("--lora-apply-mode")), (12, "at_runtime"))

    def test_the_wrong_files_for_anima(self):
        for g, words in ((self.anima("klein.safetensors"), "isn't an Anima model"), (self.anima("anima-half.gguf"), "Download it again"), (self.anima(te="big.safetensors"), "isn't Anima's text encoder"),
                         (self.anima(vae="sd.safetensors"), "needs qwen_image_vae"), (self.anima(loras=["v-other.safetensors"]), "no layer of the model matches"),
                         (picture("v-sd15.safetensors", **{"4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen.safetensors"}}, "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}}}), "pick another one")):
            with self.assertRaisesRegex(ValueError, words):
                draw(g)
        self.assertIn("too old for this kind of model", self.engine.reason(1, "[ERROR] stable-diffusion.cpp:290  - get sd version from file failed: ''"))
        nodes.ENGINE = sd.Engine(cpu=True)
        with self.assertRaisesRegex(graph.GraphError, "Anima.* isn't in Kōbō yet"):
            graph.check(self.anima())

    def test_stop_ends_the_program(self):
        class Stops(Job):
            def check(self, t=[]):
                t.append(1)
                if len(t) > 8:
                    raise graph.Interrupted()
        with self.assertRaises(graph.Interrupted):
            draw(picture("v-sd15.safetensors", prompt="hang"), job=Stops())
        self.assertIsNotNone(self.engine.running.poll())

    def test_smaller_parts_when_the_card_is_full(self):
        draw(picture("v-sd15.safetensors", prompt="toobig"))
        self.assertEqual([self.value("--max-vram", i) for i in (0, 1)], ["2.8", "1.68"])
        draw(picture("v-sd15.safetensors", prompt="toobig again"))
        self.assertEqual(len(self.asked()), 3)   # it remembers

    def test_what_goes_wrong_is_said(self):
        ck, other = "v-sd15.safetensors", {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1], "strength_model": 1, "strength_clip": 0.5}}
        uneven = picture(ck, [("my styles/v sd15.safetensors", 1)])
        uneven["30"]["inputs"].update(other["inputs"])
        for g, words in ((picture(ck, prompt="broken"), "something broke"), (picture(ck, [("v-other.safetensors", 1)]), "no layer of the model matches"),
                         (uneven, "same strength"), (picture(ck, prompt="embedding:easy"), "textual inversions")):
            with self.assertRaisesRegex(Exception, words):
                draw(g)
        with unittest.mock.patch.object(vulkan.os, "name", "nt"), self.assertRaisesRegex(ValueError, "plain letters"):
            vulkan.file_arg("models/checkpoints/größe.safetensors")
        self.assertIn("vc_redist", self.engine.reason(3221225781, ""))
        with self.assertRaises(vulkan.Unusable):
            vulkan.Engine(os.path.join(TMP.name, "nothing-here"))

    def test_prompts_mean_the_same(self):
        for typed, sent in (("a cat", "a cat"), ("(red:1.3) hat", "(red:1.300) hat"), ("((red))", "(red:1.210)"), (r"rem \(re:zero\)", r"rem \(re:zero)"),
                            ("[soft] BREAK light", "soft break light"), ("<lora:x:1> a", "< lora:x:1> a"), (r"(a \(b\) c:0.8)", r"(a \(b:0.800))( c:0.800)")):
            self.assertEqual(vulkan.prompt_arg(typed), sent)

    def test_upscaling(self):
        from PIL import Image
        from spandrel.architectures.ESRGAN import ESRGAN
        os.makedirs(os.path.join(paths.models_dir, "upscale_models"), exist_ok=True)
        torch.save(ESRGAN(num_filters=8, num_blocks=1, scale=4).state_dict(), os.path.join(paths.models_dir, "upscale_models", "4x_v.pth"))
        Image.new("RGB", (40, 24), (90, 120, 30)).save(os.path.join(paths.get_input_directory(), "v.png"))
        got = draw({"1": {"class_type": "LoadImage", "inputs": {"image": "v.png"}}, "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x_v.pth"}},
                    "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
                    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LoRA-Lab/upscaled/v", "images": ["3", 0]}}})[0]
        self.assertEqual((got.shape, len(self.asked())), ((1, 96, 160, 3), 1))

    def test_windows_tells_the_cards_memory(self):
        cards = {"0000": {"DriverDesc": "Intel(R) HD Graphics"}, "0001": {"DriverDesc": "Radeon RX 580 Series", "HardwareInformation.qwMemorySize": 4 * vulkan.GB}, "Properties": None}

        class Key(dict):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        def open_key(root, name):
            if root == "HKLM":
                return Key(cards)
            if root[name] is None:
                raise PermissionError(name)
            return Key(root[name])

        def value(key, name):
            if name not in key:
                raise FileNotFoundError(name)
            return key[name], 11
        reg = types.SimpleNamespace(HKEY_LOCAL_MACHINE="HKLM", OpenKey=open_key, QueryInfoKey=lambda k: (len(k), 0, 0), EnumKey=lambda k, i: list(k)[i], QueryValueEx=value)
        with unittest.mock.patch.dict(sys.modules, winreg=reg), unittest.mock.patch.object(vulkan.os, "name", "nt"):
            self.assertEqual(vulkan.card(), ("Radeon RX 580 Series", 4 * vulkan.GB))


class Steps(unittest.TestCase):
    def test_wrong_jobs_are_refused_with_a_reason(self):
        for change, words in (({"8": {"class_type": "TrainLoraNode", "inputs": {}}}, "Training a LoRA isn't in Kōbō yet"),
                              ({"10": {"class_type": "ImageInvert", "inputs": {}}}, "Nothing in this job saves"), ({"99": {"class_type": "Whatever"}}, "Whatever")):
            with self.assertRaisesRegex(graph.GraphError, words):
                graph.check(picture("sdxl.safetensors", **change))
        with self.assertRaises(graph.GraphError) as e:
            graph.check(picture("../secret.safetensors"))
        self.assertIn("Not found", str(e.exception.body))
        loop = picture("sdxl.safetensors")
        loop["3"]["inputs"]["clip"] = ["3", 0]
        model_file("sdxl")
        with self.assertRaisesRegex(graph.GraphError, "circle"):
            graph.check(loop)

    def test_a_face_is_cut_out_and_pasted_back(self):
        import facefix
        image = torch.rand(1, 90, 120, 3)
        face, region = facefix.crop_face(image, [{"x": 5, "y": 5, "width": 4, "height": 4}, {"x": 100, "y": 40, "width": 20, "height": 16}], size=40)
        self.assertEqual((tuple(face.shape), region), ((1, 40, 40, 3), {"x": 80, "y": 28, "side": 40}))   # the larger one, inside the picture
        self.assertTrue(torch.allclose(facefix.paste_face(image, face, region), image, atol=1e-5))
        white = facefix.paste_face(image, torch.ones_like(face), region)
        self.assertGreater(float(white[0, 48, 100].min()), 0.99)
        white[:, 28:68, 80:120] = image[:, 28:68, 80:120]
        self.assertTrue(torch.equal(white, image))   # nothing outside the crop changed
        with self.assertRaisesRegex(ValueError, "No face"):
            facefix.crop_face(image, [])

    def test_pictures_only_go_in_the_output_folder(self):
        with self.assertRaises(ValueError):
            nodes.save_image(Job(), torch.zeros(1, 8, 8, 3), "../../escaped")
        for bad in ("../user/x.png", "/etc/passwd", "../secret.png [output]"):
            with self.assertRaises(ValueError):
                nodes.picture_path(bad)


if __name__ == "__main__":
    part = re.fullmatch(r"part=(\d)/(\d)", sys.argv[-1])   # every nth test, so that test_engine.py can run them side by side
    if not part:
        unittest.main()
    mine = [t for suite in unittest.defaultTestLoader.loadTestsFromModule(sys.modules["__main__"]) for t in suite][int(part[1]) - 1::int(part[2])]
    sys.exit(not unittest.TextTestRunner().run(unittest.TestSuite(mine)).wasSuccessful())
