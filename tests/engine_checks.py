"""Checks of Kōbō's own drawing engine with tiny random models (tiny.py). test_engine.py runs this in a process of its own,
because the other tests replace torch with a stand-in."""
import math
import os
import re
import sys
import tempfile
import types
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kobo_app
import tiny

paths, graph, sampling = (kobo_app.engine_module(n) for n in ("paths", "graph", "sampling"))
sd, nodes, text = (kobo_app.engine_module(n) for n in ("sd", "nodes", "text"))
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
