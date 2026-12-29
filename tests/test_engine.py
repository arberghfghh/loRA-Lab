"""The server and the drawing engine. The drawing checks need PyTorch and diffusers (requirements-app.txt) and are skipped without them;
the server's own are always run."""
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kobo_app

NEEDS = ("torch", "diffusers", "transformers", "peft", "spandrel", "scipy")
paths, graph, server = (kobo_app.engine_module(n) for n in ("paths", "graph", "server"))


def _have(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:   # another test's stand-in
        return True


@unittest.skipUnless(all(map(_have, NEEDS)), "needs the packages in requirements-app.txt")
class Engine(unittest.TestCase):
    """engine_checks.py in processes of their own: other tests replace torch with a stand-in."""
    def test_drawing(self):
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"}
        runs = [subprocess.Popen([sys.executable, os.path.join(HERE, "engine_checks.py"), f"part={i}/3"], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") for i in (1, 2, 3)]
        for r in runs:
            out = r.communicate()[0]
            self.assertEqual(r.returncode, 0, out[-6000:])
            self.assertRegex(out, r"Ran [1-9]")


class Server(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kobo-server-")
        old = paths.base, paths.models_dir
        self.addCleanup(lambda: (setattr(paths, "base", old[0]), setattr(paths, "models_dir", old[1]), self.tmp.cleanup()))
        paths.setup(self.tmp.name)

        @graph.node("TestSave", output=True)
        def save(job, text="", wait=False, fail=False):
            for i in range(1000 if wait else 2):
                job.progress(i, 2)
                if wait:
                    import time
                    time.sleep(0.01)
            if fail:
                raise RuntimeError("no luck")
            job.saved([{"filename": text + ".png", "subfolder": "", "type": "output"}])
            return ()
        self.addCleanup(graph.NODES.pop, "TestSave")
        self.server = server.Server()
        self.client = TestClient(TestServer(self.server.build(os.path.join(os.path.dirname(HERE), "web"), "/extensions/x/index.html")))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def queue(self, **inputs):
        r = await self.client.post("/prompt", json={"prompt": {"1": {"class_type": "TestSave", "inputs": inputs}}, "client_id": "me"})
        return r.status, await r.json()

    async def finished(self, pid):
        for _ in range(300):
            h = await (await self.client.get("/history/" + pid)).json()
            if h:
                return h[pid]
            await asyncio.sleep(0.02)
        self.fail("the job never finished")

    async def test_a_job_from_start_to_finish(self):
        ws = await self.client.ws_connect("/ws?clientId=me")
        self.assertEqual((await ws.receive_json())["type"], "status")
        status, body = await self.queue(text="a")
        self.assertEqual(status, 200)
        entry = await self.finished(body["prompt_id"])
        self.assertEqual(entry["status"]["status_str"], "success")
        self.assertEqual(entry["outputs"]["1"]["images"][0]["filename"], "a.png")
        seen = []
        while seen[-1:] != ["execution_success"]:
            seen.append((await ws.receive_json(timeout=5))["type"])
        for kind in ("execution_start", "progress", "executed"):
            self.assertIn(kind, seen)

    async def test_a_failed_job_says_why_and_the_next_one_runs(self):
        first, second = (await self.queue(fail=True))[1], (await self.queue(text="b"))[1]
        entry = await self.finished(first["prompt_id"])
        self.assertEqual(entry["status"]["status_str"], "error")
        self.assertEqual(dict(entry["status"]["messages"])["execution_error"]["exception_message"], "no luck")
        self.assertEqual((await self.finished(second["prompt_id"]))["status"]["status_str"], "success")

    async def test_stop_and_remove(self):
        running, waiting = (await self.queue(wait=True))[1]["prompt_id"], (await self.queue(text="c"))[1]["prompt_id"]
        await asyncio.sleep(0.1)
        q = await (await self.client.get("/queue")).json()
        self.assertEqual([[e[1] for e in q[k]] for k in ("queue_running", "queue_pending")], [[running], [waiting]])
        await self.client.post("/queue", json={"delete": [waiting]})
        await self.client.post("/interrupt", json={"prompt_id": waiting})   # not the running one: nothing happens
        await asyncio.sleep(0.1)
        self.assertEqual(self.server.prompt_queue.running.id, running)
        await self.client.post("/interrupt", json={"prompt_id": running})
        self.assertIn("execution_interrupted", dict((await self.finished(running))["status"]["messages"]))
        self.assertEqual(await (await self.client.get("/history/" + waiting)).json(), {})

    async def test_jobs_it_cant_do(self):
        r = await self.client.post("/prompt", json={"prompt": {"1": {"class_type": "SaveGLB", "inputs": {}}}})
        self.assertEqual(r.status, 400)
        self.assertIn("Image to 3D isn't in Kōbō yet", (await r.json())["error"]["message"])

    async def test_other_web_sites_are_kept_out(self):
        host = f"127.0.0.1:{self.client.port}"
        for method, path, headers, want in (
                ("GET", "/queue", {"Origin": "https://evil.example"}, 403), ("GET", "/ws", {"Origin": "https://evil.example"}, 403),
                ("GET", "/queue", {"Host": "evil.example"}, 403), ("POST", "/free", {"Sec-Fetch-Site": "cross-site"}, 403),
                ("GET", "/queue", {"Origin": "http://" + host, "Host": host}, 200), ("GET", "/queue", {"Host": "192.168.1.5:8188"}, 200),
                ("POST", "/queue", {"Content-Type": "text/plain"}, 400)):
            with self.subTest(path, **headers):
                r = await self.client.request(method, path, headers=headers, data=b"{}" if method == "POST" else None)
                self.assertEqual(r.status, want)

    async def test_files_outside_its_folders_stay_private(self):
        with open(os.path.join(paths.get_user_directory(), "secret.png"), "w") as f:
            f.write("x")
        with open(os.path.join(paths.models_dir, "secret.safetensors"), "wb") as f:
            f.write(b"\0" * 8)
        for url in ("/view?filename=../user/secret.png", "/view?filename=secret.png&subfolder=../user", "/view?type=user&filename=secret.png",
                    "/view_metadata/loras?filename=../secret.safetensors", "/view_metadata/..?filename=models/secret.safetensors"):
            with self.subTest(url):
                self.assertEqual((await self.client.get(url)).status, 404)

    async def test_uploads(self):
        from aiohttp import FormData

        async def up(name, data, **more):
            form = FormData(more, quote_fields=False)
            form.add_field("image", data, filename=name)
            r = await self.client.post("/upload/image", data=form)
            return r.status, await r.json()
        self.assertEqual(await up("../../a.png", b"one", subfolder="lora-lab"), (200, {"name": "a.png", "subfolder": "lora-lab", "type": "input"}))
        self.assertEqual((await up("a.png", b"two", subfolder="lora-lab"))[1]["name"], "a (1).png")
        self.assertEqual((await up("a.png", b"two", subfolder="lora-lab"))[1]["name"], "a (1).png")   # the same picture again
        self.assertEqual((await up("a.svg", b"<svg/>"))[0], 400)
        self.assertEqual((await up("a.png", b"x", subfolder="../../out"))[0], 400)

    async def test_model_lists(self):
        os.makedirs(os.path.join(paths.models_dir, "loras", "sub"))
        head = json.dumps({"__metadata__": {"ss_base_model_version": "sdxl"}}).encode()
        with open(os.path.join(paths.models_dir, "loras", "sub", "x.safetensors"), "wb") as f:
            f.write(len(head).to_bytes(8, "little") + head)
        open(os.path.join(paths.models_dir, "loras", "notes.txt"), "w").close()
        self.assertEqual(await (await self.client.get("/models/loras")).json(), [os.path.join("sub", "x.safetensors")])
        self.assertEqual(await (await self.client.get("/view_metadata/loras?filename=sub%5Cx.safetensors")).json(), {"ss_base_model_version": "sdxl"})
        self.assertEqual(await (await self.client.get("/object_info/UNETLoader")).json(), {})

    async def test_what_a_lora_is_for(self):
        for i, (layer, shape, want) in enumerate((
                ("lora_unet_blocks_0_cross_attn_q_proj.lora_down.weight", [4, 2048], "anima"), ("diffusion_model.blocks.3.self_attn.output_proj.lora_A.weight", [4, 2048], "anima"),
                ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight", [4, 768], "sd15"), ("unet.up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight", [4, 2048], "sdxl"),
                ("diffusion_model.blocks.0.cross_attn.q.lora_A.weight", [4, 5120], None), ("lora_unet_mid_block_attn2_to_k.lora_down.weight", [], None))):   # another model's; a broken file
            head = json.dumps({layer: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]}}).encode()
            with open(os.path.join(paths.get_folder_paths("loras")[0], f"kind{i}.safetensors"), "wb") as f:
                f.write(len(head).to_bytes(8, "little") + head)
            r = await self.client.get(f"/view_metadata/loras?filename=kind{i}.safetensors")
            with self.subTest(layer):
                self.assertEqual((await r.json())["kobo_family"] if r.status == 200 else None, want)


if __name__ == "__main__":
    unittest.main()
