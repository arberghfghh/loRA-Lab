import os
import subprocess
import sys
import unittest
from unittest import mock

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stub

stub.load()
from kobo import gallery, rpgmaker


class Server(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = TestClient(TestServer(stub.app()))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, path, body, remote=None, **headers):
        """remote: pretend the request came from this address."""
        with mock.patch("aiohttp.web.BaseRequest.remote", remote or "127.0.0.1"):
            r = await self.client.post(path, json=body, headers=headers)
            return r.status, await r.json()


class Start(Server):
    async def test_every_module_loads_and_the_page_gets_its_routes(self):
        kobo = stub.load()
        self.assertEqual([k for k, v in vars(kobo).items() if type(v).__name__ == "_Missing"], [])
        self.assertGreater(len([r for r in self.client.app.router.routes() if "/lora-lab/" in r.resource.canonical]), 100)
        r = await self.client.get("/lora-lab/edition")
        self.assertEqual((await r.json())["engines"], ["sdxl", "sd15"])


    async def test_what_the_models_window_offers(self):
        st = await (await self.client.get("/lora-lab/models")).json()
        groups = {g["id"] for g in st["groups"]}
        self.assertEqual([i["id"] for i in st["items"] if i["group"] not in groups], [])
        self.assertEqual({i["id"]: i["engine"] for i in st["items"] if "engine" in i}, {"anima": "anima", "speed15": "sd15", "speedxl": "sdxl"})   # the page leaves out what it can't draw with


class OnlyOnThisPc(Server):
    """Whoever picks "the RPG Maker program" runs it with the next click, so only a page on the PC that runs Kōbō may."""
    async def test_other_devices_and_tunnels_are_refused(self):
        for remote, headers in (("192.168.1.20", {}), ("127.0.0.1", {"Host": "kobo.example.com"}), ("127.0.0.1", {"Host": "192.168.1.5:8188"}),
                                ("127.0.0.1", {"X-Forwarded-For": "203.0.113.9"})):
            for path, body in (("rpg/settings", {"exe": sys.executable}), ("rpg/open", {"project": stub.BASE.name}), ("workflow/folder", {"folder": stub.BASE.name})):
                with self.subTest(remote=remote, headers=headers, path=path), mock.patch.object(subprocess, "Popen") as popen:
                    status, _ = await self.post("/lora-lab/" + path, body, remote, **headers)
                    self.assertEqual(status, 403)
                    popen.assert_not_called()

    async def test_this_pc_can(self):
        for headers in ({}, {"Host": "localhost:8188"}, {"Host": "[::1]:8188"}):
            status, r = await self.post("/lora-lab/rpg/settings", {"exe": sys.executable}, **headers)
            self.assertEqual((status, r["exe"]), (200, sys.executable))
        await self.post("/lora-lab/rpg/settings", {"exe": ""})

    async def test_form_posts_from_other_sites_are_refused(self):
        for path in ("rpg/settings", "rpg/open"):
            r = await self.client.post("/lora-lab/" + path, data='{"exe": ""}', headers={"Content-Type": "text/plain"})
            self.assertEqual(r.status, 400)

    def test_no_editor_is_a_clear_message(self):
        project = os.path.join(stub.BASE.name, "game")
        os.makedirs(os.path.join(project, "data"), exist_ok=True)
        for f in ("Game.rpgproject", os.path.join("data", "System.json")):
            open(os.path.join(project, f), "w").close()
        with mock.patch.object(rpgmaker, "os", mock.Mock(spec=["path"], path=os.path)), self.assertRaisesRegex(ValueError, "isn't found"):
            rpgmaker.open_project(project, [])


class Favourites(Server):
    def setUp(self):
        os.makedirs(gallery.ROOT, exist_ok=True)
        os.makedirs(os.path.dirname(gallery.PATH), exist_ok=True)
        self.image = {"filename": "a.png", "subfolder": "LoRA-Lab"}
        self.file = os.path.join(gallery.ROOT, "a.png")
        Image.new("RGB", (8, 8)).save(self.file)
        if os.path.exists(gallery.PATH):
            os.remove(gallery.PATH)

    async def test_star_and_set(self):
        self.assertEqual((await self.post("/lora-lab/images/mark", {"image": self.image, "fav": True}))[1], {"fav": True})
        _, st = await self.post("/lora-lab/images/sets/save", {"name": "Best"})
        _, st = await self.post("/lora-lab/images/sets/images", {"id": st["id"], "images": [self.image]})
        self.assertEqual(st["images"], ["LoRA-Lab/a.png"])

    async def test_an_unreadable_file_is_never_overwritten(self):
        broken = ['{"images": {"LoRA-Lab/old.png": {"fav": true}}, "sets": [],}', "[]", '{"images": [], "sets": []}', '{"images": {}, "sets": [{"id": "x"}]}', ""]
        for text in broken:
            with open(gallery.PATH, "w", encoding="utf-8") as f:
                f.write(text)
            for path, body in (("mark", {"image": self.image, "fav": True}), ("sets/save", {"name": "New"}), ("sets/delete", {"id": "x"}),
                               ("sets/images", {"id": "x", "images": [self.image]}), ("delete", {"images": [self.image]})):
                with self.subTest(text=text, path=path):
                    status, r = await self.post("/lora-lab/images/" + path, body)
                    self.assertEqual(status, 400)
                    self.assertIn("nothing was changed", r["error"])
                    with open(gallery.PATH, encoding="utf-8") as f:
                        self.assertEqual(f.read(), text)
                    self.assertTrue(os.path.isfile(self.file))
            self.assertEqual((await self.client.get("/lora-lab/images")).status, 200)   # the pictures still show
            r = await self.client.get("/lora-lab/images/sets")
            self.assertIn("can't be read", (await r.json())["error"])   # and the page hears why the stars are gone

    async def test_export_works_without_windows(self):
        ids = []
        for name in ("Raiden", "Raiden!"):   # the same cleaned name: the second folder gets the id behind it
            _, st = await self.post("/lora-lab/images/sets/save", {"name": name})
            await self.post("/lora-lab/images/sets/images", {"id": st["id"], "images": [self.image]})
            ids.append(st["id"])
        package = sys.modules["kobo"]
        no_startfile = mock.Mock(spec=["path"], path=os.path)
        with mock.patch.object(package, "os", no_startfile), mock.patch.object(package.subprocess, "Popen", side_effect=FileNotFoundError("no desktop")) as popen:
            for what in ("export", "prompts"):
                status, r = await self.post("/lora-lab/images/sets/" + what, {"id": ids[1]})
                self.assertEqual((status, r["count"]), (200, 1))
                self.assertIn("Raiden_" + ids[1][:12], r.get("folder") or r["file"])
            self.assertEqual(popen.call_count, 2)
            await self.post("/lora-lab/images/sets/export", {"id": ids[1]}, "192.168.1.20")   # from a phone: nothing opens on the PC
            self.assertEqual(popen.call_count, 2)


if __name__ == "__main__":
    unittest.main()
