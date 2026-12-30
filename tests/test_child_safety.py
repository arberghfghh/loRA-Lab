# The guide promises these filters are "always on". They were once blanked without anything failing, hence these tests.
import json
import os
import re
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kobo_cli
import stub

stub.load()
from kobo import llm, loramerge

JS = stub.app_js()


def js_string(name):
    return re.search(rf'^const {name} = "(.*)";$', JS, re.M).group(1)


class Lists(unittest.TestCase):
    def test_guards_are_filled(self):
        for name in ("NEG_GUARD", "CFG1_POS_GUARD", "CFG1_SAFE_GUARD", "KLEIN_POS_GUARD", "KLEIN_NEG_GUARD"):
            self.assertTrue(js_string(name).strip(), name)
        self.assertIn("child", js_string("NEG_GUARD"))
        self.assertIn("child", js_string("KLEIN_NEG_GUARD"))
        self.assertIn("adult", js_string("KLEIN_POS_GUARD"))
        self.assertIn("adult", js_string("CFG1_POS_GUARD"))
        self.assertIn("Number(e.cfg) <= 1 ? CFG1_POS_GUARD", JS)   # a model doesn't see the negative prompt at CFG 1
        self.assertEqual(js_string("CFG1_POS_GUARD"), kobo_cli.CFG1_POS_GUARD)
        for cfg, end in ((1, kobo_cli.CFG1_POS_GUARD), (6.5, "a knight")):
            g = {"5": {"class_type": "CLIPTextEncode", "inputs": {"text": "old"}}, "8": {"class_type": "KSampler", "inputs": {"positive": ["5", 0], "cfg": cfg, "seed": 1}},
                 "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LoRA-Lab/x"}}}
            self.assertTrue(kobo_cli.make_graph(g, "a knight", 2, None, "LoRA-Lab/cli/x")["5"]["inputs"]["text"].endswith(end))
        self.assertIn('Number(e.cfg) <= 1 && (opts.neg || "").includes(STORY_NEG.safe) ? CFG1_SAFE_GUARD', JS)

    def test_lora_check_is_the_same_on_page_and_server(self):
        page = json.loads(re.search(r"^const CHILD_TRAIN_TAGS = new Set\((\[.*\])\);$", JS, re.M).group(1))
        self.assertTrue(loramerge.CHILD_TAGS)
        self.assertEqual(set(page), loramerge.CHILD_TAGS)


class Characters(unittest.TestCase):
    def test_child_characters_are_refused_in_adult_prompts(self):
        for name in llm.CHILD_CHARACTERS:
            named = llm._named_tags(f"{name} on a beach")
            self.assertEqual([c for _, c in named], ["4"], name)
            with self.assertRaises(ValueError, msg=name):
                llm._refuse_children(named, True)
            llm._refuse_children(named, False)   # a safe picture in General is fine

    def test_grown_up_characters_are_not(self):
        llm._refuse_children(llm._named_tags("Raiden Shogun and Frieren on a beach"), True)


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class Prompts(unittest.TestCase):
    def clean(self, *cases, adult=False):
        """What childSafe() in web/app.js makes of each (text, photo): the text that is left, or None when it refuses."""
        block = JS[JS.index("const CHILD_WORDS ="):JS.index('// "portrait" / "landscape" typed')]
        helpers = "\n".join(re.search(rf"^const {n} = .*$", JS, re.M).group(0) for n in ("splitTags", "normTag"))
        code = f"""const adultMode = () => {json.dumps(adult)};\n{helpers}\n{block}
            const run = ([t, photo]) => {{ try {{ return childSafe(t, photo); }} catch (e) {{ if (!e.refused) throw e; return null; }} }};
            console.log(JSON.stringify({json.dumps(cases)}.map(run)));"""
        return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True, encoding="utf-8").stdout)

    def test_every_listed_word_is_caught(self):
        words = sorted(llm.BLOCKED_TAGS | (loramerge.CHILD_TAGS))
        self.assertEqual(self.clean(*[(w, False) for w in words]), [""] * len(words))

    def test_tags_are_taken_out(self):
        cases = {
            "kid, playground, swing": "playground, swing",
            "1girl, aged_down, beach": "1girl, beach",
            "(kid:1.2), swing": "swing",
            "(kid, swing:1.2), sky": "(swing:1.2), sky",
            "(swing, kid:1.2), sky": "(swing:1.2), sky",
            "((swing, kid)), sky": "((swing)), sky",
            "sky, (kid, child:1.2), swing": "sky, swing",
            "12 year old girl, park": "park",
            "15yo, park": "park",
            # nothing to do with children: left exactly as typed
            "baby blue dress,  baby's-breath": "baby blue dress,  baby's-breath",
            "1girl, 25 years old, kidney beans": "1girl, 25 years old, kidney beans",
            "gothic lolita, school uniform": "gothic lolita, school uniform",
            "raiden shogun (genshin impact)": "raiden shogun (genshin impact)",
        }
        self.assertEqual(self.clean(*[(t, False) for t in cases]), list(cases.values()))

    def test_sentences_are_refused(self):
        self.assertEqual(self.clean(("A kid on a swing in the park.", True), ("A 12-year-old girl reading.", True),
                                    ("A woman on a swing in the park.", True)), [None, None, "A woman on a swing in the park."])

    def test_adult_workspace_is_stricter(self):
        tags = ["teen", "schoolgirl"] + [rf"{n.lower()} \(genshin impact\)" for n in llm.CHILD_CHARACTERS]
        text = ", ".join(["sky", *tags, "beach"])
        self.assertEqual(self.clean((text, False), adult=True), ["sky, beach"])
        self.assertEqual(self.clean((text, False)), [text])


if __name__ == "__main__":
    unittest.main()
