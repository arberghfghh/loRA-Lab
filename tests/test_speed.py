# Best, Balanced and Fast: which settings each one gives, run from the page's own code.
import json
import os
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stub

JS = stub.app_js()
PAGE = f"""
const stem = (n) => n.replace(/\\.[^.]+$/, "").split(/[\\\\/]/).pop();
let S = {{ engine: "sdxl" }}, lists = {{ guess: true, speed: [] }}, loraInfo = {{}};
{JS[JS.index("const ENGINE_DEFAULTS"):JS.index("// Fixed prompts and trigger words")]}
{JS[JS.index("const MODEL_SPECS"):JS.index("// The settings a job runs with on another model")]}
{JS[JS.index("function setSpeed("):JS.index("function pickSpeed(")]}
const files = (family, ...names) => {{ for (const n of names) loraInfo[n] = {{ family }}; lists.speed = Object.keys(loraInfo).filter(speedKind); }};
const now = (e) => [e.steps, e.cfg, e.sampler, e.scheduler, speedOf(e)].join(" ");
"""


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class Speed(unittest.TestCase):
    def run_js(self, code):
        out = subprocess.run(["node", "-e", PAGE + code], capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout)

    def test_which_files_are_speed_loras(self):
        got = self.run_js("""files("sdxl", "sdxl_lcm_lora.safetensors", "sdxl_lightning_4step_lora.safetensors", "sub/SDXL-Lightning-8steps-lora.safetensors", "lightning_mage.safetensors", "Lightning strike v2.safetensors");
            files("sd15", "lcm-lora-sdv1-5.safetensors", "LCM_LoRA_Weights_SD15.safetensors", "calcmania.safetensors", "sdxl_lightning_8step_lora_copy.safetensors");
            const best = {}; for (S.engine of ["sdxl", "sd15", "anima"]) best[S.engine] = speedLora() ?? null;
            console.log(JSON.stringify([lists.speed.map(stem), best]));""")
        self.assertEqual(sorted(got[0]), ["LCM_LoRA_Weights_SD15", "SDXL-Lightning-8steps-lora", "lcm-lora-sdv1-5", "sdxl_lcm_lora", "sdxl_lightning_4step_lora"])
        self.assertEqual(got[1], {"sdxl": "sub/SDXL-Lightning-8steps-lora.safetensors", "sd15": "lcm-lora-sdv1-5.safetensors", "anima": None})   # Lightning before LCM, 8 steps before 4

    def test_each_speed_keeps_its_own_settings(self):
        got = self.run_js("""files("sdxl", "sdxl_lightning_8step_lora.safetensors"); const e = {}, seen = [];
            const set = (o) => { Object.assign(e, o); e.specs[specKey(e, e.model)] = Object.fromEntries(SPEC_KEYS.map(k => [k, e[k]])); };
            setModel(e, "a.safetensors"); seen.push(now(e));
            set({ steps: 40, cfg: 5 }); setSpeed(e, "balanced"); seen.push(now(e));      // the same steps, half of them worked out
            setSpeed(e, "fast"); seen.push(now(e));
            set({ cfg: 1.5 }); setModel(e, "b.safetensors"); seen.push(now(e));          // only changed for the other model
            setModel(e, "a.safetensors"); seen.push(now(e));
            setSpeed(e, "best"); seen.push(now(e));
            console.log(JSON.stringify(seen));""")
        self.assertEqual(got, ["28 6 euler_ancestral normal best", "40 5 euler_ancestral normal balanced", "8 1 euler sgm_uniform fast", "8 1 euler sgm_uniform fast",
                               "8 1.5 euler sgm_uniform fast", "40 5 euler_ancestral normal best"])

    def test_when_a_speed_cant_be_used(self):
        got = self.run_js("""const e = { ...ENGINE_DEFAULTS.sdxl }, t = (speed, o = {}) => speedOf({ ...e, speed, ...o });
            const seen = [t("fast"), t("balanced"), t("balanced", { steps: 12 }), t("balanced", { sampler: "heun" }), t(undefined), (lists.guess = false, t("balanced"))];
            S.engine = "anima"; lists.guess = true; const turbo = {}; setModel(turbo, "anima-turbo-v1.2.safetensors"); setSpeed(turbo, "balanced"); seen.push(now(turbo));
            console.log(JSON.stringify(seen));""")
        self.assertEqual(got, ["best", "balanced", "best", "best", "best", "best", "10 1 euler simple best"])

    def test_it_says_why(self):
        got = self.run_js("""let e; const E = () => e, why = (model, o) => { e = {}; setModel(e, model); Object.assign(e, o); return ["best", "balanced", "fast"].map(speedOff); };
            files("sdxl", "sdxl_lightning_8step_lora.safetensors");
            const seen = [why("a", {}), why("a", { speed: "fast", steps: 8 }), why("a", { steps: 12 }), why("a", { sampler: "heun" })];
            lists.guess = false; seen.push(why("a", {})); lists.guess = true;
            S.engine = "anima"; seen.push(why("anima-base.safetensors", {}), why("anima-turbo.safetensors", {}));
            console.log(JSON.stringify(seen.map(w => w.map(t => (t.match(/16 steps|heun|newer|Turbo is|its Turbo/) || [t])[0]))));""")
        self.assertEqual(got, [["", "", ""], ["", "", ""], ["", "16 steps", ""], ["", "heun", ""], ["", "newer", ""], ["", "", "its Turbo"], ["", "Turbo is", "Turbo is"]])
