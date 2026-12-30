"""Starts Kōbō's own server like kobo_app.py does, but with tiny random models. Options as for kobo_app.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kobo_app
import tiny

o = kobo_app.options()
sd = kobo_app.engine_module("sd")
sd.CONFIGS = os.path.join(o.data, "configs")
if not os.path.isdir(sd.CONFIGS):
    tiny.configs(os.path.dirname(os.path.abspath(sd.__file__)), sd.CONFIGS)
    models = os.path.join(o.data, "models")
    for name, family, seed in (("illustriousTiny", "sdxl", 0), ("animeTiny15", "sd15", 1)):
        weights = tiny.checkpoint(os.path.join(models, "checkpoints", name + ".safetensors"), tiny.models(sd.CONFIGS, family, seed))
        if family == "sdxl":
            for i in (1, 2):
                tiny.lora(os.path.join(models, "loras", f"style{i}.safetensors"), weights, seed=i)
kobo_app.serve(o)
