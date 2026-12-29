# Kōbō

Kōbō is an app that runs on its own (early version, see [Without ComfyUI](#without-comfyui)) or on top of your
**ComfyUI**. You write one prompt, pick some LoRAs, and Kōbō makes one
image per LoRA with the same seed, so you can compare them side by side. It also helps you write prompts, keep
characters consistent, start from photos, and clean up images afterwards.

Everything runs on your own computer. Nothing is uploaded anywhere. No drawing models or LoRAs are included: it uses
the ones on your computer.

**New here? Start with the [Starter guide](STARTER_GUIDE.md).** The full guide is [web/USER_GUIDE.md](web/USER_GUIDE.md),
also under **Guide** inside the app.

## Without ComfyUI

Kōbō has its own server and drawing engine, built on Hugging Face's diffusers. It's an early version:

| Works | Not yet (use ComfyUI for these) |
|---|---|
| SDXL (Illustrious, Pony, NoobAI…) and SD 1.5 checkpoints | Anima, Klein, Z-Image, `.gguf` models |
| LoRA and LoCon files, several at once, with strengths | DoRA, LoHa and LoKr files, textual inversions |
| Starting from a reference picture, 4× upscale | Pose and sketch, face and style reference, two-people prompts |
| Workflow, chat, stories, manga, games, novels, image info, tagging | Training a LoRA, image to 3D, fix face, background removal, upscale + redraw |

Install, in this folder, with Python 3.11 or newer (about 6 GB with PyTorch):

1. Make a Python environment for it: `python -m venv kobo-env`
2. Install PyTorch **for your graphics card** with the command [pytorch.org](https://pytorch.org/get-started/locally/)
   gives you, using `kobo-env\Scripts\python -m pip` in place of `pip` (`kobo-env/bin/python -m pip` on Linux and macOS).
3. `kobo-env\Scripts\python -m pip install -r requirements-app.txt`
4. `kobo-env\Scripts\python kobo_app.py`

The page opens by itself. Models and pictures go in a `Kobo` folder in your home folder: put checkpoints in
`Kobo/models/checkpoints` and LoRAs in `Kobo/models/loras`.

**Coming from ComfyUI?** Start it with your ComfyUI folder, `kobo_app.py --data C:\ComfyUI`, and your models, pictures,
characters and stories are all there. Close ComfyUI first, or add `--port 8189`. `--listen 0.0.0.0` lets phones on your
network open it, and `--help` lists the rest.

## Install in ComfyUI

Put this repo in its own folder in ComfyUI's `custom_nodes`, either with git:

```
cd ComfyUI/custom_nodes
git clone <this repo's URL> lora-lab
```

or with **Code → Download ZIP**: unzip it into `custom_nodes` (the files must sit directly in that folder).

Restart ComfyUI, then open `http://127.0.0.1:8188/kobo` (use your ComfyUI port if it isn't 8188; Comfy Desktop often
uses 8000).

Needs Python 3.10 or newer (the one ComfyUI runs on). Made on Windows. It loads on Linux too, but is less tested there;
macOS is untested.

Optional extras that some tabs use:

- [Ollama](https://ollama.com) for the AI writer (prompt help, stories, chat). The **Models** window pulls the writer
  model into it for you.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus),
  [ComfyUI_UltimateSDUpscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale),
  [comfyui-prompt-control](https://github.com/asagi4/comfyui-prompt-control),
  [ComfyUI-Detail-Daemon](https://github.com/Jonseed/ComfyUI-Detail-Daemon)
- `pip install bm25s` in ComfyUI's Python

## Tests

`python -m unittest discover -s tests` with ComfyUI's Python or Kōbō's own, from this folder. Neither needs to run. The
prompt filter tests also need Node.js, and the drawing engine's the packages in `requirements-app.txt`; they are skipped
without them. The engine is tested with tiny random models, so nothing is downloaded.

## License

GPL-3.0, see [LICENSE](LICENSE).

- The theme (`web/theme.css`) follows the design tokens of Mochi by bosen12 (GPL-3.0,
  https://github.com/bosen12/danbooru_tag_mochi).
- `engine/configs/clip_vocab.txt.gz`: OpenAI CLIP's word list, as shipped in
  [open_clip](https://github.com/mlfoundations/open_clip) (MIT, see `clip_vocab.LICENSE.txt` next to it).
- `ccip.py` is ported from [imgutils](https://github.com/deepghs/imgutils) (deepghs, MIT).
- IBM Plex Sans / Mono in `web/fonts`: SIL OFL-1.1.
- `web/danbooru_tags.csv`: tag names from Danbooru, in the a1111-sd-webui-tagcomplete format.
- The **Models** window downloads helper models (AI writer, upscaler, tagger, …) from their makers and shows each one's
  license next to it.
