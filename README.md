# Kōbō

Kōbō is an app that draws pictures on your own graphics card. You write one prompt, pick some LoRAs, and Kōbō makes one
image per LoRA with the same seed, so you can compare them side by side. It also helps you write prompts, keep
characters consistent, start from photos, and tell picture stories.

Everything runs on your own computer. Nothing is uploaded anywhere. No drawing models or LoRAs are included: you bring
your own.

**New here? Start with the [Starter guide](STARTER_GUIDE.md).** The full guide is [web/USER_GUIDE.md](web/USER_GUIDE.md),
also under **Guide** inside the app.

## What works

This is an early version, with its own drawing engine built on Hugging Face's diffusers (NVIDIA cards and Macs) and
stable-diffusion.cpp (AMD and Intel cards):

| Works | Not yet |
|---|---|
| SDXL (Illustrious, Pony, NoobAI…) and SD 1.5 checkpoints | Anima, Klein, Z-Image, `.gguf` models |
| LoRA and LoCon files, several at once, with strengths | DoRA, LoHa and LoKr files, textual inversions |
| Starting from a reference picture, 4× upscale | Pose and sketch, face and style reference, two-people prompts |
| Workflow, chat, stories, manga, games, novels, image info, tagging | Training a LoRA, image to 3D, fix face, background removal, upscale + redraw |

## Install

You need Python 3.11 or newer and about 6 GB of disk space for the packages. In this folder:

1. Make a Python environment for it: `python -m venv kobo-env`
2. NVIDIA cards only: install PyTorch **for your card** with the command [pytorch.org](https://pytorch.org/get-started/locally/)
   gives you, using `kobo-env\Scripts\python -m pip` in place of `pip` (`kobo-env/bin/python -m pip` on Linux and macOS).
3. `kobo-env\Scripts\python -m pip install -r requirements-app.txt`
4. `kobo-env\Scripts\python kobo_app.py`

**AMD or Intel card?** Do [the steps below](#amd-and-intel-cards) as well.

The page opens by itself, at `http://127.0.0.1:8188/kobo`. Models and pictures go in a `Kobo` folder in your home folder:
put checkpoints in `Kobo/models/checkpoints` and LoRAs in `Kobo/models/loras`.

`--data` picks another folder, `--port` another port, `--listen 0.0.0.0` lets phones on your network open it, and
`--help` lists the rest.

**Used an earlier Kōbō?** It kept everything in the `models`, `output`, `input` and `user` folders of the program it ran in.
Move those four into `Kobo`, or start with `--data` and the folder they're in, and your models, pictures, characters and
stories are all there.

Optional: [Ollama](https://ollama.com) for the AI writer (prompt help, stories, chat). The **Models** window pulls the
writer model into it for you. `pip install bm25s` lets Chat and Novel recall older passages.

### AMD and Intel cards

Kōbō's PyTorch engine doesn't use these cards, and PyTorch doesn't support older ones like the RX 580 at all. Kōbō draws
on them through Vulkan instead, with a small program you download once:

1. Install the newest driver for your card from its maker's site.
2. Download the newest file ending in `bin-win-vulkan-x64.zip` from
   [stable-diffusion.cpp's releases](https://github.com/leejet/stable-diffusion.cpp/releases) (under **Assets**).
3. Unzip it into `Kobo/sdcpp` in your home folder. Kōbō makes that folder the first time it starts.
4. Start Kōbō again. Its window now says `drawing on:` and your card's name.

What to expect with 4 GB, such as an RX 580:

- **SD 1.5 checkpoints are the ones to use.** They fit: 512×768 needs about 2 GB.
- **SDXL** doesn't fit, so it's drawn in parts, which is slow. With less than 12 GB of memory in the PC, Kōbō also
  compresses it to 8 bits (6.5 GB becomes 3.9 GB), which changes pictures slightly.
- If the card's memory runs out, Kōbō tries again in smaller parts. If the window shows the wrong size for your card, start
  with `--vram 4`.
- The samplers `dpmpp_sde`, `dpmpp_2m_sde` and `dpmpp_3m_sde` aren't available, and weighted words like `(red:1.3)` come
  out a little differently than on NVIDIA cards.

### Tested on

Linux without a graphics card, and for AMD and Intel cards with a Vulkan driver that runs on the processor. Windows, macOS
and real graphics cards should work but haven't been tried yet.

## Tests

`kobo-env/bin/python -m unittest discover -s tests`, from this folder. Kōbō doesn't need to run. The prompt filter tests
also need Node.js, and the drawing engine's the packages in `requirements-app.txt`; they are skipped without them. The
engine is tested with tiny random models, so nothing is downloaded.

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
