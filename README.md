# Kōbō

Kōbō is an app that draws pictures on your own graphics card. You write one prompt, pick some LoRAs, and Kōbō makes one
image per LoRA with the same seed, so you can compare them side by side. It also helps you write prompts, keep
characters consistent, start from photos, and tell picture stories.

Everything runs on your own computer. Nothing is uploaded anywhere. No drawing models or LoRAs are included: you bring
your own.

**New here? Start with the [Starter guide](STARTER_GUIDE.md).** The full guide is [web/USER_GUIDE.md](web/USER_GUIDE.md),
also under **Guide** inside the app.

## What works

This is an early version, with its own drawing engine built on Hugging Face's diffusers (NVIDIA RTX cards and Macs) and
stable-diffusion.cpp (AMD, Intel and older NVIDIA cards):

| Works | Not yet |
|---|---|
| SDXL (Illustrious, Pony, NoobAI…) and SD 1.5 checkpoints | Klein, Z-Image |
| Anima with stable-diffusion.cpp, also as `.gguf` | Anima with diffusers |
| LoRA and LoCon files, several at once, with strengths | DoRA, LoHa and LoKr files, textual inversions |
| [Best, Balanced and Fast](web/USER_GUIDE.md#best-balanced-and-fast): choose between quality and waiting time | |
| Starting from a reference picture, 4× upscale | Pose and sketch, face and style reference, two-people prompts |
| Workflow, chat, stories, manga, games, novels, image info, tagging | Training a LoRA, image to 3D, fix face, background removal, upscale + redraw |

## Install

You need Python 3.11 or newer and about 6 GB of disk space for the packages. In this folder:

1. Make a Python environment for it: `python -m venv kobo-env`
2. NVIDIA RTX cards only: install PyTorch **for your card** with the command [pytorch.org](https://pytorch.org/get-started/locally/)
   gives you, using `kobo-env\Scripts\python -m pip` in place of `pip` (`kobo-env/bin/python -m pip` on Linux and macOS).
3. `kobo-env\Scripts\python -m pip install -r requirements-app.txt`
4. `kobo-env\Scripts\python kobo_app.py`

**AMD or Intel card, or an NVIDIA GTX?** Do [the steps below](#amd-intel-and-older-nvidia-cards) as well.

The page opens by itself, at `http://127.0.0.1:8188/kobo`. Models and pictures go in a `Kobo` folder in your home folder:
put checkpoints in `Kobo/models/checkpoints` and LoRAs in `Kobo/models/loras`.

`--data` picks another folder, `--port` another port, `--listen 0.0.0.0` lets phones on your network open it, and
`--help` lists the rest.

**Used an earlier Kōbō?** It kept everything in the `models`, `output`, `input` and `user` folders of the program it ran in.
Move those four into `Kobo`, or start with `--data` and the folder they're in, and your models, pictures, characters and
stories are all there.

Optional: [Ollama](https://ollama.com) for the AI writer (prompt help, stories, chat). The **Models** window pulls the
writer model into it for you. `pip install bm25s` lets Chat and Novel recall older passages.

### AMD, Intel and older NVIDIA cards

Kōbō's PyTorch engine doesn't use AMD and Intel cards, and today's PyTorch has nothing for NVIDIA cards before the GTX 16
series. Kōbō draws on them through Vulkan instead, with a small program you download once:

1. Install the newest driver for your card from its maker's site.
2. Download the newest file ending in `bin-win-vulkan-x64.zip` from
   [stable-diffusion.cpp's releases](https://github.com/leejet/stable-diffusion.cpp/releases) (under **Assets**).
3. Unzip it into `Kobo/sdcpp` in your home folder. Kōbō makes that folder the first time it starts.
4. Start Kōbō again. Its window now says `drawing on:` and your card's name.

What to expect with 4 GB, such as an RX 580:

- **SD 1.5 checkpoints and [Anima](#anima) are the ones to use.** They fit: SD 1.5 needs about 2 GB for 512×768.
- **SDXL** doesn't fit, so it's drawn in parts, which is slow. With less than 12 GB of memory in the PC, Kōbō also
  compresses it to 8 bits (6.5 GB becomes 3.9 GB), which changes pictures slightly.
- **Too slow?** Set **Speed**, next to **Generate**, to **Balanced**: nearly the same picture in a bit over half the time.
- If the card's memory runs out, Kōbō tries again in smaller parts. If the window shows the wrong size for your card, start
  with `--vram 4`.
- **Two cards?** Kōbō draws on one: the one with the most memory, and of those the fastest, so the RX 580 and not an RX 550 next
  to it. `--card "RX 550"` picks another one. Plug the monitor into the card that doesn't draw: Kōbō then uses 0.7 GB more of
  the other one, and the PC stays smooth while it draws.
- The samplers `dpmpp_sde`, `dpmpp_2m_sde` and `dpmpp_3m_sde` aren't available, and weighted words like `(red:1.3)` come
  out a little differently than with PyTorch.

Which NVIDIA cards this is for:

| Card | How Kōbō draws |
|---|---|
| RTX 20 series and newer | With PyTorch. With `--card RTX` it uses stable-diffusion.cpp, once you've unzipped that, which adds Anima. |
| GTX 16 series (GTX 1650, 1660…) | With stable-diffusion.cpp. Without it with PyTorch, which needs twice the memory on these cards: they're known for black pictures otherwise. |
| GTX 900 and 1000 series | With stable-diffusion.cpp. An older PyTorch that still supports your card works too, and Kōbō then uses that. |
| GTX 600 and 700 series | Some may work with stable-diffusion.cpp. Kōbō checks, and says so when your card is too old. |
| Older | Not at all: they have no Vulkan. |

#### Anima

Anima is a newer anime model that understands sentences as well as tags. Kōbō draws with it through
stable-diffusion.cpp, so do [the steps above](#amd-intel-and-older-nvidia-cards) first. With an NVIDIA RTX card, start Kōbō with
`--card RTX`. Tick **Anima Turbo** in the **Models** window, or download these files yourself from
[its page](https://huggingface.co/circlestone-labs/Anima/tree/main/split_files), 5.6 GB together:

| File | Goes in |
|---|---|
| `diffusion_models/anima-turbo-v1.2.safetensors` | `Kobo/models/diffusion_models` |
| `text_encoders/qwen_3_06b_base.safetensors` | `Kobo/models/text_encoders` |
| `vae/qwen_image_vae.safetensors` | `Kobo/models/vae` |

Reload the page and pick **Anima**.

- **Start with Turbo.** It needs about 10 steps, and Kōbō sets those by itself. The Base and Aesthetic files need 30 steps
  that each take twice as long, so about six times the time per picture. Its makers recommend training LoRAs on Base.
- With less than about 7 GB on the card or 12 GB in the PC, Kōbō compresses the model to 8 bits for every picture, which takes
  some seconds: 5.6 GB becomes about 3 GB, of which a bit over 2 GB is on the card while it draws. There's nothing to convert
  yourself. `.gguf` files, which are compressed already, are used as they are.
- LoRAs have to be made for Anima. Those for SDXL and SD 1.5 don't fit.
- Turbo runs at CFG 1, so it ignores the negative prompt.
- Anima's licence lets you sell the pictures, but not use the model in a paid product or service.
- Not yet: keeping a character's face, and copying a pose or style.

### Tested on

Linux without a graphics card, and for AMD, Intel and older NVIDIA cards with a Vulkan driver that runs on the processor. Windows, macOS
and real graphics cards should work but haven't been tried yet. On the processor, Kōbō has drawn good pictures with a real anime
SD 1.5 model and with the original SDXL. A real Anima model and the speed LoRAs for Fast haven't been tried: they were checked with
random stand-ins, and Anima's pictures match those from Hugging Face's own Anima code.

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
