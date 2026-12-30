# Kōbō starter guide

From nothing to your first LoRA comparison. The [full guide](web/USER_GUIDE.md) covers every tab.

## 1. What you need

- **Python 3.11 or newer** ([python.org](https://www.python.org/downloads/)), and about 6 GB of disk space for its packages.
- A **graphics card**. NVIDIA RTX works right away; NVIDIA GTX, AMD and Intel cards, also older ones like the RX 580, need
  [one more download](README.md#amd-intel-and-older-nvidia-cards). Without a card Kōbō draws on the processor, which is very slow.
- **One drawing model**. Kōbō doesn't come with any.
- **LoRAs** if you want to compare them (optional).

Kōbō is made for Windows, but this version has only been tried on Linux so far, without a graphics card.

## 2. Install Kōbō

Download this repo (**Code → Download ZIP**, then unzip it, or `git clone`) and follow the four steps under
[Install](README.md#install) in the README, plus those for AMD, Intel and older NVIDIA cards if you have one.
`kobo-env\Scripts\python kobo_app.py` is how you start Kōbō from then on.

## 3. Add a model and some LoRAs

The first start makes a `Kobo` folder in your home folder. The easiest model to begin with is one **SDXL checkpoint**
(Illustrious, Pony, NoobAI or a photo-real SDXL model), a single `.safetensors` file. With 4 GB of graphics memory take an
**SD 1.5 checkpoint** instead, and click **SD 1.5** in step 5:

| What | Folder |
|---|---|
| SDXL and SD 1.5 checkpoints | `Kobo/models/checkpoints` |
| LoRAs | `Kobo/models/loras` |

Kōbō sorts models by type on its own: it reads each file to tell SDXL from SD 1.5, and detects Pony checkpoints.
Check each model's license before you sell pictures made with it. [Anima](README.md#anima)
works too with the download for AMD, Intel and older NVIDIA cards. Klein and Z-Image don't work yet.

## 4. Open Kōbō

The page opens by itself; the address is **http://127.0.0.1:8188/kobo**. The dot at the top left turns **green** when
it's connected.

## 5. Your first picture

1. On the right, in the **Model** tab, click **Illustrious / Pony** and choose your checkpoint.
2. Leave the LoRAs unticked for now.
3. Type a prompt. Tag models like comma-separated tags:
   `1girl, solo, long silver hair, golden eyes, black kimono, wooden bridge, cherry blossoms, night`
4. Press **Generate** (or **Ctrl+Enter**). The live preview shows the progress; click the result to see it full size.

## 6. Compare LoRAs

1. Tick two or three LoRAs under **LoRA**.
2. Untick **Use the ticked LoRAs together**. Each LoRA now gets its own column, all with the same seed.
3. Press **Generate**, then switch to **Contact sheet** at the top: columns by LoRA, rows by seed.
4. Tick **Include a No LoRA image** to add a plain column to compare against.

Leave **Use the ticked LoRAs together** on to stack LoRAs in one picture instead, for example a character LoRA
plus a style LoRA.

## 7. Optional: the AI writer and helpers

Install [Ollama](https://ollama.com) to use **Write with AI** (prompts from an idea), Stories, Novel, Game Story and
Chat. Then open **Models** at the bottom left: it downloads the writer and the helper models (upscaler,
tagger, character likeness). Each one shows its size, the graphics memory
it needs and its license. Downloads run in the background, one at a time.

## 8. Good to know

- **Workspaces:** **General**, **Adult 18+** and **Story** keep separate settings, characters and pictures. General
  never lists or runs LoRAs marked adult.
- **Your pictures** are saved in `Kobo/output/LoRA-Lab` and listed in the **Images** tab (⭐ favourites,
  folders per character and story).
- **History** (top of Image Generation) lists every picture you've made, with its prompt, model and LoRAs.
- **Speed**, next to **Generate**, trades quality for waiting time: **Best**, **Balanced** (nearly the same picture in a bit over half the
  time) or **Fast** (a simpler picture in a few steps; it needs a small download first).
- **Settings** in the right panel has the size, the number of pictures per LoRA, the seed, steps, CFG, sampler and
  scheduler. Each model keeps its own changes.

## Something's wrong?

| Problem | Fix |
|---|---|
| Kōbō doesn't start | The window you started it in says what's missing, usually a package from step 3 of the install. |
| The dot stays red | Kōbō isn't running, or you opened another port than the one it shows when it starts. |
| *"No … model found"* | That model type has no files in Kōbō's `models` folder yet (section 3). Press **↻** after adding models. |
| A LoRA doesn't show up | It's for another model type (an SD 1.5 LoRA isn't listed under SDXL), or it's marked adult and you're in General. |
| A tab says it needs Ollama or a model | Install Ollama, or download that helper in **Models**. |
| It draws on the processor (`drawing on: CPU`) although you have a graphics card | For AMD, Intel and NVIDIA GTX: do the [steps for those cards](README.md#amd-intel-and-older-nvidia-cards). For NVIDIA RTX: do step 2 of the install again. |
| Out of graphics memory | Use a smaller size or fewer pictures per LoRA, and close other GPU programs. |
