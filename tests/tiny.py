"""Tiny random SD 1.5 / SDXL checkpoints, with the tensor names real checkpoint files have, so the drawing engine can be
tested in seconds and without downloads. The pictures are noise; what's tested is that every part is loaded and used."""
import json
import os
import re

import torch
from safetensors.torch import save_file

UNET = [("time_embedding.linear_1", "time_embed.0"), ("time_embedding.linear_2", "time_embed.2"), ("add_embedding.linear_1", "label_emb.0.0"),
        ("add_embedding.linear_2", "label_emb.0.2"), ("conv_in", "input_blocks.0.0"), ("conv_norm_out", "out.0"), ("conv_out", "out.2")]
RESNET = {"norm1": "in_layers.0", "conv1": "in_layers.2", "norm2": "out_layers.0", "conv2": "out_layers.3", "time_emb_proj": "emb_layers.1",
          "conv_shortcut": "skip_connection"}
CLIP_G = [("text_model.encoder.layers.", "transformer.resblocks."), ("layer_norm1", "ln_1"), ("layer_norm2", "ln_2"), (".mlp.fc1.", ".mlp.c_fc."),
          (".mlp.fc2.", ".mlp.c_proj."), (".self_attn.", ".attn."), ("text_model.final_layer_norm", "ln_final"),
          ("text_model.embeddings.position_embedding.weight", "positional_embedding"), ("text_model.embeddings.token_embedding", "token_embedding")]


NAMES = {}   # SD 1.5 layer in the checkpoint file -> what its LoRAs call it (SDXL's use the file's own names)


def unet_name(k, attn_up):
    for a, b in UNET:
        if k.startswith(a + "."):
            return k.replace(a, b, 1)
    res = lambda rest: next(b + rest[len(a):] for a, b in RESNET.items() if rest.startswith(a + "."))
    m = re.match(r"(down|up)_blocks\.(\d)\.(resnets|attentions)\.(\d)\.(.+)", k)
    if m:
        i, j = int(m[2]), int(m[4])
        where = f"input_blocks.{3 * i + j + 1}" if m[1] == "down" else f"output_blocks.{3 * i + j}"
        return f"{where}.0.{res(m[5])}" if m[3] == "resnets" else f"{where}.1.{m[5]}"
    m = re.match(r"down_blocks\.(\d)\.downsamplers\.0\.conv\.(.+)", k)
    if m:
        return f"input_blocks.{3 * (int(m[1]) + 1)}.0.op.{m[2]}"
    m = re.match(r"up_blocks\.(\d)\.upsamplers\.0\.(.+)", k)
    if m:
        return f"output_blocks.{3 * int(m[1]) + 2}.{2 if int(m[1]) in attn_up else 1}.{m[2]}"
    m = re.match(r"mid_block\.(resnets|attentions)\.(\d)\.(.+)", k)
    return f"middle_block.1.{m[3]}" if m[1] == "attentions" else f"middle_block.{2 * int(m[2])}.{res(m[3])}"


def vae_name(k):
    k = re.sub(r"decoder\.up_blocks\.(\d)\.resnets\.(\d)", lambda m: f"decoder.up.{3 - int(m[1])}.block.{m[2]}", k)
    k = re.sub(r"decoder\.up_blocks\.(\d)\.upsamplers\.0", lambda m: f"decoder.up.{3 - int(m[1])}.upsample", k)
    k = re.sub(r"encoder\.down_blocks\.(\d)\.resnets\.(\d)", r"encoder.down.\1.block.\2", k)
    k = re.sub(r"encoder\.down_blocks\.(\d)\.downsamplers\.0", r"encoder.down.\1.downsample", k)
    k = re.sub(r"mid_block\.resnets\.(\d)", lambda m: f"mid.block_{int(m[1]) + 1}", k)
    if "mid_block.attentions.0" in k:
        for a, b in (("group_norm", "norm"), ("to_q", "q"), ("to_k", "k"), ("to_v", "v"), ("to_out.0", "proj_out")):
            k = k.replace("attentions.0." + a, "attentions.0." + b)
        k = k.replace("mid_block.attentions.0", "mid.attn_1")
    return k.replace("conv_shortcut", "nin_shortcut").replace("conv_norm_out", "norm_out")


def clip_g(sd):
    out = {}
    for k, v in sd.items():
        if k == "text_projection.weight":
            out["text_projection"] = v.T
            continue
        for a, b in CLIP_G:
            k = k.replace(a, b)
        m = re.match(r"(.+\.attn)\.([qkv])_proj\.(weight|bias)", k)
        if m:
            out.setdefault(f"{m[1]}.in_proj_{m[3]}", {})[m[2]] = v
        else:
            out[k] = v
    return {k: torch.cat([v[c] for c in "qkv"]) if isinstance(v, dict) else v for k, v in out.items()}


def configs(engine_dir, out):
    """Copies of the engine's model configs with far fewer channels and layers."""
    small = {"unet": {"block_out_channels": [32, 64, 64], "sample_size": 8}, "vae": {"block_out_channels": [32, 32, 32, 32]},
             "text_encoder": {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 3, "projection_dim": 32}}
    # Wider than the first, as in SDXL: diffusers tells the two apart by their width.
    small["text_encoder_2"] = {**small["text_encoder"], "hidden_size": 64, "projection_dim": 64, "num_hidden_layers": 4}
    per = {"sdxl": {"attention_head_dim": [2, 4, 4], "cross_attention_dim": 96, "transformer_layers_per_block": [1, 2, 3],
                    "addition_time_embed_dim": 8, "projection_class_embeddings_input_dim": 112},
           "sd15": {"block_out_channels": [32, 64, 64, 64], "attention_head_dim": 2, "cross_attention_dim": 32}}
    for family in per:
        for part in os.listdir(os.path.join(engine_dir, "configs", family)):
            with open(os.path.join(engine_dir, "configs", family, part, "config.json")) as f:
                c = {**json.load(f), **small[part], **(per[family] if part == "unet" else {})}
            os.makedirs(os.path.join(out, family, part), exist_ok=True)
            with open(os.path.join(out, family, part, "config.json"), "w") as f:
                json.dump(c, f)
    return out


def models(config_dir, family, seed=0):
    """The parts of one checkpoint as diffusers / transformers models with random weights."""
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection
    torch.manual_seed(seed)
    d = os.path.join(config_dir, family)
    out = {"unet": UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(d, subfolder="unet")),
           "vae": AutoencoderKL.from_config(AutoencoderKL.load_config(d, subfolder="vae")),
           "text_encoder": CLIPTextModel(CLIPTextConfig.from_pretrained(d, subfolder="text_encoder"))}
    if family == "sdxl":
        out["text_encoder_2"] = CLIPTextModelWithProjection(CLIPTextConfig.from_pretrained(d, subfolder="text_encoder_2"))
    return {k: m.eval() for k, m in out.items()}


def checkpoint(path, parts, extra=()):
    """Saves them as one checkpoint file, named the way SD 1.5 / SDXL files are."""
    sdxl = "text_encoder_2" in parts
    out = {"model.diffusion_model." + unet_name(k, (0, 1) if sdxl else (1, 2, 3)): v for k, v in parts["unet"].state_dict().items()}
    if not sdxl:
        NAMES.update({unet_name(k, (1, 2, 3))[:-len(".weight")]: k[:-len(".weight")] for k in parts["unet"].state_dict() if k.endswith(".weight")})
    for k, v in parts["vae"].state_dict().items():
        name = vae_name(k)
        out["first_stage_model." + name] = v[..., None, None] if "attn_1" in name and "norm" not in name and v.ndim == 2 else v
    prefix = "conditioner.embedders.0.transformer." if sdxl else "cond_stage_model.transformer."
    for k, v in parts["text_encoder"].state_dict().items():
        out[prefix + (k if k.startswith("text_model.") else "text_model." + k)] = v
    if sdxl:
        out.update({"conditioner.embedders.1.model." + k: v for k, v in clip_g(parts["text_encoder_2"].state_dict()).items()})
    out.update({k: torch.zeros(1) for k in extra})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in out.items()}, path, {"format": "pt"})
    return out


def lora(path, weights, rank=2, seed=5, size=0.3, unet=True, clip=True, conv=False):
    """A LoRA in kohya's format for the checkpoint's own layers. Returns {layer: the change it makes at strength 1}."""
    g = torch.Generator().manual_seed(seed)
    out, change = {}, {}

    def pair(name, rows, cols):
        up, down = torch.randn(rows, rank, generator=g) * size, torch.randn(rank, cols, generator=g) * size
        out.update({name + ".lora_up.weight": up, name + ".lora_down.weight": down, name + ".alpha": torch.tensor(1.0)})
        return up @ down / rank   # alpha 1
    sdxl = any(k.startswith("conditioner.") for k in weights)
    unet_layer = lambda layer: "lora_unet_" + (layer if sdxl else NAMES[layer]).replace(".", "_")
    for k, v in weights.items():
        if unet and re.search(r"^model\.diffusion_model\..*attn\d\.to_(q|k|v|out\.0)\.weight$", k):
            change[k] = pair(unet_layer(k[len("model.diffusion_model."):-len(".weight")]), *v.shape)
        m = re.match(r"model\.diffusion_model\.(.+\.0\.(?:in_layers\.2|out_layers\.3))\.weight$", k)
        if conv and m:   # LoCon: a LoRA for the convolutions as well
            name = unet_layer(m[1])
            down = torch.randn(rank, *v.shape[1:], generator=g) * size
            up = torch.randn(v.shape[0], rank, 1, 1, generator=g) * size
            out.update({name + ".lora_up.weight": up, name + ".lora_down.weight": down, name + ".alpha": torch.tensor(1.0)})
            change[k] = torch.einsum("or,rihw->oihw", up[..., 0, 0], down) / rank
        m = re.match(r"(cond_stage_model|conditioner\.embedders\.0)\.transformer\.(text_model\.encoder\..+(?:_proj|fc\d))\.weight$", k)
        if clip and m:
            change[k] = pair(("lora_te1_" if sdxl else "lora_te_") + m[2].replace(".", "_"), *v.shape)
        m = re.match(r"conditioner\.embedders\.1\.model\.transformer\.resblocks\.(\d+)\.attn\.in_proj_weight$", k)
        if clip and m:   # q, k and v are one tensor in the file
            change[k] = torch.cat([pair(f"lora_te2_text_model_encoder_layers_{m[1]}_self_attn_{c}_proj", v.shape[1], v.shape[1]) for c in "qkv"])
        m = re.match(r"conditioner\.embedders\.1\.model\.transformer\.resblocks\.(\d+)\.attn\.out_proj\.weight$", k)
        if clip and m:
            change[k] = pair(f"lora_te2_text_model_encoder_layers_{m[1]}_self_attn_out_proj", *v.shape)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, path, {"ss_base_model_version": "sdxl_base_v1-0"})
    return change


def speed_lora(path, unet, rank=2, size=0.3):
    """A LoRA laid out like the LCM and SDXL-Lightning files: diffusers' names in kohya's format, and also for the convolutions and
    the layers that read the time step. Returns {layer in the checkpoint: the change it makes at strength 1}."""
    layers = ("to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out", "ff.net.0.proj", "ff.net.2", "conv1", "conv2", "conv_shortcut", "time_emb_proj",
              "downsamplers.0.conv", "upsamplers.0.conv")
    g, out, change = torch.Generator().manual_seed(6), {}, {}
    sdxl = unet.config.addition_embed_type == "text_time"
    for k, m in unet.named_modules():
        if k.endswith(layers):
            shape = m.weight.shape
            down = torch.randn(rank, *shape[1:], generator=g) * size
            up = torch.randn(shape[0], rank, *[1] * (len(shape) - 2), generator=g) * size
            name = "lora_unet_" + k.replace(".", "_")
            out.update({name + ".lora_down.weight": down, name + ".lora_up.weight": up, name + ".alpha": torch.tensor(float(rank))})
            change["model.diffusion_model." + unet_name(k + ".weight", (0, 1) if sdxl else (1, 2, 3))] = torch.einsum("or,r...->o...", up.flatten(1), down)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file(out, path)
    return change
