"""Where models, pictures and saved data live. Same folder names and functions as ComfyUI's folder_paths, so the rest of
Kōbō needn't care which one it runs on, and --data can point at an existing ComfyUI folder to keep everything in it."""
import os

base = os.path.join(os.path.expanduser("~"), "Kobo")
models_dir = os.path.join(base, "models")

MODEL_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx")
# Kinds of model that may lie in more than one folder; every other kind has the folder of its own name.
FOLDERS = {"diffusion_models": ("diffusion_models", "unet"), "text_encoders": ("text_encoders", "clip")}
DEFAULTS = ("checkpoints", "loras", "vae", "upscale_models")   # made at start, so there's a place to put files


def setup(data=None, models=None):
    global base, models_dir
    base = os.path.abspath(os.path.expanduser(data or base))
    models_dir = os.path.abspath(os.path.expanduser(models or os.path.join(base, "models")))
    for d in (get_user_directory(), get_output_directory(), get_input_directory(), get_temp_directory(),
              os.path.join(get_user_directory(), "default"), *(os.path.join(models_dir, k) for k in DEFAULTS)):
        os.makedirs(d, exist_ok=True)


def get_user_directory():
    return os.path.join(base, "user")


def get_output_directory():
    return os.path.join(base, "output")


def get_input_directory():
    return os.path.join(base, "input")


def get_temp_directory():
    return os.path.join(base, "temp")


def get_directory_by_type(kind):
    return {"output": get_output_directory, "input": get_input_directory, "temp": get_temp_directory}.get(kind, lambda: None)()


def get_folder_paths(kind):
    return [os.path.join(models_dir, d) for d in FOLDERS.get(kind, (kind,))]


def get_filename_list(kind):
    """Model files of one kind, sub-folders included, as paths relative to that kind's folder."""
    found = set()
    for root in get_folder_paths(kind):
        for d, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            found.update(os.path.relpath(os.path.join(d, f), root) for f in files if f.lower().endswith(MODEL_EXT))
    return sorted(found, key=str.lower)


def inside(root, *parts):
    """The path root/parts, or None when it leads out of root."""
    root = os.path.abspath(root)
    path = os.path.abspath(os.path.join(root, *parts))
    try:
        ok = os.path.normcase(os.path.commonpath([path, root])) == os.path.normcase(root)
    except ValueError:   # another drive on Windows
        ok = False
    return path if ok else None


def get_full_path(kind, name):
    # Settings saved on Windows have "\" in the names of files in sub-folders.
    name = str(name or "").replace("\\", "/")
    for root in get_folder_paths(kind):
        path = inside(root, name) if name else None
        if path and os.path.isfile(path):
            return path
    return None
