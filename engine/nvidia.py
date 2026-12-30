"""What PyTorch can do with this PC's NVIDIA card. PyTorch itself also says yes to cards that it has no code for any more, and then
fails at the first step: since version 2.15 those are all cards before the GTX 16 series."""
import re
import warnings

import torch

# The GTX 16 series and its relatives: many reports of black pictures at half precision, https://github.com/pytorch/pytorch/issues/58123
FULL_ONLY = re.compile(r"GTX 16\d\d|\bT(400|500|550|600|1000|1200|2000)\b|\bMX(450|550)\b|CMP 30HX")


def usable():
    """Whether PyTorch can draw on the first card, which is the fastest one."""
    if not torch.cuda.is_available():
        return False
    if torch.version.cuda is None:   # PyTorch for AMD cards uses the same names
        return True
    try:
        with warnings.catch_warnings():   # PyTorch's own advice, to install another PyTorch, doesn't help
            warnings.simplefilter("ignore")
            major, minor = torch.cuda.get_device_capability(0)
    except (RuntimeError, AssertionError):   # the driver doesn't answer
        return False
    codes = [(kind, int(number) // 10, int(number) % 10) for kind, number in re.findall(r"\b(sm|compute)_(\d+)", " ".join(torch.cuda.get_arch_list()))]
    # Finished code runs on later cards of the same generation; "compute" code is finished on the PC, for any later card.
    return not codes or any((a, b) <= (major, minor) and (kind == "compute" or a == major) for kind, a, b in codes)


def half():
    """Whether that card draws well at half precision, which takes half the memory."""
    return not FULL_ONLY.search(torch.cuda.get_device_name(0))
