# Fix face (the image viewer's button, waiting for a face finder in engine/): cuts the largest face out of the picture,
# then pastes the redrawn crop back with soft edges. The redraw itself is an ordinary KSampler pass in the page's graph.
# Pictures are (1, height, width, 3) tensors from 0 to 1.
import torch
import torch.nn.functional as F


def _resize(image, side, mode):
    return F.interpolate(image.movedim(-1, 1), size=(side, side), mode=mode).movedim(1, -1)


def crop_face(image, boxes, context=2.0, size=1024):
    """(crop, region) of the largest of `boxes` ({x, y, width, height}). context = crop side as a multiple of the face box,
    so there's room for hair and neck."""
    if not boxes:
        raise ValueError("No face found in this picture.")
    box = max(boxes, key=lambda b: b["width"] * b["height"])
    height, width = image.shape[1:3]
    side = min(int(max(box["width"], box["height"]) * context), width, height)
    x = min(max(box["x"] + box["width"] // 2 - side // 2, 0), width - side)
    y = min(max(box["y"] + box["height"] // 2 - side // 2, 0), height - side)
    return _resize(image[:1, y:y + side, x:x + side], size, "bicubic").clamp(0, 1), {"x": x, "y": y, "side": side}


def paste_face(image, face, region, feather=0.15):
    """The picture with the crop back in place. feather = width of the soft edge, as a share of the crop."""
    x, y, side = region["x"], region["y"], region["side"]
    small = _resize(face[:1], side, "area").to(image)
    edge = torch.linspace(0, 1, side).to(image)
    ramp = (torch.minimum(edge, 1 - edge) / feather).clamp(0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    mask = (ramp[None, :] * ramp[:, None])[None, :, :, None]
    out = image.clone()
    out[:, y:y + side, x:x + side] = out[:, y:y + side, x:x + side] * (1 - mask) + small * mask
    return out
