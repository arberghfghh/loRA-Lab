# Lists the graphics cards the way stable-diffusion.cpp counts them, by asking Vulkan. vulkan.py runs this as a program of its
# own, so a graphics driver that crashes doesn't take Kōbō with it.
import ctypes
import glob
import json
import os
import re
import struct
import sys

P, U = ctypes.c_void_p, ctypes.c_uint32


class App(ctypes.Structure):
    _fields_ = [("type", U), ("next", P), ("name", P), ("version", U), ("engine", P), ("engine_version", U), ("api", U)]


class Create(ctypes.Structure):
    _fields_ = [("type", U), ("next", P), ("flags", U), ("app", ctypes.POINTER(App)), ("layers", U), ("layer_names", P), ("extensions", U), ("extension_names", P)]


def cards():
    vk = ctypes.CDLL("vulkan-1.dll" if os.name == "nt" else "libvulkan.so.1")
    app, instance, n = App(type=0, api=1 << 22 | 1 << 12), P(), U()   # Vulkan 1.1
    if vk.vkCreateInstance(ctypes.byref(Create(type=1, app=ctypes.pointer(app))), None, ctypes.byref(instance)):
        return []
    vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(n), None)
    devices = (P * n.value)()
    vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(n), devices)
    try:
        screens = with_screen()
    except Exception:   # only a bit of memory depends on it
        screens = set()
    found = []
    for i in range(n.value):
        # AMD's drivers also fill in how many compute units the card has; others leave that part alone.
        units, about, memory = (ctypes.create_string_buffer(size) for size in (256, 4096, 1024))
        struct.pack_into("<I", units, 0, 1000185000)
        struct.pack_into("<I4xQ", about, 0, 1000059001, ctypes.addressof(units))
        vk.vkGetPhysicalDeviceProperties2(P(devices[i]), about)
        vk.vkGetPhysicalDeviceMemoryProperties(P(devices[i]), memory)
        vendor, device, kind = struct.unpack_from("<3I", about, 24)
        heaps = [struct.unpack_from("<QI", memory, 264 + 16 * h) for h in range(struct.unpack_from("<I", memory, 260)[0])]
        engines, arrays, each = struct.unpack_from("<3I", units, 16)
        found.append({"index": i, "name": about[36:292].split(b"\0")[0].decode("utf-8", "replace"), "discrete": kind == 2, "memory": sum(size for size, flags in heaps if flags & 1),
                      "units": engines * arrays * each, "screen": (vendor, device) in screens if screens else None})
    return found


def with_screen():
    """The (maker, model) numbers of the cards a monitor is plugged into. Empty when the system doesn't say."""
    found = set()
    if os.name == "nt":
        class Display(ctypes.Structure):
            _fields_ = [("size", U), ("name", ctypes.c_wchar * 32), ("text", ctypes.c_wchar * 128), ("flags", U), ("id", ctypes.c_wchar * 128), ("key", ctypes.c_wchar * 128)]
        d, i = Display(size=ctypes.sizeof(Display)), 0
        while ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
            m = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", d.id, re.I)
            if m and d.flags & 1:   # part of the desktop
                found.add((int(m[1], 16), int(m[2], 16)))
            i += 1
        return found
    for status in glob.glob("/sys/class/drm/card*-*/status"):
        try:
            read = lambda name: open(os.path.join(os.path.dirname(status), name)).read().strip()
            if read("status") == "connected":
                found.add((int(read("device/device/vendor"), 16), int(read("device/device/device"), 16)))
        except (OSError, ValueError):
            continue
    return found


if __name__ == "__main__":
    sys.stdout.write(json.dumps(cards()))
