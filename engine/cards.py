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
    app, instance, n = App(type=0, api=1 << 22 | 2 << 12), P(), U()   # Vulkan 1.2, as stable-diffusion.cpp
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
        # AMD's and NVIDIA's drivers also fill in how many compute units the card has; others leave those parts alone.
        amd, nvidia, about, memory, store, can = (ctypes.create_string_buffer(size) for size in (256, 256, 4096, 1024, 256, 1024))
        struct.pack_into("<I", nvidia, 0, 1000154001)
        struct.pack_into("<I4xQ", amd, 0, 1000185000, ctypes.addressof(nvidia))
        struct.pack_into("<I4xQ", about, 0, 1000059001, ctypes.addressof(amd))
        vk.vkGetPhysicalDeviceProperties2(P(devices[i]), about)
        vk.vkGetPhysicalDeviceMemoryProperties(P(devices[i]), memory)
        # stable-diffusion.cpp stops on cards that can't store numbers of 16 bits.
        struct.pack_into("<I", store, 0, 1000083000)
        struct.pack_into("<I4xQ", can, 0, 1000059000, ctypes.addressof(store))
        vk.vkGetPhysicalDeviceFeatures2(P(devices[i]), can)
        version, _, vendor, device, kind = struct.unpack_from("<5I", about, 16)
        heaps = [struct.unpack_from("<QI", memory, 264 + 16 * h) for h in range(struct.unpack_from("<I", memory, 260)[0])]
        local = [size for size, flags in heaps if flags & 1]
        engines, arrays, each = struct.unpack_from("<3I", amd, 16)
        found.append({"index": i, "name": about[36:292].split(b"\0")[0].decode("utf-8", "replace"), "discrete": kind == 2,
                      # NVIDIA lists a part of the memory a second time, AMD lists it in two parts.
                      "memory": max(local, default=0) if vendor == 0x10DE else sum(local), "units": engines * arrays * each or struct.unpack_from("<I", nvidia, 16)[0],
                      "usable": version >= 1 << 22 | 2 << 12 and struct.unpack_from("<I", store, 16)[0] == 1, "screen": (vendor, device) in screens if screens else None})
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
