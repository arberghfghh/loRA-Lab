"""Samplers and schedulers, with the names and the maths k-diffusion uses, so saved settings keep their meaning.
A sampler gets model(x, sigma) -> the clean picture it expects, and the noise levels (sigmas) to go through."""
import math

import torch


class Noise:
    """How a Stable Diffusion model's 1000 training steps map to noise levels."""
    def __init__(self, v_prediction=False, zero_snr=False):
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
        alphas = torch.cumprod(1 - betas, 0)
        if zero_snr:   # the last step is pure noise (NoobAI v-pred and similar)
            root = alphas.sqrt()
            root = (root - root[-1]) * root[0] / (root[0] - root[-1])
            alphas = root ** 2
            alphas[-1] = 4.8973451890853435e-08
        self.v = v_prediction
        self.sigmas = ((1 - alphas) / alphas).sqrt().float()
        self.logs = self.sigmas.log()
        self.min, self.max = float(self.sigmas[0]), float(self.sigmas[-1])

    def step(self, sigma):
        """The training step nearest to a noise level."""
        return int((math.log(max(float(sigma), 1e-10)) - self.logs).abs().argmin())

    def sigma(self, step):
        step = min(max(float(step), 0), len(self.sigmas) - 1)
        low = int(step)
        high = min(low + 1, len(self.sigmas) - 1)
        return math.exp((1 - (step - low)) * float(self.logs[low]) + (step - low) * float(self.logs[high]))

    def add(self, latent, noise, sigma):
        """A picture with noise on it, as the first step expects it. From the top level it's (almost) all noise."""
        full = float(sigma) >= self.max * (1 - 1e-5)
        return noise * (math.sqrt(1 + float(sigma) ** 2) if full else float(sigma)) + latent

    def clean(self, unet, x, sigma):
        """The clean picture the model expects at this noise level."""
        s = float(sigma)
        out = unet(x / math.sqrt(s * s + 1), self.step(s))
        return x / (s * s + 1) - out * s / math.sqrt(s * s + 1) if self.v else x - out * s


class Flow:
    """How a flow model's (Anima's) steps map to noise levels: a level is the share of noise in the picture, from 1 to 0.
    shift: how much longer it stays at the high ones, where the picture's layout is decided."""
    def __init__(self, shift=3.0):
        self.shift = shift
        self.sigmas = torch.tensor([self.sigma(t) for t in range(1, 1001)])
        self.min, self.max = float(self.sigmas[0]), float(self.sigmas[-1])

    def step(self, sigma):
        return float(sigma) * 1000

    def sigma(self, step):
        t = float(step) / 1000
        return self.shift * t / (1 + (self.shift - 1) * t)


# ---------- schedulers: which noise levels to go through ----------
def _normal(n, steps, sgm=False):
    top, low = n.step(n.max), n.step(n.min)
    ts = torch.linspace(top, low, steps + 1)[:-1] if sgm else torch.linspace(top, low, steps)
    return [n.sigma(t) for t in ts]


def _simple(n, steps):
    return [float(n.sigmas[-(1 + int(i * len(n.sigmas) / steps))]) for i in range(steps)]


def _karras(n, steps, rho=7.0):
    a, b = n.max ** (1 / rho), n.min ** (1 / rho)
    return [(a + t * (b - a)) ** rho for t in torch.linspace(0, 1, steps).tolist()]


def _exponential(n, steps):
    return torch.linspace(math.log(n.max), math.log(n.min), steps).exp().tolist()


def _ddim(n, steps):
    every = max(len(n.sigmas) // steps, 1)
    return [float(s) for s in n.sigmas[1::every]][::-1]


def _beta(n, steps, a=0.6, b=0.6):
    from scipy.stats import beta
    ts = (beta.ppf([1 - i / steps for i in range(steps)], a, b) * (len(n.sigmas) - 1)).round().astype(int)
    return [float(n.sigmas[t]) for t in dict.fromkeys(ts.tolist())]


def _kl_optimal(n, steps):
    ts = torch.linspace(0, 1, steps).tolist()
    return [math.tan(t * math.atan(n.min) + (1 - t) * math.atan(n.max)) for t in ts]


SCHEDULERS = {"simple": _simple, "sgm_uniform": lambda n, steps: _normal(n, steps, True), "karras": _karras, "exponential": _exponential,
              "ddim_uniform": _ddim, "beta": _beta, "normal": _normal, "kl_optimal": _kl_optimal}


def schedule(n, name, steps, denoise=1.0):
    """Noise levels from high to 0. denoise below 1 starts part of the way, for redrawing a picture."""
    if denoise <= 0:
        return torch.zeros(0)
    if denoise > 0.9999:
        return torch.tensor([*SCHEDULERS[name](n, steps), 0.0])   # a few schedulers give a step more or less than asked
    return torch.tensor([*SCHEDULERS[name](n, int(steps / denoise)), 0.0])[-(steps + 1):]


# ---------- working out steps instead of calculating them ----------
# In stable-diffusion.cpp's words, so both of Kōbō's engines draw the same picture. Tuned on pictures from a real SD 1.5 model: its own
# w, m and lam make every guess too weak, which leaves the picture pale and hazy.
GUESS = {"warmup": 4, "window": 2, "flex": 0.25, "stop": 0.9, "w": 0.4, "m": 1, "lam": 0.01}


class Guess:
    """Works out some steps from the ones before, which takes no time, instead of asking the model: stable-diffusion.cpp's "spectrum"
    (after arXiv 2603.01623), step for step. Of 28 steps it leaves 15 to calculate, among them the first four, which decide the
    layout, and the last three, the fine detail."""
    def __init__(self, steps):
        self.stop, self.window = int(GUESS["stop"] * steps), GUESS["window"]
        self.seen, self.count, self.row = [], 0, 0   # seen: (when, the clean picture)

    def ready(self):
        """Whether the next step can be guessed."""
        return GUESS["warmup"] <= self.count and not 0 < self.stop <= self.count and (self.row + 1) % int(self.window) != 0

    def learn(self, clean):
        self.seen = [*self.seen[-5:], (self.count / 25 - 1, clean)]
        if self.count >= GUESS["warmup"]:
            self.window += GUESS["flex"]   # later on, more guesses in a row
        self.row, self.count = 0, self.count + 1

    def next(self):
        """A straight line fitted to the last six clean pictures, mixed with one through the last two."""
        line = lambda t: torch.tensor([1, t], dtype=torch.float64)
        x, w = torch.stack([line(t) for t, _ in self.seen]), GUESS["w"]
        part = w * x @ torch.linalg.solve(x.T @ x + GUESS["lam"] * torch.eye(2, dtype=torch.float64), line(self.count / 25 - 1))
        part[-1] += (1 - w) * 1.5
        part[-2] -= (1 - w) * 0.5
        self.row, self.count = self.row + 1, self.count + 1
        return sum(float(p) * clean for p, (_, clean) in zip(part, self.seen))


# ---------- samplers ----------
def _split(a, b, eta=1.0):
    """Going from noise level a to b: the level to step down to, and how much fresh noise to add after it."""
    up = min(b, eta * math.sqrt(max(b * b * (a * a - b * b) / (a * a), 0))) if b > 0 else 0.0
    return math.sqrt(max(b * b - up * up, 0)), up


def _pairs(sigmas):
    s = [float(x) for x in sigmas]
    return list(zip(range(len(s)), s[:-1], s[1:]))


def euler(model, x, sigmas, noise):
    for _, a, b in _pairs(sigmas):
        x = x + (x - model(x, a)) / a * (b - a)
    return x


def euler_ancestral(model, x, sigmas, noise):
    for _, a, b in _pairs(sigmas):
        down, up = _split(a, b)
        x = x + (x - model(x, a)) / a * (down - a)
        if up:
            x = x + noise(x) * up
    return x


def heun(model, x, sigmas, noise):
    for _, a, b in _pairs(sigmas):
        d = (x - model(x, a)) / a
        ahead = x + d * (b - a)
        if b > 0:
            d = (d + (ahead - model(ahead, b)) / b) / 2
        x = x + d * (b - a)
    return x


def dpmpp_2s_ancestral(model, x, sigmas, noise):
    for _, a, b in _pairs(sigmas):
        clean = model(x, a)
        down, up = _split(a, b)
        if down == 0:
            x = clean
        else:
            h = math.log(a / down)
            mid = a * math.exp(-h / 2)
            half = mid / a * x - math.expm1(-h / 2) * clean
            x = down / a * x - math.expm1(-h) * model(half, mid)
        if up:
            x = x + noise(x) * up
    return x


def dpmpp_sde(model, x, sigmas, noise):
    for _, a, b in _pairs(sigmas):
        clean = model(x, a)
        if b == 0:
            x = clean
            continue
        mid = math.sqrt(a * b)   # halfway in log noise
        down, up = _split(a, mid)
        h = math.log(a / down)
        first = noise(x)
        mean = model(down / a * x - math.expm1(-h) * clean + first * up, mid)
        down, up = _split(a, b)
        h = math.log(a / down)
        # The whole step's noise contains the half step's, as one random path would have it.
        path = first * math.sqrt((a - mid) / (a - b)) + noise(x) * math.sqrt((mid - b) / (a - b))
        x = down / a * x - math.expm1(-h) * mean + path * up
    return x


def dpmpp_2m(model, x, sigmas, noise):
    old, last = None, None
    for _, a, b in _pairs(sigmas):
        clean = model(x, a)
        if b == 0:
            x = clean
        else:
            h, d = math.log(a / b), clean
            if old is not None:
                r = last / h
                d = (1 + 1 / (2 * r)) * clean - 1 / (2 * r) * old
            x = b / a * x - math.expm1(-h) * d
            last = h
        old = clean
    return x


def dpmpp_2m_sde(model, x, sigmas, noise):
    old, last = None, None
    for _, a, b in _pairs(sigmas):
        clean = model(x, a)
        if b == 0:
            x = clean
        else:
            h = math.log(a / b)
            x = b / a * math.exp(-h) * x - math.expm1(-2 * h) * clean
            if old is not None:
                x = x - math.expm1(-2 * h) / 2 * (h / last) * (clean - old)
            x = x + noise(x) * b * math.sqrt(-math.expm1(-2 * h))
            last = h
        old = clean
    return x


def dpmpp_3m_sde(model, x, sigmas, noise):
    old, older, h1, h2 = None, None, None, None
    for _, a, b in _pairs(sigmas):
        clean = model(x, a)
        if b == 0:
            x = clean
        else:
            h = math.log(a / b)
            e = 2 * h
            x = math.exp(-e) * x - math.expm1(-e) * clean
            if h2 is not None:
                r0, r1 = h1 / h, h2 / h
                d0, d1 = (clean - old) / r0, (old - older) / r1
                d = d0 + (d0 - d1) * r0 / (r0 + r1)
                dd = (d0 - d1) / (r0 + r1)
                p2 = math.expm1(-e) / e + 1
                x = x + p2 * d - (p2 / e - 0.5) * dd
            elif h1 is not None:
                x = x + (math.expm1(-e) / e + 1) * (clean - old) / (h1 / h)
            x = x + noise(x) * b * math.sqrt(-math.expm1(-2 * h))
            h1, h2 = h, h1
        old, older = clean, old
    return x


def er_sde(model, x, sigmas, noise):
    """Extended Reverse-time SDE solver, up to third order (arXiv 2309.06169), with the authors' noise scale."""
    scale = lambda s: s * (math.exp(s ** 0.3) + 10)
    seen = []   # (noise level, clean picture)
    for _, a, b in _pairs(sigmas):
        clean = model(x, a)
        seen = [*seen[-2:], (a, clean)]
        if b == 0:
            x = clean
            continue
        r = scale(b) / scale(a)
        x = r * x + (1 - r) * clean
        if len(seen) > 1:
            grid = [b + (a - b) * i / 200 for i in range(200)]
            width = (a - b) / 200
            s = sum(1 / scale(g) for g in grid) * width
            (a1, c1) = seen[-2]
            d1 = (clean - c1) / (a - a1)
            if len(seen) == 2:
                x = x + (b - a + s * scale(b)) * d1
            else:
                (a2, c2) = seen[-3]
                su = sum((g - a) / scale(g) for g in grid) * width
                d2 = ((c1 - c2) / (a1 - a2) - d1) / ((a2 - a) / 2)
                x = x + (b - a + s * scale(b)) * d1 + ((b - a) ** 2 / 2 + su * scale(b)) * d2
        x = x + noise(x) * math.sqrt(max(b * b - a * a * r * r, 0))
    return x


def lcm(model, x, sigmas, noise):
    for _, a, b in _pairs(sigmas):
        x = model(x, a)
        if b > 0:
            x = x + noise(x) * b
    return x


SAMPLERS = {"euler": euler, "euler_ancestral": euler_ancestral, "heun": heun, "dpmpp_2s_ancestral": dpmpp_2s_ancestral, "dpmpp_sde": dpmpp_sde,
            "dpmpp_2m": dpmpp_2m, "dpmpp_2m_sde": dpmpp_2m_sde, "dpmpp_3m_sde": dpmpp_3m_sde, "er_sde": er_sde, "lcm": lcm, "ddim": euler}
