"""Native GPU underwater optics for Isaac RTX camera frames (Abyssal Garden look).

Isaac renders geometry, PhysX-consistent shadows and materials with RTX. This module
re-creates the *water* in post, using the upstream demo's physical constants
(absorption, in-scattering, sun direction, surface at y=0) rather than its shader code:

* Beer-Lambert extinction + analytic in-scatter haze (depth/elevation dependent)
* sea surface seen from below (Snell window, rippled sky, glints)
* animated seabed caustics (reconstructed from the depth buffer)
* volumetric light shafts (ray-marched along each pixel ray, occluded by depth)
* marine snow, bloom, vignette, filmic grade

Coordinates: Isaac/USD is Z-up with the surface at z = 45; upstream is Y-up with the
surface at y = 0, ``(x, y, z)_src = (x, z - 45, -y)_usd``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

SURFACE_Z = 45.0
KD = torch.tensor([0.056, 0.0245, 0.0170])
SIG = torch.tensor([0.058, 0.0235, 0.0195])
WCOL = torch.tensor([0.16, 0.58, 0.90])
SUNC = torch.tensor([1.7, 1.6, 1.45])
SUN_SRC = torch.tensor([0.27, 1.0, -0.24])
SUN_SRC = SUN_SRC / SUN_SRC.norm()
# Same vector in USD axes: toward the sun.
SUN_USD = (float(SUN_SRC[0]), float(-SUN_SRC[2]), float(SUN_SRC[1]))


def sun_light_color(camera_z_usd: float) -> tuple[float, float, float]:
    """Sun colour after travelling from the surface to depth (for the USD distant light)."""
    y = camera_z_usd - SURFACE_Z
    trans = torch.exp(KD * min(y, 0.0) / SUN_SRC[1])
    col = SUNC * trans
    return tuple(float(c) for c in col)


def ambient_light_color(camera_z_usd: float) -> tuple[float, float, float]:
    y = camera_z_usd - SURFACE_Z
    col = torch.tensor([0.22, 0.60, 0.80]) * torch.exp(KD * min(y, 0.0) * 1.2)
    return tuple(float(c) for c in col)


def _ss(a, b, x):
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _hash(p):
    return torch.frac(torch.sin(p * 127.1) * 43758.5453)


def _caustic_field(q: torch.Tensor, t: float) -> torch.Tensor:
    """Cheap animated caustic network of bright ridges, values ~[0, 4]."""
    x, y = q[..., 0], q[..., 1]
    acc = torch.zeros_like(x)
    for i, (sc, sp, ang) in enumerate(((0.55, 0.9, 0.3), (0.83, -1.1, 1.9), (1.27, 0.7, 3.5), (1.9, -0.8, 5.0))):
        u = (x * math.cos(ang) + y * math.sin(ang)) * sc + t * sp
        v = (-x * math.sin(ang) + y * math.cos(ang)) * sc * 0.8 - t * sp * 0.6
        acc = acc + torch.sin(u + 1.7 * torch.sin(v * 0.9 + t * 0.5)) * (1.0 / (1 + 0.35 * i))
    ridge = 1.0 - (acc * 0.4).abs().clamp(0, 1)
    return (ridge ** 6) * 6.0


def _blur(x: torch.Tensor, k: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(k, device=x.device, dtype=x.dtype) - (k - 1) / 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return x


class AbyssalOptics:
    def __init__(self, width: int, height: int, focal_mm: float = 18.0, aperture_mm: float = 36.0,
                 device: str = "cuda", seed: int = 0, shaft_gain: float = 1.0, exposure: float = 1.0):
        self.w, self.h, self.dev = width, height, device
        self.shaft_gain, self.exposure = shaft_gain, exposure
        f = focal_mm / aperture_mm * width
        u = (torch.arange(width, device=device) + 0.5 - width / 2) / f
        v = -(torch.arange(height, device=device) + 0.5 - height / 2) / f
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        # camera frame: x right, y up, -z forward
        self.dir_cam = torch.stack((uu, vv, -torch.ones_like(uu)), -1)
        self.dir_cam_norm = self.dir_cam / self.dir_cam.norm(dim=-1, keepdim=True)
        self.f = f
        self.kd, self.sig, self.wcol, self.sunc = (t.to(device) for t in (KD, SIG, WCOL, SUNC))
        self.sun = SUN_SRC.to(device)
        g = torch.Generator(device="cpu").manual_seed(1234 + seed)
        self.snow = torch.rand(3, 2600, generator=g).to(device)  # unit box coordinates
        self.snow_phase = torch.rand(2600, generator=g).to(device)
        yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        self.px = torch.stack((xx, yy), -1).float()

    @staticmethod
    def camera_axes_usd(rov_quat_wxyz) -> np.ndarray:
        """World-from-camera rotation (columns: right, up, back) for the ROV front camera."""
        w, x, y, z = (float(c) for c in rov_quat_wxyz)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        cam_in_rov = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)  # cols: right=-Y, up=+Z, back=-X
        return R @ cam_in_rov

    @torch.no_grad()
    def __call__(self, srgb_u8: np.ndarray, rng_m: np.ndarray, cam_pos_usd, rov_quat_wxyz, t: float) -> np.ndarray:
        dev = self.dev
        img = torch.from_numpy(srgb_u8[..., :3]).to(dev).float() / 255.0
        lin = torch.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
        dist = torch.from_numpy(rng_m).to(dev).float()
        hit = dist < 99.0  # geometry covers the pixel (RTX returns inf/huge for sky)
        # world rays (usd) -> source frame
        R = torch.from_numpy(self.camera_axes_usd(rov_quat_wxyz)).to(dev).float()
        rd_u = self.dir_cam_norm @ R.T
        rd = torch.stack((rd_u[..., 0], rd_u[..., 2], -rd_u[..., 1]), -1)  # source frame, y up
        cam = torch.tensor([cam_pos_usd[0], cam_pos_usd[2] - SURFACE_Z, -cam_pos_usd[1]], device=dev, dtype=torch.float32)

        # ---- ray length: geometry, the surface, or the haze horizon
        d = torch.where(hit, dist, torch.full_like(dist, 250.0)).clamp(0.02, 250.0)
        up = rd[..., 1] > 1e-4
        d_surf = torch.where(up, (-cam[1] / rd[..., 1].clamp(min=1e-4)), torch.full_like(d, 1e9))
        hits_surface = (~hit) & up & (d_surf < 250.0)
        d = torch.where(hits_surface, d_surf, d)
        P = cam + rd * d[..., None]

        # ---- depth-derived normal (for caustics on up-facing floors)
        Pm = P.permute(2, 0, 1)[None]
        dx = Pm[..., :, 2:] - Pm[..., :, :-2]
        dy = Pm[..., 2:, :] - Pm[..., :-2, :]
        dx = F.pad(dx, (1, 1, 0, 0), mode="replicate")
        dy = F.pad(dy, (0, 0, 1, 1), mode="replicate")
        n = torch.cross(dy[0].permute(1, 2, 0), dx[0].permute(1, 2, 0), dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        n = torch.where((n * rd).sum(-1, keepdim=True) > 0, -n, n)

        # ---- sky seen through the surface
        surf = torch.zeros_like(lin)
        if hits_surface.any():
            q = P[..., [0, 2]]
            rip = torch.zeros(q.shape[:-1] + (2,), device=dev)
            for sc, ph, amp in ((1 / 13.0, 0.0, 1.0), (1 / 4.7, 1.3, 0.7), (1 / 37.0, 2.1, 0.8)):
                a = q * sc * 6.283
                rip[..., 0] += amp * torch.sin(a[..., 0] * 1.3 + a[..., 1] * 0.7 + t * (0.5 + ph * 0.1) + ph)
                rip[..., 1] += amp * torch.sin(a[..., 1] * 1.1 - a[..., 0] * 0.6 + t * (0.4 + ph * 0.1) + 2 * ph)
            fl = _ss(260.0, 60.0, d)[..., None]
            s = rip * fl * 0.16
            nn = torch.stack((-s[..., 0] * 0.8, -torch.ones_like(s[..., 0]), -s[..., 1] * 0.8), -1)
            nn = nn / nn.norm(dim=-1, keepdim=True)
            ci = (-(rd * nn).sum(-1)).clamp(0, 1)
            k = 1.0 - 1.769 * (1.0 - ci * ci)
            win = _ss(0.0, 0.22, k)
            fr = (1.0 - k.clamp(min=0).sqrt()) ** 5
            rr = rd / 1.33 + nn * (1.33 ** -1 - 0)  # refraction approx
            rr = rr / rr.norm(dim=-1, keepdim=True)
            sd = (rr * self.sun).sum(-1).clamp(min=0)
            gl = torch.tensor([1.0, 0.95, 0.85], device=dev)
            sky = (torch.tensor([0.30, 0.78, 1.0], device=dev) * 1.3
                   * (1 + 3.8 * (s[..., 0] * 0.6 - s[..., 1] * 0.8)).clamp(0.25, 3.0)[..., None]
                   + gl * ((sd ** 60) * 1.3 + (sd ** 500) * 12.0)[..., None]) * (1 - fr)[..., None]
            surf = torch.where(hits_surface[..., None], sky * win[..., None] + (1 - win[..., None]) * 0.25 * self.wcol, surf)

        # ---- scene radiance: RTX lit colour, caustics, depth extinction
        scene = lin * self.exposure * 1.25
        cs = _caustic_field(P[..., [0, 2]] - self.sun[[0, 2]] * (P[..., 1:2] / self.sun[1]), t)
        floor = (n[..., 1].clamp(0, 1) ** 1.5)
        caus = 0.62 + 0.38 * cs  # mean ~1, bright network
        caus = 1 + (caus - 1) * (1 - _ss(35.0, 100.0, d)) * floor * 0.45
        scene = scene * caus[..., None] * hit[..., None]
        trans = torch.exp(-self.sig * d[..., None])
        scene = scene * trans * _ss(230.0, 185.0, d)[..., None]
        scene = scene + surf * trans

        # ---- analytic in-scatter haze
        k = self.kd
        a = self.sig - k * rd[..., 1:2]
        integral = (1 - torch.exp(-a * d[..., None])) / a
        mu = (rd * self.sun).sum(-1, keepdim=True).clamp(min=0)
        haze = self.wcol * self.sig * torch.exp(k * cam[1]) * integral * (1.22 + 0.3 * mu ** 4)
        # soft large-scale mottling keeps distant water from looking flat
        mott = 0.86 + 0.14 * torch.sin(P[..., 0:1] * 0.045 + P[..., 2:3] * 0.03 + t * 0.05)
        c = scene + haze * mott * 0.8

        # ---- volumetric light shafts (ray-marched, depth-occluded)
        nstep = 28
        tmax = d.clamp(max=120.0)
        dt = tmax / nstep
        jitter = torch.frac(52.9829189 * torch.frac(self.px[..., 0] * 0.06711056 + self.px[..., 1] * 0.00583715))
        acc = torch.zeros_like(d)
        sgz = self.sig[1]
        sx = self.sun
        for i in range(nstep):
            tt = (i + jitter) * dt
            p = cam + rd * tt[..., None]
            q = p[..., [0, 2]] - sx[[0, 2]] * (p[..., 1:2] / sx[1])
            pat1 = torch.sin(q[..., 0] * 0.23 + q[..., 1] * 0.11 + t * 0.35) * torch.sin(q[..., 1] * 0.19 - q[..., 0] * 0.07 - t * 0.28)
            pat2 = torch.sin(q[..., 0] * 0.071 + 1.0 + t * 0.12) * torch.sin(q[..., 1] * 0.093 - 0.5)
            pat = _ss(0.0, 0.55, pat1 * 0.5 + 0.5) * _ss(-0.2, 0.7, pat2 * 0.5 + 0.5)
            depth_fall = torch.exp(-sgz * tt + k[1] * (p[..., 1] / sx[1]))
            acc = acc + depth_fall * (0.012 + pat * 6.0)
        mu_s = mu[..., 0]
        ph = 0.2 + 2.0 * mu_s ** 3
        shafts = (acc * dt * sgz)[..., None] * (self.wcol + torch.tensor([0.04, 0.07, 0.05], device=dev)) * self.sunc * ph[..., None]
        c = c + shafts.clamp(max=20.0) * self.shaft_gain * (0.55 + 0.45 * torch.exp(-d / 200.0))[..., None]

        # ---- marine snow
        c = self._snow(c, dist, hit, cam, R, t)

        # ---- post: bloom, vignette, filmic tonemap, grade
        bl = _blur(c.permute(2, 0, 1)[None].clamp(max=8.0), 31, 8.0)[0].permute(1, 2, 0)
        c = c * 0.94 + bl * 0.09
        qx = (self.px[..., 0] / self.w - 0.5)
        qy = (self.px[..., 1] / self.h - 0.5)
        c = c * (1 - (qx * qx + qy * qy) * 0.55)[..., None]
        c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
        c = c.clamp(0, 1)
        l0 = (c * torch.tensor([0.2126, 0.7152, 0.0722], device=dev)).sum(-1, keepdim=True)
        l = torch.lerp(l0, l0 * l0 * (3 - 2 * l0), 0.55)
        c = c * l / l0.clamp(min=1e-4)
        c = torch.lerp(c, l.expand_as(c), (_ss(0.55, 1.0, l) * 0.1))
        c = torch.lerp(l.expand_as(c), c, 0.93) + torch.tensor([0.008, 0.002, 0.0], device=dev)
        c = c.clamp(min=0) ** (1 / 2.2)
        c = c + (torch.rand_like(c[..., :1]) + torch.rand_like(c[..., :1]) - 1) / 255.0
        return (c.clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()

    def _snow(self, c, dist, hit, cam, R, t):
        dev = self.dev
        box = torch.tensor([60.0, 30.0, 60.0], device=dev)
        pts = (self.snow.T - 0.5) * box  # relative to a camera-centred box (source axes)
        pts = pts + torch.stack((torch.sin(t * 0.2 + self.snow_phase * 6.28) * 0.6,
                                 -t * 0.12 % 30.0 * 0 + torch.sin(t * 0.13 + self.snow_phase * 9.0) * 0.5,
                                 torch.cos(t * 0.17 + self.snow_phase * 6.28) * 0.6), -1)
        # source -> usd relative, then camera frame
        rel_usd = torch.stack((pts[:, 0], -pts[:, 2], pts[:, 1]), -1)
        rc = rel_usd @ R  # columns right, up, back
        z = -rc[:, 2]
        ok = z > 0.3
        u = rc[:, 0] / z.clamp(min=0.3) * self.f + self.w / 2
        v = -rc[:, 1] / z.clamp(min=0.3) * self.f + self.h / 2
        ok &= (u >= 1) & (u < self.w - 1) & (v >= 1) & (v < self.h - 1)
        ui, vi = u.long().clamp(1, self.w - 2), v.long().clamp(1, self.h - 2)
        r = torch.where(hit[vi, ui], dist[vi, ui], torch.full_like(z, 250.0))
        ok &= rc.norm(dim=-1) < r
        r_len = rc.norm(dim=-1)
        bright = torch.exp(-self.sig[1] * r_len) * (0.25 + 0.75 * self.snow_phase) * 1.4
        size = (self.f * 0.012 / r_len).clamp(0.6, 2.2)
        layer = torch.zeros((self.h, self.w), device=dev)
        w = (bright * ok.float() * (size ** 2) / 2.0).clamp(max=2.5)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                wk = 1.0 if dx == 0 and dy == 0 else 0.35
                layer.index_put_((vi + dy, ui + dx), w * wk, accumulate=True)
        return c + layer[..., None] * torch.tensor([0.55, 0.85, 1.0], device=dev) * 0.55
