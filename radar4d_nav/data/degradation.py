"""Physics-inspired visual degradation engine and spatial visual quality cue extraction.

Simulates adverse environmental conditions where RGB cameras degrade severely
while 4D mmWave radar remains unaffected:
  - Low-light / Night (exposure drop + shot/read sensor noise)
  - Dense Fog / Smoke (Koschmieder atmospheric scattering model using metric depth)
  - Headlight / Sun Glare (localized high-intensity bloom + sensor saturation)
  - Motion Blur (1D directional kernel)
  - Partial Lens Occlusion (mud/water droplets on camera lens)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter


@dataclass
class DegradationResult:
    """Output of applying visual degradation to a clean RGB image."""

    image: np.ndarray  # (H, W, 3) float32 in [0, 1]
    visibility_map: np.ndarray  # (H, W) float32 in [0, 1], 1=clear, 0=fully degraded
    condition: str
    severity: float  # scalar in [0, 1]


def apply_visual_degradation(
    image: np.ndarray,
    depth_map: np.ndarray,
    condition: str = "clean",
    severity: float = 0.0,
    rng: np.random.Generator | None = None,
) -> DegradationResult:
    """Apply realistic adverse-environment visual degradation to an RGB image.

    Args:
        image: Clean RGB image of shape (H, W, 3) float32 in [0, 1].
        depth_map: Per-pixel metric depth (meters) of shape (H, W) float32.
        condition: One of 'clean', 'night', 'fog', 'glare', 'blur', 'occlusion', 'extreme_fog_night'.
        severity: Degradation strength in [0.0, 1.0].
        rng: Optional numpy random generator.
    """
    if rng is None:
        rng = np.random.default_rng()

    img = np.clip(image.astype(np.float32), 0.0, 1.0).copy()
    h, w, _ = img.shape
    vis_map = np.ones((h, w), dtype=np.float32)
    sev = float(np.clip(severity, 0.0, 1.0))

    if condition == "clean" or sev <= 1e-4:
        return DegradationResult(img, vis_map, "clean", 0.0)

    if condition == "night":
        # Exponential exposure attenuation + ISO noise
        gain = float(np.exp(-3.4 * sev))  # sev=1.0 -> ~0.033x light
        noise_std = 0.015 + 0.065 * sev
        img = img * gain + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)
        vis_map *= np.clip(1.0 - 0.92 * sev, 0.05, 1.0)

    elif condition == "fog":
        # Koschmieder model: I(x) = J(x)*t(x) + A*(1 - t(x)), t(x) = exp(-beta * d(x))
        beta = 0.04 + 0.42 * (sev ** 1.3)
        d = np.clip(depth_map.astype(np.float32), 0.2, 25.0)
        t = np.exp(-beta * d)
        airlight = np.array([0.84, 0.87, 0.90], dtype=np.float32)
        img = img * t[..., None] + airlight[None, None, :] * (1.0 - t[..., None])
        img += rng.normal(0.0, 0.01 * sev, size=img.shape).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)
        vis_map *= np.clip(t, 0.04, 1.0)

    elif condition == "glare":
        # Localized strong headlight / low-sun bloom saturating part or most of the frame
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy = float(rng.uniform(0.20 * h, 0.55 * h))
        cx = float(rng.uniform(0.25 * w, 0.75 * w))
        sigma_x = (0.14 + 0.26 * sev) * w
        sigma_y = (0.18 + 0.30 * sev) * h
        bloom = np.exp(-0.5 * (((xx - cx) / sigma_x) ** 2 + ((yy - cy) / sigma_y) ** 2))
        glare_intensity = (0.6 + 1.6 * sev) * bloom
        glare_color = np.array([1.0, 0.97, 0.88], dtype=np.float32)
        img = np.clip(img + glare_intensity[..., None] * glare_color[None, None, :], 0.0, 1.0)
        vis_map *= np.clip(1.0 - np.clip(glare_intensity, 0.0, 0.96), 0.04, 1.0)

    elif condition == "blur":
        sigma = 0.5 + 3.5 * sev
        for c in range(3):
            img[:, :, c] = gaussian_filter(img[:, :, c], sigma=(sigma * 0.6, sigma))
        vis_map *= np.clip(1.0 - 0.78 * sev, 0.15, 1.0)

    elif condition == "occlusion":
        # Mud / water splatter patches blocking camera view
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        occ_mask = np.zeros((h, w), dtype=np.float32)
        num_blobs = int(2 + round(5 * sev))
        for _ in range(num_blobs):
            cx = float(rng.uniform(0.1 * w, 0.9 * w))
            cy = float(rng.uniform(0.15 * h, 0.9 * h))
            rx = float(rng.uniform(0.08, 0.24) * w * (0.5 + 0.7 * sev))
            ry = float(rng.uniform(0.10, 0.28) * h * (0.5 + 0.7 * sev))
            dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            blob = np.clip(1.5 - dist2, 0.0, 1.0)
            occ_mask = np.maximum(occ_mask, blob)
        mud_color = np.array([0.16, 0.13, 0.10], dtype=np.float32)
        img = img * (1.0 - occ_mask[..., None]) + mud_color[None, None, :] * occ_mask[..., None]
        vis_map *= np.clip(1.0 - 0.95 * occ_mask, 0.05, 1.0)

    elif condition == "extreme_fog_night":
        # Combined dense smoke/fog + darkness + slight glare scatter
        res_fog = apply_visual_degradation(img, depth_map, "fog", sev * 0.95, rng)
        res_night = apply_visual_degradation(res_fog.image, depth_map, "night", sev * 0.85, rng)
        img = res_night.image
        vis_map = np.clip(res_fog.visibility_map * res_night.visibility_map, 0.03, 1.0)

    else:
        raise ValueError(f"Unknown degradation condition: {condition}")

    return DegradationResult(
        image=img.astype(np.float32),
        visibility_map=vis_map.astype(np.float32),
        condition=condition,
        severity=sev,
    )


def compute_image_quality_cues(image: np.ndarray) -> np.ndarray:
    """Extract 4-channel physics-based spatial visual quality cues from an RGB image.

    Returns array of shape (4, H, W) float32:
      ch0: local mean luminance (detects night / underexposure)
      ch1: local contrast / gradient energy (detects fog / washout / blur / occlusion)
      ch2: highlight clipping / saturation ratio (detects headlight / sun glare)
      ch3: local color variance / entropy proxy (detects uniform fog or dark noise)
    """
    img = np.clip(image.astype(np.float32), 0.0, 1.0)
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]

    # 1. Local luminance
    local_lum = uniform_filter(gray, size=7)

    # 2. Local contrast (Sobel-like gradient magnitude smoothed locally)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_mag = np.sqrt(gx * gx + gy * gy)
    local_contrast = np.clip(uniform_filter(grad_mag, size=7) * 5.0, 0.0, 1.0)

    # 3. Overexposure / glare clipping indicator
    overexposed = (np.max(img, axis=2) > 0.92).astype(np.float32)
    glare_ratio = uniform_filter(overexposed, size=7)

    # 4. Local standard deviation (structure/texture energy)
    local_sq = uniform_filter(gray * gray, size=7)
    local_std = np.sqrt(np.maximum(local_sq - local_lum * local_lum, 0.0))
    local_std_norm = np.clip(local_std * 4.0, 0.0, 1.0)

    return np.stack([local_lum, local_contrast, glare_ratio, local_std_norm], axis=0).astype(
        np.float32
    )


def sample_random_degradation(
    rng: np.random.Generator, prob: float = 0.70
) -> Tuple[str, float]:
    """Sample a random degradation type and severity for robust fusion training."""
    if rng.random() > prob:
        return "clean", 0.0
    conditions = ["night", "fog", "glare", "blur", "occlusion", "extreme_fog_night"]
    probs = [0.22, 0.26, 0.16, 0.10, 0.12, 0.14]
    cond = str(rng.choice(conditions, p=probs))
    sev = float(rng.uniform(0.35, 1.0))
    return cond, sev
