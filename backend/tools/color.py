import cv2
import numpy as np


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255).clip(0, 255).astype(np.uint8)


def balance_color(reference: np.ndarray, candidate: np.ndarray, edits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a shared color cast from protected pixels and correct chroma while preserving luminance."""
    offset = np.zeros(2, np.float32)
    if reference.shape != candidate.shape or edits.shape != candidate.shape[:2]:
        return candidate, offset

    radius = max(3, round(min(edits.shape) * 0.025))
    protected = cv2.dilate(edits, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) == 0
    stride = max(1, min(edits.shape) // 320)
    source, output = _lab(reference[::stride, ::stride]), _lab(candidate[::stride, ::stride])
    stable = (protected[::stride, ::stride] & (np.abs(source[..., 0] - output[..., 0]) < 15)
              & (source[..., 0] > 7) & (source[..., 0] < 95))
    if np.count_nonzero(stable) < max(64, stable.size * 0.15):
        return candidate, offset

    measured = np.median(source[stable, 1:] - output[stable, 1:], axis=0)
    if np.linalg.norm(measured) < 1.6:
        return candidate, offset

    offset = np.clip(measured, -14, 14)
    corrected = np.empty_like(candidate)
    for top in range(0, candidate.shape[0], 256):
        block = _lab(candidate[top:top+256])
        block[..., 1:] += offset
        corrected[top:top+256] = _rgb(block)
    return corrected, offset


def preserve_recolor(before: np.ndarray, accepted: np.ndarray, candidate: np.ndarray,
                     recolored: np.ndarray, excluded: np.ndarray) -> np.ndarray:
    """Retain the approved chroma where the initial recolor actually changed it."""
    source, color, current = _lab(before), _lab(accepted), _lab(candidate)
    changed = np.linalg.norm(color[..., 1:] - source[..., 1:], axis=-1)
    same_region = (recolored > 0) & (excluded == 0) & (np.abs(color[..., 0] - current[..., 0]) < 28)
    samples = same_region & (changed >= 14)
    if np.count_nonzero(samples) < 16:
        return candidate
    approved_center = np.median(color[samples, 1:], axis=0)
    candidate_center = np.median(current[samples, 1:], axis=0)
    offset = approved_center - candidate_center
    if np.linalg.norm(offset) < 4:
        return candidate

    approved_spread = np.linalg.norm(color[..., 1:] - approved_center, axis=-1)
    candidate_spread = np.linalg.norm(current[..., 1:] - candidate_center, axis=-1)
    spread = np.maximum(approved_spread, candidate_spread)
    weight = np.clip((changed - 9) / 8, 0, 1) * np.clip((20 - spread) / 12, 0, 1)
    weight *= same_region
    affected = weight > 0
    if not affected.any():
        return candidate

    current[..., 1:] += offset * weight[..., None]
    result = candidate.copy()
    result[affected] = _rgb(current)[affected]
    return result
