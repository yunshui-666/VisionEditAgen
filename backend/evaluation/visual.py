import cv2
import numpy as np
from skimage.metrics import structural_similarity

from backend.config import Settings
from backend.models import Box, VisualReview


def protected_metrics(before: np.ndarray, after: np.ndarray, edit_mask: np.ndarray,
                      threshold: int, *, frame: Box | None = None) -> VisualReview:
    """Measure on pixels (and SSIM windows) outside all authorized edits."""
    if frame is not None:
        x1, y1, x2, y2 = frame
        if not (0 <= x1 < x2 <= before.shape[1] and 0 <= y1 < y2 <= before.shape[0]):
            return VisualReview(status="unaligned", reason="累计坐标系超出原图范围")
        before = before[y1:y2, x1:x2]
        edit_mask = edit_mask[y1:y2, x1:x2]
    if before.shape != after.shape or edit_mask.shape != before.shape[:2]:
        return VisualReview(status="unaligned", reason="图像及 Mask 尺寸与已知坐标系不一致")
    protected = edit_mask == 0
    count = int(protected.sum())
    if not count:
        return VisualReview(status="no_protected_pixels", reason="当前范围无可测的保护像素")
    difference = np.abs(before[protected].astype(np.int16) - after[protected].astype(np.int16))
    values = {"mae": float(difference.mean()),
              "changed_ratio": float(np.mean(difference.max(axis=1) > threshold)),
              "protected_pixels": count}
    window = 7
    if min(before.shape[:2]) < window:
        return VisualReview(status="insufficient_pixels", **values, reason="图像小于 7×7 SSIM 窗口")
    valid = cv2.erode(protected.astype(np.uint8), np.ones((window, window), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if not valid.any():
        return VisualReview(status="insufficient_pixels", **values, reason="没有完全位于保护区内的 SSIM 窗口")
    # Luminance SSIM plus RGB MAE/change ratio gives both structural and chromatic coverage.
    a = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
    _, score_map = structural_similarity(a, b, data_range=255, win_size=window, full=True)
    return VisualReview(status="measured", ssim=float(np.clip(score_map[valid].mean(), -1, 1)),
                        ssim_pixels=int(valid.sum()), **values)


def visual_failure(visual: VisualReview | None, settings: Settings) -> str | None:
    if visual is None:
        return None
    if visual.status == "unaligned":
        return visual.reason
    if visual.ssim is not None and visual.ssim < settings.ssim_min:
        return f"保护区 SSIM {visual.ssim:.4f} 低于 {settings.ssim_min:g}"
    if visual.mae is not None and visual.mae > settings.mae_max:
        return f"保护区 MAE {visual.mae:.3f} 高于 {settings.mae_max:g}"
    if visual.changed_ratio is not None and visual.changed_ratio > settings.changed_ratio_max:
        return f"保护区变化比例 {visual.changed_ratio:.2%} 高于 {settings.changed_ratio_max:.2%}"
    return None
