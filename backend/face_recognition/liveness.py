"""Passive multi-signal anti-spoofing / fake-proxy detection in RAM.

Evaluates 4 complementary signals on an in-memory BGR frame:
1. 2D FFT screen moire / pixel-grid periodic peaks
2. Rectangular phone/photo bezel contour & edge framing (+35% expanded crop)
3. Specular screen glare (HSV) & YCrCb/micro-texture chromatic flatness
4. Temporal micro-motion & 3D landmark parallax across track history
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

try:
    import config
except ImportError:
    from backend import config


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _score_fft_moire(gray_crop: np.ndarray) -> tuple[float, float]:
    """Detect periodic screen pixel-grid / moire spikes in 2D FFT power spectrum."""
    resized = cv2.resize(gray_crop, (128, 128), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    resized -= float(np.mean(resized))

    hann_1d = np.hanning(128).astype(np.float32)
    window = np.outer(hann_1d, hann_1d)
    windowed = resized * window

    fft_shift = np.fft.fftshift(np.fft.fft2(windowed))
    mag = np.log1p(np.abs(fft_shift))

    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((yy - 64) ** 2 + (xx - 64) ** 2)
    ring_mask = (dist >= 12.0) & (dist <= 58.0)

    ring_vals = mag[ring_mask]
    if ring_vals.size == 0:
        return 1.0, 0.0

    median_val = float(np.median(ring_vals))
    std_val = float(np.std(ring_vals))
    max_val = float(np.max(ring_vals))
    peak_z = (max_val - median_val) / max(std_val, 1e-5)

    # Natural faces have smooth spectral decay (peak_z ~ 2.5-4.8).
    # Periodic phone/monitor grids create sharp isolated peaks (peak_z >= 6.5).
    if peak_z <= 5.0:
        score = 1.0
    elif peak_z >= 8.5:
        score = 0.0
    else:
        score = 1.0 - (peak_z - 5.0) / 3.5

    return _clamp01(score), round(peak_z, 3)


def _score_bezel_edges(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
) -> tuple[float, bool]:
    """Check a +35% expanded ROI for crisp rectangular phone/photo bezels."""
    img_h, img_w = frame_bgr.shape[:2]
    x, y, w, h = (int(v) for v in face_box)
    if w <= 0 or h <= 0:
        return 0.5, False

    pad_x = int(round(w * 0.35))
    pad_y = int(round(h * 0.35))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.5, False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 55, 165)

    # Dilate lightly to close 1-2 px gaps along a phone bezel
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    roi_h, roi_w = roi.shape[:2]
    bezel_detected = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (w * h) * 0.85:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            bx, by, bw, bh = cv2.boundingRect(approx)
            # Exclude outer image frame border itself
            if bw >= roi_w - 2 and bh >= roi_h - 2 and x1 == 0 and y1 == 0:
                continue
            rectangularity = area / max(float(bw * bh), 1.0)
            if rectangularity >= 0.78 and bw >= w * 0.90 and bh >= h * 0.90:
                bezel_detected = True
                break

    if bezel_detected:
        return 0.1, True

    # Secondary check: orthogonal long straight border lines around the face
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=45,
        minLineLength=max(int(min(w, h) * 0.65), 40),
        maxLineGap=8,
    )
    horiz_lines = 0
    vert_lines = 0
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            lx1, ly1, lx2, ly2 = line
            dx = abs(lx2 - lx1)
            dy = abs(ly2 - ly1)
            if dy <= 4 and dx >= w * 0.65:
                horiz_lines += 1
            elif dx <= 4 and dy >= h * 0.65:
                vert_lines += 1

    if horiz_lines >= 2 and vert_lines >= 2:
        return 0.25, True

    return 1.0, False


def _score_glare_and_flatness(face_crop: np.ndarray) -> tuple[float, dict[str, float]]:
    """Measure HSV specular backlight glare and YCrCb/micro-texture chromatic richness."""
    hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    glare_mask = (v_chan >= 242) & (s_chan <= 28)
    glare_ratio = float(np.mean(glare_mask))

    ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2YCrCb)
    cr_std = float(np.std(ycrcb[:, :, 1]))
    cb_std = float(np.std(ycrcb[:, :, 2]))
    chroma_std = cr_std + cb_std

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    micro_std = float(np.std(gray - smooth))

    # Glare penalty: > 0.12 blown-out white glare is strongly screen-like
    if glare_ratio <= 0.04:
        glare_score = 1.0
    elif glare_ratio >= 0.18:
        glare_score = 0.0
    else:
        glare_score = 1.0 - (glare_ratio - 0.04) / 0.14

    # Chroma + micro-texture richness: flat uniform / printed crops score low
    chroma_score = _clamp01((chroma_std - 2.5) / 6.0)
    texture_score = _clamp01((micro_std - 1.5) / 4.5)

    combined = 0.45 * glare_score + 0.30 * chroma_score + 0.25 * texture_score
    return _clamp01(combined), {
        "glare_ratio": round(glare_ratio, 4),
        "chroma_std": round(chroma_std, 3),
        "micro_texture_std": round(micro_std, 3),
    }


def extract_motion_sample(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
    landmarks: dict[str, list[float]],
) -> dict[str, float]:
    """Extract lightweight landmark geometry & eye-region stats for temporal tracking."""
    rx, ry = landmarks["right_eye"]
    lx, ly = landmarks["left_eye"]
    nx, ny = landmarks["nose"]
    mrx, mry = landmarks["mouth_right"]
    mlx, mly = landmarks["mouth_left"]

    eye_span = max(float(np.hypot(lx - rx, ly - ry)), 1.0)
    mid_eye_x = 0.5 * (rx + lx)
    mid_eye_y = 0.5 * (ry + ly)
    mid_mouth_y = 0.5 * (mry + mly)

    nose_dx_ratio = (nx - mid_eye_x) / eye_span
    nose_dy_ratio = (ny - mid_eye_y) / eye_span
    mouth_dy_ratio = (mid_mouth_y - mid_eye_y) / eye_span

    # Sample local eye patch brightness to detect natural blinks / micro-saccades
    img_h, img_w = frame_bgr.shape[:2]
    eye_vals: list[float] = []
    patch_r = max(4, int(round(eye_span * 0.16)))
    for ex, ey in ((rx, ry), (lx, ly)):
        x1 = max(0, int(round(ex)) - patch_r)
        y1 = max(0, int(round(ey)) - patch_r)
        x2 = min(img_w, int(round(ex)) + patch_r)
        y2 = min(img_h, int(round(ey)) + patch_r)
        if x2 > x1 and y2 > y1:
            patch = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            eye_vals.append(float(np.mean(patch)))

    eye_mean = float(np.mean(eye_vals)) if eye_vals else 0.0
    return {
        "nose_dx_ratio": nose_dx_ratio,
        "nose_dy_ratio": nose_dy_ratio,
        "mouth_dy_ratio": mouth_dy_ratio,
        "eye_mean": eye_mean,
    }


def _score_temporal_motion(track_history: Optional[list[dict[str, Any]]]) -> tuple[float, str]:
    """Evaluate 3D landmark parallax and eye-intensity variance across recent track frames."""
    if not track_history or len(track_history) < 3:
        return 0.72, "insufficient_history_neutral"

    recent = track_history[-8:]
    nose_dx = [float(item.get("nose_dx_ratio", 0.0)) for item in recent]
    nose_dy = [float(item.get("nose_dy_ratio", 0.0)) for item in recent]
    mouth_dy = [float(item.get("mouth_dy_ratio", 0.0)) for item in recent]
    eye_means = [float(item.get("eye_mean", 0.0)) for item in recent]

    parallax_std = float(np.std(nose_dx) + np.std(nose_dy) + np.std(mouth_dy))
    eye_std = float(np.std(eye_means))

    # A rigid 2D photo/screen held static exhibits virtually zero 3D parallax & blink delta
    if parallax_std < 0.0012 and eye_std < 0.75:
        return 0.15, "static_planar_rigidity"

    parallax_score = _clamp01(parallax_std / 0.012)
    blink_score = _clamp01(eye_std / 2.8)
    return _clamp01(0.55 + 0.25 * parallax_score + 0.20 * blink_score), "natural_motion"


def evaluate_liveness(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
    landmarks: dict[str, list[float]],
    track_history: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate passive multi-signal liveness strictly in RAM.

    Returns ``{"is_live": bool, "liveness_score": float, "spoof_reason": str | None}``
    along with per-signal diagnostics. Flags spoofs when ``liveness_score < 0.55``.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Frame must be a non-empty numpy array")

    img_h, img_w = frame_bgr.shape[:2]
    x, y, w, h = (int(v) for v in face_box)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + max(1, w))
    y2 = min(img_h, y + max(1, h))

    if x2 <= x1 or y2 <= y1:
        return {
            "is_live": False,
            "liveness_score": 0.0,
            "spoof_reason": "invalid_face_region",
            "signals": {},
        }

    face_crop = frame_bgr[y1:y2, x1:x2]
    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

    moire_score, fft_peak_z = _score_fft_moire(gray_crop)
    bezel_score, bezel_detected = _score_bezel_edges(frame_bgr, (x, y, w, h))
    surface_score, surface_metrics = _score_glare_and_flatness(face_crop)
    motion_score, motion_state = _score_temporal_motion(track_history)

    liveness_score = round(
        0.30 * moire_score
        + 0.25 * bezel_score
        + 0.25 * surface_score
        + 0.20 * motion_score,
        4,
    )
    is_live = liveness_score >= float(config.LIVENESS_THRESHOLD)

    spoof_reason: Optional[str] = None
    if not is_live:
        weighted_risks = {
            "screen_moire_pattern": 0.30 * (1.0 - moire_score),
            "device_bezel_detected": 0.25 * (1.0 - bezel_score),
            "screen_glare_or_flat_texture": 0.25 * (1.0 - surface_score),
            "static_planar_motion": 0.20 * (1.0 - motion_score),
        }
        spoof_reason = max(weighted_risks, key=weighted_risks.get)  # type: ignore[arg-type]

    return {
        "is_live": is_live,
        "liveness_score": liveness_score,
        "spoof_reason": spoof_reason,
        "signals": {
            "moire_score": round(moire_score, 3),
            "fft_peak_z": fft_peak_z,
            "bezel_score": round(bezel_score, 3),
            "bezel_detected": bezel_detected,
            "surface_score": round(surface_score, 3),
            **surface_metrics,
            "motion_score": round(motion_score, 3),
            "motion_state": motion_state,
        },
    }
