"""Passive multi-signal anti-spoofing / fake-proxy detection in RAM.

Evaluates 5 complementary signals on an in-memory BGR frame:
1. 2D FFT screen moire / pixel-grid periodic peaks
2. Rectangular phone/photo bezel contour & edge framing (+40% expanded ROI)
3. Specular screen glare (HSV) & YCrCb chromatic flatness
4. High-frequency skin micro-texture & Laplacian detail ratio (cheek/forehead vs background)
5. Multi-frame 3D landmark parallax & eye-aspect ratio (EAR) micro-motion across >= 3 frames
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

    # Also detect strong axial spikes caused by rectangular LCD/OLED pixel grids
    axial_mask = ring_mask & ((np.abs(yy - 64) <= 2) | (np.abs(xx - 64) <= 2))
    axial_vals = mag[axial_mask]
    axial_z = (
        (float(np.max(axial_vals)) - median_val) / max(std_val, 1e-5)
        if axial_vals.size > 0
        else 0.0
    )
    effective_z = max(peak_z, axial_z * 1.05)

    # Natural faces have smooth spectral decay (peak_z ~ 2.4-4.5).
    # Periodic phone/monitor grids create sharp isolated peaks (peak_z >= 6.2).
    if effective_z <= 4.5:
        score = 1.0
    elif effective_z >= 7.2:
        score = 0.0
    else:
        score = 1.0 - (effective_z - 4.5) / 2.7

    return _clamp01(score), round(effective_z, 3)


def _score_bezel_edges(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
) -> tuple[float, bool]:
    """Check a +40% expanded ROI for crisp rectangular phone/photo bezels."""
    img_h, img_w = frame_bgr.shape[:2]
    x, y, w, h = (int(v) for v in face_box)
    if w <= 0 or h <= 0:
        return 0.5, False

    pad_x = int(round(w * 0.40))
    pad_y = int(round(h * 0.40))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.5, False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 45, 145)

    # Dilate lightly to close 1-2 px gaps along a phone bezel
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    roi_h, roi_w = roi.shape[:2]
    bezel_detected = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (w * h) * 0.80:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            bx, by, bw, bh = cv2.boundingRect(approx)
            # Exclude outer image frame border itself
            if bw >= roi_w - 2 and bh >= roi_h - 2 and x1 == 0 and y1 == 0:
                continue
            rectangularity = area / max(float(bw * bh), 1.0)
            if rectangularity >= 0.72 and bw >= w * 0.85 and bh >= h * 0.85:
                bezel_detected = True
                break

    if bezel_detected:
        return 0.05, True

    # Secondary check: orthogonal or slightly tilted long straight border lines around the face
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=max(int(min(w, h) * 0.60), 38),
        maxLineGap=10,
    )
    horiz_lines = 0
    vert_lines = 0
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            lx1, ly1, lx2, ly2 = line
            dx = abs(lx2 - lx1)
            dy = abs(ly2 - ly1)
            if dx >= w * 0.60 and dy <= max(8, int(dx * 0.12)):
                horiz_lines += 1
            elif dy >= h * 0.60 and dx <= max(8, int(dy * 0.12)):
                vert_lines += 1

    if horiz_lines >= 2 and vert_lines >= 2:
        return 0.15, True

    return 1.0, False


def _score_glare_and_flatness(face_crop: np.ndarray) -> tuple[float, dict[str, float]]:
    """Measure HSV specular backlight glare and YCrCb/micro-texture chromatic richness."""
    hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    glare_mask = (v_chan >= 235) & (s_chan <= 32)
    glare_ratio = float(np.mean(glare_mask))

    ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2YCrCb)
    cr_std = float(np.std(ycrcb[:, :, 1]))
    cb_std = float(np.std(ycrcb[:, :, 2]))
    chroma_std = cr_std + cb_std

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    micro_std = float(np.std(gray - smooth))

    # Glare penalty: blown-out white backlight glare is strongly screen-like
    if glare_ratio <= 0.03:
        glare_score = 1.0
    elif glare_ratio >= 0.14:
        glare_score = 0.0
    else:
        glare_score = 1.0 - (glare_ratio - 0.03) / 0.11

    # Chroma + micro-texture richness: flat uniform / printed crops score low
    chroma_score = _clamp01((chroma_std - 2.5) / 6.0)
    texture_score = _clamp01((micro_std - 1.5) / 4.5)

    combined = 0.50 * glare_score + 0.25 * chroma_score + 0.25 * texture_score
    return _clamp01(combined), {
        "glare_ratio": round(glare_ratio, 4),
        "chroma_std": round(chroma_std, 3),
        "micro_texture_std": round(micro_std, 3),
    }


def _score_skin_texture(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
    landmarks: dict[str, list[float]],
) -> tuple[float, dict[str, float]]:
    """Compare high-frequency skin micro-texture in cheek/forehead ROIs vs background sharpness."""
    img_h, img_w = frame_bgr.shape[:2]
    x, y, w, h = (int(v) for v in face_box)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + max(1, w))
    y2 = min(img_h, y + max(1, h))

    if x2 <= x1 or y2 <= y1:
        return 0.0, {"skin_lap_var": 0.0, "bg_lap_var": 0.0, "detail_ratio": 0.0}

    rx, ry = landmarks.get("right_eye", [x1 + w * 0.35, y1 + h * 0.38])
    lx, ly = landmarks.get("left_eye", [x1 + w * 0.65, y1 + h * 0.38])
    nx, _ny = landmarks.get("nose", [x1 + w * 0.50, y1 + h * 0.55])
    _mrx, mry = landmarks.get("mouth_right", [x1 + w * 0.38, y1 + h * 0.76])
    _mlx, mly = landmarks.get("mouth_left", [x1 + w * 0.62, y1 + h * 0.76])

    eye_mid_y = 0.5 * (ry + ly)
    mouth_mid_y = 0.5 * (mry + mly)

    # Candidate skin ROIs: forehead + left cheek + right cheek
    roi_boxes = [
        # Forehead
        (
            max(x1, int(min(rx, lx))),
            max(y1, int(y + 0.06 * h)),
            min(x2, int(max(rx, lx))),
            min(y2, int(eye_mid_y - 0.06 * h)),
        ),
        # Right cheek (viewer-left)
        (
            max(x1, int(rx - 0.10 * w)),
            max(y1, int(eye_mid_y + 0.10 * h)),
            min(x2, int(nx - 0.04 * w)),
            min(y2, int(mouth_mid_y - 0.04 * h)),
        ),
        # Left cheek (viewer-right)
        (
            max(x1, int(nx + 0.04 * w)),
            max(y1, int(eye_mid_y + 0.10 * h)),
            min(x2, int(lx + 0.10 * w)),
            min(y2, int(mouth_mid_y - 0.04 * h)),
        ),
    ]

    lap_vars: list[float] = []
    dog_stds: list[float] = []
    fine_stds: list[float] = []

    for bx1, by1, bx2, by2 in roi_boxes:
        if bx2 - bx1 >= 8 and by2 - by1 >= 8:
            patch = cv2.cvtColor(frame_bgr[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY).astype(
                np.float32
            )
            lap_vars.append(float(cv2.Laplacian(patch, cv2.CV_32F, ksize=3).var()))
            blur3 = cv2.GaussianBlur(patch, (3, 3), 0)
            blur9 = cv2.GaussianBlur(patch, (9, 9), 0)
            dog_stds.append(float(np.std(blur3 - blur9)))
            fine_stds.append(float(np.std(patch - blur3)))

    if not lap_vars:
        # Fallback to central face patch
        cw = x2 - x1
        ch = y2 - y1
        fx1 = x1 + int(cw * 0.2)
        fx2 = max(fx1 + 4, x1 + int(cw * 0.8))
        fy1 = y1 + int(ch * 0.2)
        fy2 = max(fy1 + 4, y1 + int(ch * 0.8))
        patch = cv2.cvtColor(frame_bgr[fy1:fy2, fx1:fx2], cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        lap_vars.append(float(cv2.Laplacian(patch, cv2.CV_32F, ksize=3).var()))
        blur3 = cv2.GaussianBlur(patch, (3, 3), 0)
        blur9 = cv2.GaussianBlur(patch, (9, 9), 0)
        dog_stds.append(float(np.std(blur3 - blur9)))
        fine_stds.append(float(np.std(patch - blur3)))

    skin_lap_var = float(np.mean(lap_vars))
    dog_std = float(np.mean(dog_stds))
    fine_std = float(np.mean(fine_stds))

    # Measure surrounding background sharpness outside face_box (+35% ring)
    pad_x = int(round(w * 0.35))
    pad_y = int(round(h * 0.35))
    ox1 = max(0, x - pad_x)
    oy1 = max(0, y - pad_y)
    ox2 = min(img_w, x + w + pad_x)
    oy2 = min(img_h, y + h + pad_y)
    outer_gray = cv2.cvtColor(frame_bgr[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY).astype(
        np.float32
    )
    outer_lap = cv2.Laplacian(outer_gray, cv2.CV_32F, ksize=3)

    bg_mask = np.ones(outer_gray.shape, dtype=bool)
    ix1 = max(0, x1 - ox1)
    iy1 = max(0, y1 - oy1)
    ix2 = max(ix1, x2 - ox1)
    iy2 = max(iy1, y2 - oy1)
    bg_mask[iy1:iy2, ix1:ix2] = False

    bg_pixels = outer_lap[bg_mask]
    bg_lap_var = float(np.var(bg_pixels)) if bg_pixels.size >= 32 else 0.0

    detail_ratio = skin_lap_var / max(bg_lap_var, 18.0)

    lap_score = _clamp01((skin_lap_var - 8.0) / 38.0)
    dog_score = _clamp01((dog_std - 0.8) / 2.6)
    ratio_score = _clamp01(detail_ratio / 0.45) if bg_lap_var > 40.0 else 1.0

    # Printed halftones & OLED subpixels exhibit excessive pixel-grid noise relative to smooth pores
    halftone_ratio = fine_std / max(dog_std, 0.3)
    halftone_penalty = (
        1.0
        if halftone_ratio <= 1.60
        else _clamp01(1.0 - (halftone_ratio - 1.60) / 0.85)
    )

    skin_texture_score = _clamp01(
        (0.40 * lap_score + 0.35 * dog_score + 0.25 * ratio_score) * halftone_penalty
    )
    return round(skin_texture_score, 4), {
        "skin_lap_var": round(skin_lap_var, 2),
        "bg_lap_var": round(bg_lap_var, 2),
        "detail_ratio": round(detail_ratio, 3),
        "skin_dog_std": round(dog_std, 3),
        "halftone_ratio": round(halftone_ratio, 3),
    }


def _compute_eye_ear_proxy(patch_gray: np.ndarray) -> float:
    """Estimate normalized vertical eye opening (EAR proxy) from a local eye patch."""
    if patch_gray.size == 0 or patch_gray.shape[0] < 4 or patch_gray.shape[1] < 4:
        return 0.0

    patch = patch_gray.astype(np.float32)
    h, _w = patch.shape
    band = max(1, h // 4)
    row_means = np.mean(patch, axis=1)
    eyelid_border = 0.5 * (
        float(np.mean(row_means[:band])) + float(np.mean(row_means[-band:]))
    )
    center_rows = row_means[band : max(band + 1, h - band)]
    center_min = float(np.min(center_rows))
    contrast_openness = max(0.0, eyelid_border - center_min) / max(
        float(np.std(patch)) + 5.0, 12.0
    )

    thresh = float(np.percentile(patch, 35))
    dark_rows = np.any(patch <= thresh, axis=1)
    dark_span = float(np.mean(dark_rows))
    return float(0.65 * contrast_openness + 0.35 * dark_span)


def extract_motion_sample(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
    landmarks: dict[str, list[float]],
) -> dict[str, float]:
    """Extract 3D landmark ratios & eye-aspect ratio (EAR) stats for temporal tracking."""
    rx, ry = landmarks["right_eye"]
    lx, ly = landmarks["left_eye"]
    nx, ny = landmarks["nose"]
    mrx, mry = landmarks["mouth_right"]
    mlx, mly = landmarks["mouth_left"]

    inter_ocular_dist = max(float(np.hypot(lx - rx, ly - ry)), 1.0)
    mid_eye_x = 0.5 * (rx + lx)
    mid_eye_y = 0.5 * (ry + ly)
    mid_mouth_y = 0.5 * (mry + mly)

    nose_dx_ratio = (nx - mid_eye_x) / inter_ocular_dist
    nose_dy_ratio = (ny - mid_eye_y) / inter_ocular_dist
    mouth_dy_ratio = (mid_mouth_y - mid_eye_y) / inter_ocular_dist

    img_h, img_w = frame_bgr.shape[:2]
    eye_vals: list[float] = []
    ear_vals: list[float] = []
    patch_rx = max(5, int(round(inter_ocular_dist * 0.22)))
    patch_ry = max(4, int(round(inter_ocular_dist * 0.15)))

    for ex, ey in ((rx, ry), (lx, ly)):
        x1 = max(0, int(round(ex)) - patch_rx)
        y1 = max(0, int(round(ey)) - patch_ry)
        x2 = min(img_w, int(round(ex)) + patch_rx)
        y2 = min(img_h, int(round(ey)) + patch_ry)
        if x2 > x1 and y2 > y1:
            patch = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            eye_vals.append(float(np.mean(patch)))
            ear_vals.append(_compute_eye_ear_proxy(patch))

    eye_mean = float(np.mean(eye_vals)) if eye_vals else 0.0
    ear_proxy = float(np.mean(ear_vals)) if ear_vals else 0.0
    return {
        "nose_dx_ratio": nose_dx_ratio,
        "nose_dy_ratio": nose_dy_ratio,
        "mouth_dy_ratio": mouth_dy_ratio,
        "eye_mean": eye_mean,
        "ear_proxy": ear_proxy,
    }


def _score_temporal_motion(
    track_history: Optional[list[dict[str, Any]]],
) -> tuple[float, str, dict[str, float]]:
    """Evaluate 3D landmark parallax and EAR variance across tracked frames."""
    min_frames = int(config.LIVENESS_MIN_FRAMES)
    frames_tracked = len(track_history) if track_history else 0
    if not track_history or frames_tracked < min_frames:
        return 0.5, "VERIFYING_LIVENESS", {
            "frames_tracked": float(frames_tracked),
            "parallax_variance": 0.0,
            "ear_variance": 0.0,
        }

    recent = track_history[-8:]
    nose_dx = [float(item.get("nose_dx_ratio", 0.0)) for item in recent]
    nose_dy = [float(item.get("nose_dy_ratio", 0.0)) for item in recent]
    mouth_dy = [float(item.get("mouth_dy_ratio", 0.0)) for item in recent]
    eye_means = [float(item.get("eye_mean", 0.0)) for item in recent]
    ear_vals = [float(item.get("ear_proxy", 0.0)) for item in recent]

    parallax_variance = float(
        np.std(nose_dx) + np.std(nose_dy) + 0.5 * np.std(mouth_dy)
    )
    ear_std = float(np.std(ear_vals))
    ear_variance = float(np.var(ear_vals))
    eye_std = float(np.std(eye_means))

    diag = {
        "frames_tracked": float(frames_tracked),
        "parallax_variance": round(parallax_variance, 6),
        "ear_variance": round(ear_variance, 6),
    }

    # A flat 2D photo held or tilted in front of the camera scales uniformly without 3D parallax
    if parallax_variance < float(config.LIVENESS_PARALLAX_MIN_VARIANCE):
        return 0.05, "STATIC_2D_PHOTO_PROXY", diag

    parallax_score = _clamp01(parallax_variance / 0.008)
    blink_score = _clamp01(max(ear_std / 0.04, eye_std / 2.2))
    motion_score = _clamp01(0.68 + 0.22 * parallax_score + 0.10 * blink_score)
    return motion_score, "natural_3d_motion", diag


def evaluate_liveness(
    frame_bgr: np.ndarray,
    face_box: list[int] | tuple[int, int, int, int],
    landmarks: dict[str, list[float]],
    track_history: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate passive multi-signal liveness strictly in RAM.

    Requires at least ``config.LIVENESS_MIN_FRAMES`` (3) tracked frames before
    confirming 3D parallax. Flags spoofs when ``liveness_score < 0.72`` or when
    a hard anti-spoof rule triggers (e.g. ``STATIC_2D_PHOTO_PROXY``,
    ``SCREEN_OR_PRINT_TEXTURE``).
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
            "verifying": False,
            "liveness_score": 0.0,
            "spoof_reason": "invalid_face_region",
            "flags": ["invalid_face_region"],
            "signals": {},
        }

    face_crop = frame_bgr[y1:y2, x1:x2]
    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

    moire_score, fft_peak_z = _score_fft_moire(gray_crop)
    bezel_score, bezel_detected = _score_bezel_edges(frame_bgr, (x, y, w, h))
    surface_score, surface_metrics = _score_glare_and_flatness(face_crop)
    skin_texture_score, skin_metrics = _score_skin_texture(
        frame_bgr, (x, y, w, h), landmarks
    )
    motion_score, motion_state, motion_diag = _score_temporal_motion(track_history)

    verifying = motion_state == "VERIFYING_LIVENESS"

    weighted_score = round(
        0.22 * moire_score
        + 0.20 * bezel_score
        + 0.18 * surface_score
        + 0.20 * skin_texture_score
        + 0.20 * motion_score,
        4,
    )

    flags: list[str] = []
    if not verifying and motion_state == "STATIC_2D_PHOTO_PROXY":
        flags.append("STATIC_2D_PHOTO_PROXY")
    if skin_texture_score < float(config.LIVENESS_SKIN_TEXTURE_MIN):
        flags.append("SCREEN_OR_PRINT_TEXTURE")
    if bezel_detected:
        flags.append("DEVICE_BEZEL_DETECTED")
    if fft_peak_z >= 6.2:
        flags.append("SCREEN_MOIRE_PATTERN")
    if float(surface_metrics["glare_ratio"]) >= 0.12:
        flags.append("SCREEN_GLARE_DETECTED")

    if verifying:
        is_live = False
        liveness_score = weighted_score
        spoof_reason: Optional[str] = None
    else:
        if flags:
            liveness_score = round(min(weighted_score, 0.45), 4)
            is_live = False
            spoof_reason = flags[0]
        else:
            liveness_score = weighted_score
            is_live = liveness_score >= float(config.LIVENESS_THRESHOLD)
            spoof_reason = None
            if not is_live:
                weighted_risks = {
                    "STATIC_2D_PHOTO_PROXY": 0.20 * (1.0 - motion_score),
                    "SCREEN_OR_PRINT_TEXTURE": 0.20 * (1.0 - skin_texture_score),
                    "SCREEN_MOIRE_PATTERN": 0.22 * (1.0 - moire_score),
                    "DEVICE_BEZEL_DETECTED": 0.20 * (1.0 - bezel_score),
                    "SCREEN_GLARE_OR_FLAT_TEXTURE": 0.18 * (1.0 - surface_score),
                }
                spoof_reason = max(weighted_risks, key=weighted_risks.get)  # type: ignore[arg-type]
                flags.append(spoof_reason)

    return {
        "is_live": is_live,
        "verifying": verifying,
        "liveness_score": liveness_score,
        "spoof_reason": spoof_reason,
        "flags": flags,
        "signals": {
            "moire_score": round(moire_score, 3),
            "fft_peak_z": fft_peak_z,
            "bezel_score": round(bezel_score, 3),
            "bezel_detected": bezel_detected,
            "surface_score": round(surface_score, 3),
            **surface_metrics,
            "skin_texture_score": round(skin_texture_score, 3),
            **skin_metrics,
            "motion_score": round(motion_score, 3),
            "motion_state": motion_state,
            **motion_diag,
        },
    }
