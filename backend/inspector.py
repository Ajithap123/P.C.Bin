"""
Automated PCB / Breadboard Inspection Engine.
Uses pure OpenCV + NumPy (no scikit-image dependency required):
  1. CLAHE illumination normalization + Gaussian smoothing
  2. ORB keypoint matching + Lowe's ratio test + RANSAC homography alignment
  3. Vectorized Gaussian-windowed SSIM difference map + thresholding
  4. Morphological cleanup, contour extraction, and heuristic defect labeling
"""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class Defect:
    id: int
    label: str
    x: int
    y: int
    w: int
    h: int
    area: int
    mean_diff: float
    severity: str


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """Convert to grayscale and normalize uneven lighting with CLAHE."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    return cv2.GaussianBlur(norm, (5, 5), 0)


def compute_ssim(
    img1: np.ndarray, img2: np.ndarray, win_size: int = 11
) -> Tuple[float, np.ndarray]:
    """
    Fast vectorized SSIM matching Wang et al. (2004) using OpenCV GaussianBlur.
    Returns (mean_ssim_score, ssim_map_float32_in_0_1).
    """
    k = max(3, win_size | 1)  # force odd kernel size
    sigma = 1.5
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    a = img1.astype(np.float32)
    b = img2.astype(np.float32)

    mu1 = cv2.GaussianBlur(a, (k, k), sigma)
    mu2 = cv2.GaussianBlur(b, (k, k), sigma)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(a * a, (k, k), sigma) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (k, k), sigma) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (k, k), sigma) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)
    return float(np.mean(ssim_map)), ssim_map


def align_to_reference(
    ref_gray: np.ndarray,
    test_bgr: np.ndarray,
    test_gray: np.ndarray,
    nfeatures: int = 4000,
    ratio: float = 0.75,
    min_inliers: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Align test image onto the golden reference frame via ORB + RANSAC homography."""
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(test_gray, None)

    if des1 is None or des2 is None:
        raise ValueError("Could not extract ORB descriptors from one or both images.")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = [
        m
        for pair in raw_matches
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < ratio * n.distance
    ]

    if len(good) < min_inliers:
        raise ValueError(
            f"Not enough good feature matches ({len(good)} < {min_inliers}). "
            "Try a clearer, flatter top-down photo or lower alignment strictness."
        )

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_test = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_test, pts_ref, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    if H is None or inliers < min_inliers:
        raise ValueError(
            f"Homography failed or too few inliers ({inliers} < {min_inliers})."
        )

    h, w = ref_gray.shape[:2]
    aligned_bgr = cv2.warpPerspective(test_bgr, H, (w, h))
    aligned_gray = cv2.warpPerspective(test_gray, H, (w, h))
    valid_mask = cv2.warpPerspective(
        np.full(test_gray.shape[:2], 255, dtype=np.uint8), H, (w, h)
    )
    return aligned_bgr, aligned_gray, valid_mask, inliers, len(good)


def _classify_defect(
    ref_bgr: np.ndarray,
    aligned_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
) -> Tuple[str, str]:
    """Heuristic classifier comparing color, brightness, and aspect ratio inside a defect ROI."""
    x, y, w, h = box
    ref_roi = ref_bgr[y : y + h, x : x + w]
    test_roi = aligned_bgr[y : y + h, x : x + w]

    ref_gray = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test_roi, cv2.COLOR_BGR2GRAY)

    ref_hsv = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2HSV)
    test_hsv = cv2.cvtColor(test_roi, cv2.COLOR_BGR2HSV)

    bright_delta = float(np.mean(test_gray) - np.mean(ref_gray))
    mean_test_sat = float(np.mean(test_hsv[:, :, 1]))
    sat_delta = float(abs(mean_test_sat - float(np.mean(ref_hsv[:, :, 1]))))
    aspect = max(w, h) / max(1, min(w, h))

    # Bright, low-saturation metallic bridge spanning solder pads
    if bright_delta > 20 and mean_test_sat < 85:
        return "Solder Bridge", "high"

    # Colored jumper wire shifted or added/removed
    if sat_delta > 28 or (aspect > 2.4 and mean_test_sat > 85):
        return "Misplaced Jumper", "high"

    # Component removed leaving flatter/darker PCB substrate or pads
    if np.std(test_gray) < np.std(ref_gray) * 0.78 or bright_delta < -16:
        return "Missing Component", "high"

    return "Surface Anomaly", "medium"


def _label_color(label: str) -> Tuple[int, int, int]:
    palette = {
        "Missing Component": (72, 72, 240),    # red (BGR)
        "Solder Bridge": (35, 165, 255),       # orange
        "Misplaced Jumper": (245, 190, 50),    # cyan-blue
        "Surface Anomaly": (220, 100, 220),    # magenta
    }
    return palette.get(label, (0, 0, 255))


def inspect_arrays(
    ref_bgr: np.ndarray,
    test_bgr: np.ndarray,
    nfeatures: int = 4000,
    min_area: int = 250,
    diff_threshold: float = 0.35,
    ssim_win: int = 11,
) -> Dict:
    """Run the full PCB/breadboard inspection pipeline on two BGR numpy arrays."""
    t0 = time.perf_counter()

    max_dim = 1600
    h0, w0 = ref_bgr.shape[:2]
    if max(h0, w0) > max_dim:
        scale = max_dim / max(h0, w0)
        ref_bgr = cv2.resize(
            ref_bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA
        )

    ht, wt = test_bgr.shape[:2]
    if max(ht, wt) > max_dim:
        scale = max_dim / max(ht, wt)
        test_bgr = cv2.resize(
            test_bgr, (int(wt * scale), int(ht * scale)), interpolation=cv2.INTER_AREA
        )

    ref_gray = preprocess(ref_bgr)
    test_gray = preprocess(test_bgr)

    aligned_bgr, aligned_gray, valid_mask, inliers, good_matches = align_to_reference(
        ref_gray, test_bgr, test_gray, nfeatures=nfeatures
    )

    ssim_score, ssim_map = compute_ssim(ref_gray, aligned_gray, win_size=ssim_win)

    # Invert SSIM map so defects glow bright (0..255)
    inv_diff = np.clip((1.0 - ssim_map) * 255.0, 0, 255).astype(np.uint8)

    # Erode valid_mask + trim outer border margin to suppress perspective warp seams
    h_img, w_img = ref_gray.shape[:2]
    border_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    inner_mask = cv2.erode(valid_mask, border_kernel)
    margin = max(8, int(min(h_img, w_img) * 0.02))
    inner_mask[:margin, :] = 0
    inner_mask[-margin:, :] = 0
    inner_mask[:, :margin] = 0
    inner_mask[:, -margin:] = 0

    inv_diff = cv2.bitwise_and(inv_diff, inv_diff, mask=inner_mask)

    thresh_val = int(np.clip(diff_threshold * 255.0, 15, 230))
    _, bin_fixed = cv2.threshold(inv_diff, thresh_val, 255, cv2.THRESH_BINARY)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    clean_mask = cv2.morphologyEx(bin_fixed, cv2.MORPH_OPEN, kernel_open, iterations=1)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defects: List[Defect] = []
    annotated = aligned_bgr.copy()
    defect_idx = 0

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = int(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # Skip thin outer seam artifacts spanning almost the entire board
        if w > w_img * 0.90 and h > h_img * 0.90:
            continue
        mean_diff = float(np.mean(inv_diff[y : y + h, x : x + w]) / 255.0)
        if mean_diff < diff_threshold * 0.45:
            continue

        defect_idx += 1
        label, severity = _classify_defect(ref_bgr, aligned_bgr, (x, y, w, h))
        defects.append(
            Defect(
                id=defect_idx,
                label=label,
                x=int(x),
                y=int(y),
                w=int(w),
                h=int(h),
                area=area,
                mean_diff=round(mean_diff, 3),
                severity=severity,
            )
        )

        color = _label_color(label)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        tag = f"#{defect_idx} {label}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y - 4)
        cv2.rectangle(annotated, (x, ty - th - 6), (x + tw + 8, ty + 2), color, -1)
        cv2.putText(
            annotated,
            tag,
            (x + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 15, 18),
            1,
            cv2.LINE_AA,
        )

    heatmap = cv2.applyColorMap(inv_diff, cv2.COLORMAP_INFERNO)
    mask_bgr = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)

    top = np.hstack([ref_bgr, annotated])
    bottom = np.hstack([heatmap, mask_bgr])
    grid = np.vstack([top, bottom])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "status": "PASS" if len(defects) == 0 else "FAIL",
        "width": int(w_img),
        "height": int(h_img),
        "ssim_score": round(ssim_score, 4),
        "inliers": inliers,
        "good_matches": good_matches,
        "defect_count": len(defects),
        "processing_ms": elapsed_ms,
        "defects": [asdict(d) for d in defects],
        "images": {
            "reference": _encode_png_b64(ref_bgr),
            "aligned": _encode_png_b64(aligned_bgr),
            "annotated": _encode_png_b64(annotated),
            "heatmap": _encode_png_b64(heatmap),
            "mask": _encode_png_b64(mask_bgr),
            "grid": _encode_png_b64(grid),
        },
    }


def decode_upload(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded file could not be decoded as a valid image.")
    return img


def generate_sample_pair(
    width: int = 800, height: int = 560
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a clean synthetic golden PCB and a test PCB with slight perspective
    warp + lighting shift + 3 realistic faults (missing resistor, solder bridge,
    misplaced jumper) so users can test the app immediately.
    """
    rng = np.random.default_rng(42)

    def _draw_base(include_r1: bool = True, bridge: bool = False, shift_jumper: bool = False) -> np.ndarray:
        board = np.full((height, width, 3), (38, 92, 42), dtype=np.uint8)

        cv2.rectangle(board, (24, 24), (width - 24, height - 24), (210, 228, 210), 2)
        for cx, cy in [(48, 48), (width - 48, 48), (48, height - 48), (width - 48, height - 48)]:
            cv2.circle(board, (cx, cy), 18, (180, 175, 130), -1)
            cv2.circle(board, (cx, cy), 11, (22, 26, 22), -1)

        traces = [
            [(130, 140), (320, 140), (360, 180), (490, 180)],
            [(130, 220), (260, 220), (300, 260), (490, 260)],
            [(130, 320), (340, 320), (380, 360), (620, 360)],
            [(180, 420), (540, 420), (580, 390), (690, 390)],
            [(560, 120), (560, 220), (660, 220)],
            [(220, 90), (220, 190)],
            [(640, 280), (640, 460)],
        ]
        for pts in traces:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(board, [arr], False, (62, 138, 66), 6, cv2.LINE_AA)
            cv2.polylines(board, [arr], False, (86, 172, 92), 2, cv2.LINE_AA)

        cv2.rectangle(board, (340, 170), (490, 310), (32, 34, 38), -1)
        cv2.rectangle(board, (340, 170), (490, 310), (70, 74, 80), 2)
        cv2.circle(board, (362, 192), 6, (180, 185, 190), -1)
        cv2.putText(board, "ATMEGA328", (354, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 210, 215), 1, cv2.LINE_AA)
        for py in range(185, 305, 20):
            cv2.rectangle(board, (320, py - 4), (340, py + 4), (200, 205, 210), -1)
            cv2.rectangle(board, (490, py - 4), (510, py + 4), (200, 205, 210), -1)

        for i in range(8):
            py = 135 + i * 32
            cv2.rectangle(board, (112, py - 9), (144, py + 9), (26, 26, 30), -1)
            cv2.circle(board, (128, py), 5, (212, 182, 95), -1)

        # R1 (missing fault target)
        cv2.rectangle(board, (186, 128), (274, 152), (210, 225, 210), 1)
        cv2.circle(board, (176, 140), 7, (195, 195, 190), -1)
        cv2.circle(board, (284, 140), 7, (195, 195, 190), -1)
        cv2.putText(board, "R1", (222, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 232, 220), 1, cv2.LINE_AA)
        if include_r1:
            cv2.line(board, (176, 140), (284, 140), (200, 202, 208), 3)
            cv2.rectangle(board, (198, 128), (262, 152), (168, 198, 224), -1)
            cv2.rectangle(board, (210, 128), (216, 152), (40, 65, 140), -1)
            cv2.rectangle(board, (224, 128), (230, 152), (35, 35, 35), -1)
            cv2.rectangle(board, (238, 128), (244, 152), (35, 50, 200), -1)
            cv2.rectangle(board, (250, 128), (255, 152), (75, 175, 215), -1)

        # R2 (always present)
        cv2.circle(board, (176, 220), 7, (195, 195, 190), -1)
        cv2.circle(board, (284, 220), 7, (195, 195, 190), -1)
        cv2.line(board, (176, 220), (284, 220), (200, 202, 208), 3)
        cv2.rectangle(board, (198, 208), (262, 232), (170, 202, 226), -1)
        cv2.rectangle(board, (212, 208), (218, 232), (35, 130, 210), -1)
        cv2.rectangle(board, (226, 208), (232, 232), (35, 130, 210), -1)
        cv2.rectangle(board, (240, 208), (246, 232), (40, 65, 140), -1)
        cv2.putText(board, "R2", (222, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 232, 220), 1, cv2.LINE_AA)

        for cx, cy, lbl in [(610, 140, "C1"), (685, 140, "C2"), (625, 440, "C3")]:
            cv2.circle(board, (cx, cy), 24, (125, 70, 42), -1)
            cv2.circle(board, (cx, cy), 20, (195, 198, 204), -1)
            cv2.line(board, (cx - 12, cy), (cx + 12, cy), (130, 135, 140), 2)
            cv2.line(board, (cx, cy - 12), (cx, cy + 12), (130, 135, 140), 2)
            cv2.putText(board, lbl, (cx - 12, cy + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 232, 220), 1, cv2.LINE_AA)

        for i in range(4):
            px = 540 + i * 26
            cv2.circle(board, (px, 270), 8, (195, 195, 190), -1)
            cv2.circle(board, (px, 270), 3, (35, 35, 35), -1)
        if bridge:
            cv2.line(board, (540, 270), (592, 270), (235, 238, 244), 14, cv2.LINE_AA)
            cv2.circle(board, (566, 270), 11, (245, 248, 252), -1)

        if not shift_jumper:
            cv2.line(board, (190, 420), (420, 420), (25, 195, 255), 11, cv2.LINE_AA)
            cv2.circle(board, (190, 420), 7, (30, 30, 30), -1)
            cv2.circle(board, (420, 420), 7, (30, 30, 30), -1)
        else:
            cv2.line(board, (240, 456), (470, 456), (25, 195, 255), 11, cv2.LINE_AA)
            cv2.circle(board, (240, 456), 7, (30, 30, 30), -1)
            cv2.circle(board, (470, 456), 7, (30, 30, 30), -1)

        for gx in range(70, width - 60, 40):
            for gy in range(70, height - 60, 40):
                if rng.random() < 0.16:
                    cv2.circle(board, (gx, gy), 3, (56, 124, 60), -1)

        return board

    golden = _draw_base(include_r1=True, bridge=False, shift_jumper=False)
    test_clean = _draw_base(include_r1=False, bridge=True, shift_jumper=True)

    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    dst = np.float32([[18, 10], [width - 12, 22], [width - 24, height - 10], [8, height - 20]])
    M = cv2.getPerspectiveTransform(src, dst)
    test_warped = cv2.warpPerspective(test_clean, M, (width, height), borderValue=(28, 30, 34))
    test_warped = np.clip(test_warped.astype(np.float32) * 1.05 + 6, 0, 255).astype(np.uint8)
    return golden, test_warped
