#!/usr/bin/env python3
"""
Eclipse timelapse pipeline: turn a folder of handheld/telescope eclipse
photos into a centered, consistently-scaled timelapse and a progression
composite. Originally built for a Vaonis Hestia telescope + Samsung Galaxy
RAW camera app, but nothing else in here is hardcoded to that gear.

Run from the directory containing your shoot -- everything is relative to
the current working directory:

    my-eclipse/
      raw/            <- put your JPEGs here (DNGs alongside are ignored)
      centers.json    <- created by `centers`, cached sun-center detections
      work/           <- created by `process`, intermediate + aligned frames
      output/         <- created by `timelapse`/`composite`, final results

Pipeline stages (run in order; each is idempotent/cacheable, so you can
tweak one stage and re-run just that one):

    centers    -> detect the sun's center/radius in every frame. Bounding-
                  box measurement is trusted directly when it agrees with a
                  smooth time-interpolated radius curve (handles focus/zoom
                  drift across a long session); Hough-circle detection is
                  used only to rescue the frames where it doesn't (thin
                  crescents). Frames needing that rescue, a different zoom
                  level, or looking otherwise unreliable are flagged, not
                  silently forced in.
    process    -> rotate 180deg (telescope optical inversion), correct
                  color cast, scale-normalize every kept frame to the same
                  apparent disc size (never upscales), crop tightly around
                  the centered disc, and drop any frame that didn't survive
                  the `centers` quality bar or shows an isolated exposure
                  flash. Writes two aligned sets:
                    work/aligned_color/      (dimming preserved)
                    work/aligned_normalized/ (exposure flattened)
    timelapse  -> encode both aligned sets to mp4 via ffmpeg. Paced by real
                  capture timestamps: shots near the deepest-eclipse frame
                  (found from actual disc coverage, not radius) get held
                  longer, tapering off with elapsed real time.
    composite  -> one image: several phases of the eclipse laid out along
                  an arc on a black background.

Usage:
    eclipse-timelapse all
    eclipse-timelapse centers
    eclipse-timelapse process
    eclipse-timelapse timelapse --fps 5 --slowmo-peak 6 --slowmo-sigma 90
    eclipse-timelapse composite --n 11

Requires ffmpeg on PATH for the `timelapse` stage (e.g. `brew install
ffmpeg`).
"""
import argparse
import datetime as dt
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import piexif
from PIL import Image, ImageOps
from tqdm import tqdm

ROOT = Path.cwd()
RAW_DIR = ROOT / "raw"
WORK_DIR = ROOT / "work"
OUT_DIR = ROOT / "output"
CENTERS_FILE = ROOT / "centers.json"

ROTATED_DIR = WORK_DIR / "rotated"
ALIGNED_COLOR_DIR = WORK_DIR / "aligned_color"
ALIGNED_NORM_DIR = WORK_DIR / "aligned_normalized"

# Fraction-of-frame bounds for what counts as a plausible sun-disc radius.
MIN_RADIUS_FRAC = 0.03
MAX_RADIUS_FRAC = 0.6
# Below this bright-pixel fraction, treat the frame as "no visible disc"
# (totality) and require a manual center.
MIN_BRIGHT_FRAC = 0.0008


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------

def list_frames():
    """All JPEGs in raw/, sorted by EXIF capture time (fallback: mtime)."""
    paths = sorted(RAW_DIR.glob("*.jpg")) + sorted(RAW_DIR.glob("*.jpeg")) + \
        sorted(RAW_DIR.glob("*.JPG")) + sorted(RAW_DIR.glob("*.JPEG"))
    paths = sorted(set(paths))
    if not paths:
        sys.exit(f"No JPEGs found in {RAW_DIR}. Put your source photos there first.")

    def timestamp(p: Path):
        try:
            exif = piexif.load(str(p))
            dt = exif["Exif"].get(piexif.ExifIFD.DateTimeOriginal)
            if dt:
                return dt.decode() if isinstance(dt, bytes) else dt
        except Exception:
            pass
        return f"9999:99:99 {p.stat().st_mtime}"  # push unreadable EXIF to the end, stable by mtime

    return sorted(paths, key=timestamp)


def determine_canonical_size(frames):
    """(w, h) most JPEGs share, AFTER applying real EXIF orientation.

    cv2.imread ignores EXIF orientation entirely, so if your source photos
    carry an orientation tag (very common -- e.g. a phone shot in a
    portrait clamp/adapter, sensor stores landscape-numbered pixels with a
    tag saying "rotate 90 to display correctly"), skipping this step will
    silently process everything in the wrong (often stretched-looking once
    resized) shape. PIL's ImageOps.exif_transpose applies the real
    per-file orientation tag before we measure size, so canonical is
    computed on the correctly-oriented dimensions. Frames at a different
    native resolution than the majority (e.g. one high-res capture mixed
    into a batch of normal ones) are resampled to match -- raw pixel
    coordinates/radii aren't comparable across differing resolutions, and
    ffmpeg needs one uniform size anyway."""
    sizes = Counter(ImageOps.exif_transpose(Image.open(p)).size for p in frames)
    canonical, count = sizes.most_common(1)[0]
    if len(sizes) > 1:
        print(f"Frame resolutions found: {dict(sizes)} -> normalizing all to {canonical} "
              f"({count}/{len(frames)} frames already match)")
    return canonical


def load_frame(path, canonical_wh):
    """Read with EXIF orientation applied (see determine_canonical_size),
    rotate 180deg more for the telescope's optical inversion, and resize to
    the canonical resolution (a no-op if the frame is already that size).
    Downscales with INTER_AREA (no quality cost); would upscale with
    INTER_CUBIC if a frame were smaller than canonical, though in practice
    canonical is picked as the majority size so that shouldn't happen."""
    pil_img = ImageOps.exif_transpose(Image.open(path))
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    img = cv2.rotate(img, cv2.ROTATE_180)
    h, w = img.shape[:2]
    cw, ch = canonical_wh
    if (w, h) != (cw, ch):
        interp = cv2.INTER_AREA if w >= cw else cv2.INTER_CUBIC
        img = cv2.resize(img, (cw, ch), interpolation=interp)
    return img


def frame_datetime(path):
    """Real capture time as a datetime (fallback: file mtime). Used to pace
    the timelapse by actual elapsed time rather than shot index."""
    try:
        exif = piexif.load(str(path))
        raw = exif["Exif"].get(piexif.ExifIFD.DateTimeOriginal)
        if raw:
            s = raw.decode() if isinstance(raw, bytes) else raw
            return dt.datetime.strptime(s, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return dt.datetime.fromtimestamp(path.stat().st_mtime)


def compute_eclipse_depth(raw_path, c, canonical_wh):
    """0..1: how much of the sun's disc is dark (moon-covered) in this
    frame. NOT the same as disc radius -- radius is apparent sun *size*
    (zoom-dependent), depth is how deep into the crescent we are. Totality/
    manual frames (no radius) count as maximal depth (1.0)."""
    cx, cy, r = c["cx"], c["cy"], c["r"]
    if not r:
        return 1.0
    # cx/cy/r were measured on the canonical-resolution image (see
    # load_frame) -- must load the same way here or coordinates won't line
    # up for the few frames whose original resolution differs.
    img = load_frame(raw_path, canonical_wh)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    s = min(1.0, 900 / max(h, w))  # downscale for speed; ratio is scale-invariant
    if s < 1.0:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cx, cy, r = cx * s, cy * s, r * s
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r * 1.03) ** 2
    disc_area = int(disc.sum())
    if disc_area == 0:
        return 1.0
    bright_frac = np.count_nonzero(bright[disc]) / disc_area
    return float(np.clip(1.0 - bright_frac, 0.0, 1.0))


def load_centers():
    if CENTERS_FILE.exists():
        return json.loads(CENTERS_FILE.read_text())
    return {}


def save_centers(centers):
    CENTERS_FILE.write_text(json.dumps(centers, indent=2))


# --------------------------------------------------------------------------
# Sun / corona detection
# --------------------------------------------------------------------------

def fit_circle_kasa(points):
    """Algebraic least-squares circle fit (Kasa method).

    NOTE: unused by detect_disc anymore -- kept only because it's harmless
    and documents the approach that turned out to be unreliable (see
    hough_disc below): on a thin crescent the visible arc is short and
    shallow, and Kasa's least-squares extrapolation is numerically unstable
    on short/shallow arcs -- tiny pixel noise swings the fitted radius by
    2-4x and throws the center off-frame. A voting method (Hough) degrades
    far more gracefully on partial arcs.
    """
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return cx, cy, r


def bright_frac_of(gray):
    """Fraction of the frame that's a bright blob (Otsu). Near-zero -> no
    disc/corona visible at all (e.g. totality with a very faint corona)."""
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.count_nonzero(mask)) / mask.size


def hough_disc(gray, min_r, max_r, param2=25):
    """Hough circle transform constrained to a radius range. Robust to
    partial/thin-crescent arcs because it's a voting search over the given
    range rather than an unconstrained least-squares extrapolation.

    Still needs a *tight, accurate* radius range to be reliable: bright
    frames often have a soft glow/bloom halo around the sharp true limb,
    and if the search range is wide the halo's rounder (often more
    complete) edge can out-vote the true, thinner crescent arc. See
    bbox_disc + build_radius_curve for how the range is derived."""
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(gray.shape) // 2,
        param1=60, param2=param2, minRadius=int(min_r), maxRadius=int(max_r),
    )
    if circles is None:
        return None
    x, y, r = circles[0][0]  # highest-vote candidate first
    return float(x), float(y), float(r)


def bbox_disc(gray):
    """Direct geometric radius/center estimate from the bounding box of the
    largest bright connected blob -- no circle-fitting ambiguity, so it's
    immune to the halo-vs-limb confusion hough_disc can hit. Accurate for
    full/near-full or moderately-eclipsed discs (the visible arc's width
    IS the true diameter); UNDERESTIMATES for thin crescents (the moon's
    bite reduces the visible horizontal extent below the true diameter).
    Never overestimates, so it's safe to use as a lower bound / calibration
    anchor even when we don't yet know how eclipsed a given frame is.

    Returns dict(cx, cy, r, clipped) or None. `clipped` True means the
    blob touches the frame edge, so this estimate isn't trustworthy even
    as a lower bound (could be clipped much smaller than the true size)."""
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    H, W = gray.shape
    # Bottom-edge clipping does NOT invalidate this formula -- cx, cy, and r
    # are derived purely from the left/top/right edges (cy = top + r,
    # r = width/2), so a disc clipped only at the bottom is still a fully
    # trustworthy measurement. Only left/top/right clipping actually
    # corrupts cx/cy/r.
    clipped = x <= 2 or y <= 2 or (x + w) >= W - 2
    r = w / 2.0
    return {"cx": x + w / 2.0, "cy": y + r, "r": r, "clipped": clipped}


def build_radius_curve(frames, bboxes):
    """Smooth expected-true-radius-over-time curve, to use as a per-frame
    Hough prior. Handles continuous zoom/focus drift across a long session
    (a fixed setup can still drift noticeably over 30+ minutes) by
    interpolating between only the *reliable* bbox measurements (unclipped,
    and not a likely thin-crescent underestimate relative to their
    time-neighbors), rather than assuming one global constant target
    radius.
    """
    times = np.array([frame_datetime(p).timestamp() for p in frames])
    order = np.argsort(times)
    names = [frames[i].name for i in order]
    times = times[order]
    raw_r = np.array([bboxes[n]["r"] if bboxes.get(n) and not bboxes[n]["clipped"] else np.nan for n in names])

    # Rolling-median outlier check (window of 7 neighbors in time) to drop
    # likely thin-crescent underestimates before interpolating.
    confident = np.zeros(len(names), dtype=bool)
    half = 3
    for i in range(len(names)):
        if np.isnan(raw_r[i]):
            continue
        lo, hi = max(0, i - half), min(len(names), i + half + 1)
        window = raw_r[lo:hi]
        window = window[~np.isnan(window)]
        if len(window) < 2:
            confident[i] = True
            continue
        local_med = np.median(window)
        confident[i] = raw_r[i] >= 0.85 * local_med

    confident_names = {names[i] for i in range(len(names)) if confident[i]}

    if not confident.any():
        return {n: None for n in names}, confident_names

    t_conf, r_conf = times[confident], raw_r[confident]
    interp_r = np.interp(times, t_conf, r_conf)  # clamps at the ends
    print(f"Radius curve built from {confident.sum()}/{len(names)} reliable frames "
          f"(range {r_conf.min():.0f}-{r_conf.max():.0f}px)")

    # NOTE: deliberately no "genuinely different zoom" exclusion here based
    # on raw bbox alone -- a very thin crescent near peak eclipse can
    # legitimately dip the bbox measurement just as far below the local
    # trend as an actual zoom-out would. See find_zoom_outliers, which
    # checks this properly using the final radius instead, after every
    # frame gets a fair shot at accurate detection.
    return dict(zip(names, interp_r)), confident_names


def find_zoom_outliers(frames, canonical, threshold=0.6):
    """Genuinely-different-zoom check, using FRESH raw bbox measurements
    (not centers.json's final r) -- deliberately decoupled from whatever
    the centering pass (bbox-direct or Hough-rescue) produced, since that
    pass has its own failure modes (e.g. a Hough rescue can "correct" a
    genuinely-different-zoom frame to a plausible-looking but wrong
    in-between value, which would then look consistent enough to dodge an
    outlier check based on the final radius). Raw bbox is a simple, direct
    geometric measurement immune to that.

    A real zoom change should show up as a sustained shift over several
    consecutive frames, not a single dip, so this also requires at least
    one same-direction neighbor within the window to flag a frame -- a lone
    thin-crescent frame whose bbox undershoots the local trend is left
    alone rather than silently dropped from the timelapse."""
    times = np.array([frame_datetime(p).timestamp() for p in frames])
    order = np.argsort(times)
    ordered = [frames[i] for i in order]
    names = [p.name for p in ordered]
    times = times[order]

    r = np.full(len(names), np.nan)
    for i, p in enumerate(ordered):
        gray = cv2.cvtColor(load_frame(p, canonical), cv2.COLOR_BGR2GRAY)
        if bright_frac_of(gray) < MIN_BRIGHT_FRAC:
            continue
        b = bbox_disc(gray)
        if b and not b["clipped"]:
            r[i] = b["r"]

    # Wider window than build_radius_curve's "confident" check (half=3) --
    # needed because a short (2-frame) anomaly sitting right at the start
    # or end of the sequence can otherwise dominate its own small window
    # (only 1-2 same-anomaly neighbors plus a clipped/NaN slot) and look
    # "self-consistent" even though it's clearly off from the main
    # sequence a bit further out.
    low = np.zeros(len(names), dtype=bool)
    half = 6
    for i in range(len(names)):
        if np.isnan(r[i]):
            continue
        lo, hi = max(0, i - half), min(len(names), i + half + 1)
        window = r[lo:hi]
        window = window[~np.isnan(window)]
        local_med = np.median(window) if len(window) else np.nan
        low[i] = not np.isnan(local_med) and r[i] < threshold * local_med

    outliers = set()
    for i in range(len(names)):
        if not low[i]:
            continue
        lo, hi = max(0, i - 2), min(len(names), i + 3)
        if low[lo:i].any() or low[i + 1:hi].any():  # not an isolated single dip
            outliers.add(names[i])

    if outliers:
        print(f"Different zoom level confirmed on {len(outliers)} frame(s) via raw bbox, "
              f"excluding from timelapse: {sorted(outliers)}")
    return outliers


def find_flash_frames(frames, centers, canonical, ratio=1.3):
    """Frames with an isolated exposure/gain spike -- brightness jumps well
    above the local trend for a single frame, then drops back, which reads
    as a "flash" in playback. Distinct from the natural, smooth dimming
    through an eclipse (which this deliberately doesn't flag): compares
    each frame's mean disc luminance to a local window's MEDIAN, which
    tracks a smoothly-declining trend just fine while still being robust
    to the spike frame itself. A blown-highlight frame can't be fixed by
    post-hoc brightness scaling (there's no detail left to recover in a
    clipped region), so these are excluded rather than corrected."""
    ordered = sorted(frames, key=frame_datetime)
    names = [p.name for p in ordered]
    L = np.full(len(names), np.nan)
    for i, p in enumerate(ordered):
        c = centers.get(p.name)
        if c is None or c["r"] is None:
            continue
        img = load_frame(p, canonical)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = disc_mask(gray, c["cx"], c["cy"], c["r"])
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        L[i] = float(np.mean(lab[..., 0][mask]))

    flashes = set()
    half = 4
    for i in range(len(names)):
        if np.isnan(L[i]):
            continue
        lo, hi = max(0, i - half), min(len(names), i + half + 1)
        window = np.concatenate([L[lo:i], L[i + 1:hi]])
        window = window[~np.isnan(window)]
        if len(window) < 2:
            continue
        local_med = np.median(window)
        if local_med > 0 and L[i] > ratio * local_med:
            flashes.add(names[i])

    if flashes:
        print(f"Exposure flash detected on {len(flashes)} frame(s), excluding from timelapse: "
              f"{sorted(flashes)}")
    return flashes


def manual_pick_center(img_bgr, title):
    """One-click center picker. Opens a matplotlib window; click the sun/corona center."""
    import matplotlib.pyplot as plt
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rgb)
    ax.set_title(f"Click the sun/corona center — {title}")
    pts = fig.ginput(1, timeout=0)
    plt.close(fig)
    if not pts:
        sys.exit("No point clicked — aborting so nothing gets a bogus center.")
    return pts[0]


def stage_centers(force=False):
    frames = list_frames()
    canonical = determine_canonical_size(frames)
    centers = load_centers() if not force else {}
    to_detect = [p for p in frames if p.name not in centers]
    if not to_detect:
        print(f"centers.json already has all {len(frames)} frames (use --force to re-detect).")
        return

    # Pass 1: cheap, unambiguous geometric estimate per frame (bounding box
    # of the bright blob) -- never confused by glow/bloom halos the way
    # unconstrained Hough is, but underestimates on thin crescents.
    bboxes = {}
    for p in tqdm(to_detect, desc="pass 1: bounding-box estimate"):
        gray = cv2.cvtColor(load_frame(p, canonical), cv2.COLOR_BGR2GRAY)
        if bright_frac_of(gray) < MIN_BRIGHT_FRAC:
            continue
        b = bbox_disc(gray)
        if b:
            bboxes[p.name] = b

    # Interpolate a smooth true-radius-over-time curve from the reliable
    # (unclipped, non-underestimated) subset of those bboxes -- this is
    # the per-frame Hough prior, and tracks real zoom/focus drift over the
    # session instead of assuming one constant target. `confident` marks
    # which frames' bbox already agrees with that trend.
    radius_curve, confident = build_radius_curve(to_detect, bboxes)

    # Pass 2: for a "confident" frame, the direct bbox measurement IS the
    # result -- proven more accurate than Hough in practice (Hough's Canny
    # edge detection sometimes locks onto a soft glow/bloom halo around the
    # bright limb instead of the sharp true edge bbox measures directly).
    # Hough is now used ONLY as a rescue for the frames bbox flagged
    # unreliable (thin crescents, underestimated) or missing, using the
    # curve as a tight prior.
    unresolved = []
    for p in tqdm(to_detect, desc="pass 2: bbox direct, or Hough-rescue thin crescents"):
        name = p.name
        result = None
        quality = "direct"
        if name in bboxes and not bboxes[name]["clipped"] and name in confident:
            b = bboxes[name]
            result = (b["cx"], b["cy"], b["r"])
        else:
            quality = "rescued"  # needed Hough or a lower-confidence fallback -- flagged so a
                                  # stricter run can drop these "too much rework" frames outright
            t = radius_curve.get(name)
            gray = cv2.cvtColor(load_frame(p, canonical), cv2.COLOR_BGR2GRAY)
            if t:
                result = hough_disc(gray, t * 0.85, t * 1.25, param2=20)
                if result is None:
                    result = hough_disc(gray, t * 0.7, t * 1.4, param2=15)  # wider fallback
            if result is None and name in bboxes and not bboxes[name]["clipped"]:
                b = bboxes[name]
                result = (b["cx"], b["cy"], b["r"])  # last resort: underestimated but not nothing
        if result is None:
            unresolved.append(p)
            continue
        cx, cy, r = result
        centers[name] = {"cx": cx, "cy": cy, "r": r, "source": "auto", "quality": quality}

    save_centers(centers)
    print(f"Auto-detected {len(frames) - len(unresolved)} frames. "
          f"{len(unresolved)} need a manual click (likely totality).")

    if unresolved:
        print("Opening manual picker for the remaining frames...")
        for p in unresolved:
            img = load_frame(p, canonical)
            cx, cy = manual_pick_center(img, p.name)
            centers[p.name] = {"cx": cx, "cy": cy, "r": None, "source": "manual", "quality": "rescued"}
            save_centers(centers)  # save after every click so a crash doesn't lose progress

    # Check for genuinely different zoom levels using fresh raw bbox (see
    # find_zoom_outliers docstring for why centers.json's final r isn't
    # used here).
    outliers = find_zoom_outliers(frames, canonical)
    for name in centers:
        centers[name]["excluded_zoom_outlier"] = name in outliers
    save_centers(centers)

    print(f"centers.json written with {len(centers)} entries.")


# --------------------------------------------------------------------------
# Color correction
# --------------------------------------------------------------------------

def disc_mask(gray, cx, cy, r):
    mask = np.zeros(gray.shape, dtype=bool)
    if r is None or r <= 0:
        # totality frame: fall back to top 1% brightest pixels (corona)
        thresh = np.percentile(gray, 99)
        mask[:] = gray >= thresh
        return mask
    yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
    mask[:] = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return mask


def color_cast_gains(img_bgr, mask):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if not mask.any():
        mask = np.ones(mask.shape, dtype=bool)
    return float(np.median(lab[..., 1][mask])), float(np.median(lab[..., 2][mask]))


def apply_color_correction(img_bgr, mask, ref_a, ref_b):
    """Shift chrominance (a/b in LAB) to match a reference frame; leaves
    luminance (L) untouched, so brightness/dimming is preserved.

    The shift is weighted by each pixel's own luminance fraction (L/255)
    rather than applied uniformly across the whole frame -- otherwise a
    near-black background pixel (L~0) still picks up a visible color tint
    from the same a/b offset that correctly recolors the bright disc,
    since LAB a/b encode chrominance independent of how dark the pixel is."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_med, b_med = color_cast_gains(img_bgr, mask)
    weight = lab[..., 0] / 255.0
    lab[..., 1] = np.clip(lab[..., 1] + (ref_a - a_med) * weight, 0, 255)
    lab[..., 2] = np.clip(lab[..., 2] + (ref_b - b_med) * weight, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def apply_exposure_normalization(img_bgr, mask, ref_p99):
    """Additionally rescale L so the disc/corona's 99th-percentile
    brightness matches a reference frame -> flattens the eclipse dimming."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    vals = lab[..., 0][mask] if mask.any() else lab[..., 0].ravel()
    cur_p99 = max(np.percentile(vals, 99), 1e-3)
    scale = ref_p99 / cur_p99
    lab[..., 0] = np.clip(lab[..., 0] * scale, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------

def align_to_center(img_bgr, cx, cy, scale=1.0):
    """Rescale the disc to a reference radius (around (cx,cy), so it stays
    put), then translate that point to the frame center. Corrects for any
    focus/zoom drift over the session in addition to re-centering."""
    h, w = img_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), angle=0, scale=scale)
    M[0, 2] += w / 2 - cx
    M[1, 2] += h / 2 - cy
    return cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# --------------------------------------------------------------------------
# Main processing stage
# --------------------------------------------------------------------------

def is_excluded(c):
    """Minimal/high-quality curation: keep only frames that were a
    confident direct measurement (see stage_centers's "quality" field) --
    drop anything that needed Hough-rescue, a manual circle-fit, a
    different-zoom outlier, or an exposure flash. Deliberately strict:
    fewer, cleaner frames rather than trying to salvage every hard one.
    Shared between stage_process (what actually gets written/encoded) and
    compute_frame_durations (so slo-mo pacing is only ever anchored on a
    frame that's actually in the video)."""
    return (c.get("excluded_zoom_outlier")
            or c.get("excluded_flash")
            or c["source"] != "auto"
            or c.get("quality") != "direct")


def stage_process(force=False):
    frames = list_frames()
    canonical = determine_canonical_size(frames)
    centers = load_centers()
    missing = [p.name for p in frames if p.name not in centers]
    if missing:
        sys.exit(f"{len(missing)} frames have no cached center. Run `centers` first.")

    ROTATED_DIR.mkdir(parents=True, exist_ok=True)
    ALIGNED_COLOR_DIR.mkdir(parents=True, exist_ok=True)
    ALIGNED_NORM_DIR.mkdir(parents=True, exist_ok=True)

    # Flash detection needs pixel data, so it runs against the candidates
    # that already passed the cheap centers.json-only checks, then the
    # result is folded back into centers.json (excluded_flash) so
    # is_excluded's final verdict -- and compute_frame_durations's slo-mo
    # anchor -- both see it too.
    candidates = [p for p in frames if not is_excluded(centers[p.name])]
    flashes = find_flash_frames(candidates, centers, canonical)
    for name in centers:
        centers[name]["excluded_flash"] = name in flashes
    save_centers(centers)

    kept = [p for p in frames if not is_excluded(centers[p.name])]
    kept_names = {p.name for p in kept}
    skipped = [p.name for p in frames if p.name not in kept_names]
    if skipped:
        print(f"Skipping {len(skipped)} frame(s) not kept in this minimal, high-quality-only "
              f"cut ({len(kept)}/{len(frames)} kept): {skipped}")

    # Remove stale output from any frame that isn't (or is no longer) kept
    # -- e.g. re-running centers/process after an exclusion decision changes
    # must not leave old files from a previous run's different decision
    # sitting in the output dirs, or they'd silently end up in the video.
    for d in (ROTATED_DIR, ALIGNED_COLOR_DIR, ALIGNED_NORM_DIR):
        if not d.exists():
            continue
        for f in list(d.glob("*.jpg")) + list(d.glob("*.jpeg")):
            if f.name not in kept_names:
                f.unlink()

    if not kept:
        sys.exit("No frames passed the minimal/high-quality cut -- nothing to process.")

    # Reference frame for color/exposure matching: the largest-radius kept
    # frame (most of the sun visible = least likely to be cloud-dimmed or
    # otherwise atypical).
    ref_name = max(kept_names, key=lambda n: centers[n]["r"])
    ref_path = RAW_DIR / ref_name
    ref_img = load_frame(ref_path, canonical)
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    c = centers[ref_name]
    ref_mask = disc_mask(ref_gray, c["cx"], c["cy"], c["r"])
    ref_a, ref_b = color_cast_gains(ref_img, ref_mask)
    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_p99 = float(np.percentile(ref_lab[..., 0][ref_mask], 99))
    print(f"Reference frame: {ref_name} (r={c['r']:.0f}px)")

    # Target disc size for scale-normalization: the SMALLEST radius among
    # kept frames, so every other frame gets shrunk to match rather than
    # upscaled (upscaling would introduce interpolation blur/pixelation;
    # shrinking doesn't).
    kept_radii = [centers[n]["r"] for n in kept_names]
    target_r = float(min(kept_radii))
    print(f"Target disc radius for scale normalization: {target_r:.0f}px "
          f"(range across kept frames: {min(kept_radii):.0f}-{max(kept_radii):.0f}px)")

    # Crop tightly around the (now-centered) disc instead of keeping the
    # full mostly-black canonical frame -- otherwise the sun ends up a
    # small part of a huge frame, which reads as "pixelated" even at high
    # nominal resolution (the subject itself has little pixel real
    # estate). 2.4x the target radius leaves comfortable margin for
    # corona-ish glow without cropping into it.
    cw, ch = canonical
    crop_half = min(int(target_r * 2.4), cw // 2, ch // 2)
    crop_size = crop_half * 2
    cx0, cy0 = cw // 2 - crop_half, ch // 2 - crop_half
    print(f"Cropping output to {crop_size}x{crop_size}px around the centered disc "
          f"(from {cw}x{ch})")

    for p in tqdm(kept, desc="rotate + color + scale + align"):
        name = p.name
        out_color = ALIGNED_COLOR_DIR / name
        out_norm = ALIGNED_NORM_DIR / name
        if out_color.exists() and out_norm.exists() and not force:
            continue

        img = load_frame(p, canonical)
        cv2.imwrite(str(ROTATED_DIR / name), img)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c = centers[name]
        mask = disc_mask(gray, c["cx"], c["cy"], c["r"])
        # No reliable radius on manual/totality frames -> leave size as-is.
        scale = target_r / c["r"] if c["r"] else 1.0

        color_corrected = apply_color_correction(img, mask, ref_a, ref_b)
        normalized = apply_exposure_normalization(color_corrected, mask, ref_p99)

        aligned_color = align_to_center(color_corrected, c["cx"], c["cy"], scale)
        aligned_norm = align_to_center(normalized, c["cx"], c["cy"], scale)

        aligned_color = aligned_color[cy0:cy0 + crop_size, cx0:cx0 + crop_size]
        aligned_norm = aligned_norm[cy0:cy0 + crop_size, cx0:cx0 + crop_size]

        cv2.imwrite(str(out_color), aligned_color, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out_norm), aligned_norm, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"Done. See {ALIGNED_COLOR_DIR} and {ALIGNED_NORM_DIR}")


# --------------------------------------------------------------------------
# Timelapse encode
# --------------------------------------------------------------------------

def compute_frame_durations(fps, slowmo_peak, slowmo_sigma, no_slowmo):
    """Per-filename display duration in seconds: a constant base (1/fps)
    times a slo-mo multiplier that peaks at the frame with the deepest
    eclipse coverage and tapers off with a Gaussian in real elapsed time
    (not shot index -- shots aren't evenly spaced). Real timestamp *gaps*
    between shots are deliberately NOT used as duration directly: a
    session can easily have gaps from a couple seconds to several minutes,
    and playing those back 1:1 would make most of the video a slideshow
    with a few multi-minute freezes. Using elapsed-time-from-peak only for
    the smooth falloff shape avoids that while still keying "how close to
    the critical moment was this, in wall-clock terms" off the real
    timestamps.
    """
    frames = list_frames()
    canonical = determine_canonical_size(frames)
    centers = load_centers()
    timestamps = {p.name: frame_datetime(p) for p in frames}
    base = 1.0 / fps

    if no_slowmo:
        return {p.name: base for p in frames}, None

    depths = {}
    for p in tqdm(frames, desc="scoring eclipse depth per frame"):
        c = centers.get(p.name)
        if c is not None and not is_excluded(c):  # only anchor on a frame actually in the video
            depths[p.name] = compute_eclipse_depth(p, c, canonical)

    if not depths:
        print("No centers available to find the eclipse peak -- falling back to constant speed.")
        return {p.name: base for p in frames}, None

    peak_name = max(depths, key=lambda n: depths[n])
    t_peak = timestamps[peak_name]
    print(f"Critical-period anchor: {peak_name} at {t_peak} (coverage depth={depths[peak_name]:.3f})")

    durations = {}
    for p in frames:
        dt_s = (timestamps[p.name] - t_peak).total_seconds()
        multiplier = 1.0 + (slowmo_peak - 1.0) * math.exp(-(dt_s ** 2) / (2 * slowmo_sigma ** 2))
        durations[p.name] = base * multiplier
    return durations, peak_name


def stage_timelapse(fps=24, slowmo_peak=6.0, slowmo_sigma=90.0, no_slowmo=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        sys.exit("ffmpeg not found. Install it with: brew install ffmpeg")

    durations, peak_name = compute_frame_durations(fps, slowmo_peak, slowmo_sigma, no_slowmo)
    ordered_names = [p.name for p in list_frames()]

    for src_dir, out_name in [
        (ALIGNED_COLOR_DIR, "timelapse_color_preserved.mp4"),
        (ALIGNED_NORM_DIR, "timelapse_normalized.mp4"),
    ]:
        present = {f.name for f in src_dir.glob("*.jpg")} | {f.name for f in src_dir.glob("*.jpeg")}
        # Chronological order (from list_frames/EXIF), not alphabetical globbing.
        names = [n for n in ordered_names if n in present]
        if not names:
            print(f"Skipping {out_name}: no frames in {src_dir}")
            continue

        list_file = src_dir / "_frames.txt"
        lines = []
        for n in names:
            f = (src_dir / n).resolve()
            lines.append(f"file '{f}'")
            lines.append(f"duration {durations[n]:.4f}")
        # ffmpeg concat quirk: the last file's `duration` line is ignored
        # unless the file is repeated once more after it.
        lines.append(f"file '{(src_dir / names[-1]).resolve()}'")
        list_file.write_text("\n".join(lines))

        total_s = sum(durations[n] for n in names)
        peak_note = f", slo-mo peak at {peak_name}" if peak_name else ""
        print(f"{out_name}: {len(names)} frames, ~{total_s:.1f}s output{peak_note}")

        out_path = OUT_DIR / out_name
        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-fps_mode", "cfr", "-r", str(fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        print(f"Wrote {out_path}")


# --------------------------------------------------------------------------
# Composite: single-image progression arc
# --------------------------------------------------------------------------

def stage_composite(n=11, thumb=480, out_name="eclipse_composite.jpg"):
    """One image: n evenly-time-spaced phases of the eclipse laid out along
    an arc on a black background -- the classic "eclipse sequence"
    composite shot. Reuses the already-processed, cropped, circular,
    black-background frames from work/aligned_color/ directly (no need to
    reprocess), which is also why overlapping thumbnails composite cleanly
    with a simple max-blend: everything outside each disc is already pure
    black there, so overlap never shows a hard square edge.

    The arc shape (rise then descent) is an aesthetic choice, not a
    plotted sky path -- if you have real altitude/azimuth data for your
    session, this is the place to swap in a physically accurate curve."""
    frames = list_frames()
    by_name = {p.name: p for p in frames}
    available = sorted((f.name for f in ALIGNED_COLOR_DIR.glob("*.jpg")),
                        key=lambda n: frame_datetime(by_name[n]))
    if not available:
        sys.exit(f"No frames in {ALIGNED_COLOR_DIR} -- run `process` first.")

    # Pick n frames evenly spaced across the real capture time range (not
    # evenly spaced by index -- shots aren't evenly spaced in time).
    times = np.array([frame_datetime(by_name[name]).timestamp() for name in available])
    n = min(n, len(available))
    targets = np.linspace(times[0], times[-1], n)
    chosen, used = [], set()
    for t in targets:
        order = np.argsort(np.abs(times - t))
        for idx in order:
            if idx not in used:
                used.add(idx)
                chosen.append(available[idx])
                break

    # Canvas sized to fit n thumbnails along the arc without overlap.
    margin = int(thumb * 0.15)
    width = n * (thumb + margin) + margin
    arc_drop = int(thumb * 0.6)   # net descent left->right
    arc_bulge = int(thumb * 1.0)  # bow shape, apex-up, on top of the descent
    height = thumb + arc_drop + arc_bulge + margin * 2 + 80  # +80 for timestamp labels
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    print(f"Compositing {n} frames ({', '.join(chosen)}) onto a {width}x{height}px canvas")

    for i, name in enumerate(chosen):
        img = cv2.imread(str(ALIGNED_COLOR_DIR / name))
        img = cv2.resize(img, (thumb, thumb), interpolation=cv2.INTER_AREA)

        t = i / (n - 1) if n > 1 else 0.5
        cx = margin + thumb // 2 + int(t * (n - 1) * (thumb + margin))
        # +arc_bulge as a guaranteed floor: sin(pi*t) maxes at 1, so this
        # keeps cy >= margin + thumb//2 for every frame (avoids the top of
        # the arc clipping off the top of the canvas).
        cy = margin + thumb // 2 + arc_bulge + int(t * arc_drop - math.sin(math.pi * t) * arc_bulge)

        x0, y0 = cx - thumb // 2, cy - thumb // 2
        region = canvas[y0:y0 + thumb, x0:x0 + thumb]
        canvas[y0:y0 + thumb, x0:x0 + thumb] = np.maximum(region, img)

        label = frame_datetime(by_name[name]).strftime("%H:%M")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
        cv2.putText(canvas, label, (cx - tw // 2, y0 + thumb + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1, cv2.LINE_AA)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / out_name
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Wrote {out_path}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_centers = sub.add_parser("centers", help="detect/mark sun centers for every frame")
    p_centers.add_argument("--force", action="store_true", help="re-detect frames already in centers.json")

    p_process = sub.add_parser("process", help="rotate, color-correct, align")
    p_process.add_argument("--force", action="store_true")

    def add_timelapse_args(sp):
        sp.add_argument("--fps", type=int, default=24)
        sp.add_argument("--slowmo-peak", type=float, default=6.0,
                         help="max hold-time multiplier at the deepest-eclipse frame (default 6x)")
        sp.add_argument("--slowmo-sigma", type=float, default=90.0,
                         help="Gaussian falloff width in seconds of real elapsed time (default 90s)")
        sp.add_argument("--no-slowmo", action="store_true", help="constant speed, no timestamp-based pacing")

    p_tl = sub.add_parser("timelapse", help="encode mp4s with ffmpeg")
    add_timelapse_args(p_tl)

    p_comp = sub.add_parser("composite", help="single-image progression arc")
    p_comp.add_argument("--n", type=int, default=11, help="number of phases to show (default 11)")
    p_comp.add_argument("--thumb", type=int, default=480, help="thumbnail diameter in px (default 480)")

    p_all = sub.add_parser("all", help="run centers -> process -> timelapse -> composite")
    p_all.add_argument("--force", action="store_true")
    add_timelapse_args(p_all)
    p_all.add_argument("--composite-n", type=int, default=11, dest="composite_n")

    args = ap.parse_args()

    if args.cmd == "centers":
        stage_centers(force=args.force)
    elif args.cmd == "process":
        stage_process(force=args.force)
    elif args.cmd == "timelapse":
        stage_timelapse(fps=args.fps, slowmo_peak=args.slowmo_peak,
                         slowmo_sigma=args.slowmo_sigma, no_slowmo=args.no_slowmo)
    elif args.cmd == "composite":
        stage_composite(n=args.n, thumb=args.thumb)
    elif args.cmd == "all":
        stage_centers(force=args.force)
        stage_process(force=args.force)
        stage_timelapse(fps=args.fps, slowmo_peak=args.slowmo_peak,
                         slowmo_sigma=args.slowmo_sigma, no_slowmo=args.no_slowmo)
        stage_composite(n=args.composite_n)


if __name__ == "__main__":
    main()
