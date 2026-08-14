# eclipse-timelapse

Turn a folder of handheld/telescope eclipse photos into a centered,
consistently-scaled timelapse video and a progression composite image.

Built for photos shot through a [Vaonis Hestia](https://vaonis.com/hestia)
smart telescope with a phone's RAW camera app, but nothing in the pipeline
is hardcoded to that gear — it just needs JPEGs with EXIF timestamps.

<p align="center">
  <img src="docs/composite-example.jpg" alt="Example eclipse progression composite" width="800">
</p>

## What it does

- **Detects the sun's disc** in every frame — even thin crescents and
  frames with foreground obstructions (tree branches, etc.) — using a
  bounding-box measurement checked against a smooth time-interpolated
  radius curve, with Hough-circle detection only as a fallback for the
  frames that need it.
- **Corrects orientation**: applies real EXIF orientation (many phones
  store portrait shots as rotated landscape pixel data — `cv2` and most
  image libraries ignore this tag entirely) plus an additional 180°
  rotation to compensate for a telescope's optical inversion.
- **Homogenizes color** across frames (chrominance-matched to a reference
  frame) without tinting the black background, and without erasing the
  eclipse's natural dimming — that's a separate, optional step.
- **Centers and scale-normalizes** every kept frame to the same apparent
  disc size (shrink-only, so nothing gets upscaled/blurred), then crops
  tightly around the disc so the sun fills the frame instead of sitting
  small on a mostly-black canvas.
- **Curates aggressively**: frames that needed a shaky detection rescue,
  sit at a different zoom level than the rest of the session, or show an
  isolated exposure/gain flash are dropped rather than forced in. Fewer,
  cleaner frames beat a complete-but-flickery set.
- **Paces the timelapse by real capture timestamps**, with an optional
  slow-motion hold around the deepest part of the eclipse.
- **Builds a composite image**: several phases of the eclipse arranged
  along an arc on a black background, in one shot.

## Install

Requires [uv](https://docs.astral.sh/uv/) and
[ffmpeg](https://ffmpeg.org/) (`brew install ffmpeg` on macOS) on `PATH`
for the `timelapse` stage.

```bash
git clone https://github.com/MatthiasDurrieu/eclipse-timelapse.git
cd eclipse-timelapse
uv tool install .
```

This puts `eclipse-timelapse` on your `PATH`. Alternatively, run it
in-place without installing:

```bash
uv run eclipse-timelapse --help
```

## Usage

Everything operates on the **current working directory**, so `cd` into
your shoot's folder first:

```
my-eclipse/
  raw/     <- put your source JPEGs here (any DNGs alongside are ignored)
```

Then run the pipeline stages in order:

```bash
cd my-eclipse

eclipse-timelapse centers      # detect the sun in every frame -> centers.json
eclipse-timelapse process      # rotate, color-correct, scale, crop -> work/
eclipse-timelapse timelapse --fps 5    # encode mp4s -> output/
eclipse-timelapse composite --n 11     # progression-arc image -> output/

# or all at once:
eclipse-timelapse all --fps 5
```

Each stage is idempotent and cheap to re-run on its own — if you tweak how
you want frames curated, you don't need to redo detection to get a new
video.

### Output layout

```
my-eclipse/
  centers.json                       cached per-frame sun center/radius/quality
  work/
    rotated/                         intermediate, oriented + rotated frames
    aligned_color/                   final frames, color-corrected, dimming preserved
    aligned_normalized/              final frames, exposure also flattened
  output/
    timelapse_color_preserved.mp4
    timelapse_normalized.mp4
    eclipse_composite.jpg
```

### `centers` — sun detection

Some frames won't get a confident automatic detection (very thin crescents
during totality, heavy foreground obstruction). Those trigger a one-click
`matplotlib` picker window — click the sun/corona center once per frame.
Progress is saved after every click, so an interrupted run picks up where
it left off. Re-run with `--force` to redo detection for frames already in
`centers.json`.

### `process` — color, scale, crop

```
--force    reprocess frames whose output already exists
```

Frames that didn't get a confident direct detection, sit at a different
zoom level than the rest of the session, or show an isolated brightness
flash are excluded from the output entirely (see `is_excluded` in
`pipeline.py` if you want to loosen or tighten this).

### `timelapse` — encode

```
--fps FPS                 base playback speed (default 24; try 5-8 for a
                           slower, easier-to-follow progression)
--slowmo-peak MULTIPLIER  how much longer to hold frames near the deepest
                           part of the eclipse (default 6x)
--slowmo-sigma SECONDS    how wide that slow-motion window is, in real
                           elapsed seconds (default 90)
--no-slowmo                constant speed, no timestamp-based pacing
```

### `composite` — progression arc

```
--n N          number of phases to show (default 11)
--thumb PX     thumbnail diameter in pixels (default 480)
```

Picks `N` frames evenly spaced across the real capture time range (not
evenly spaced by shot index) and arranges them along an arc. The arc's
shape is an aesthetic choice, not a plotted sky path — if you have real
altitude/azimuth data for your session, `stage_composite` in
`pipeline.py` is where to swap in a physically accurate curve.

## Walkthrough with your own photos

A real session is rarely a clean, uniform set of shots — phone autofocus
hunts, someone bumps the telescope, a cloud drifts through, totality
leaves you with barely a corona. The pipeline is built to curate around
all of that rather than choke on it, but it helps to know what to expect
the first time you run it end to end.

1. **Collect your JPEGs into `raw/`.** Any capture app that writes EXIF
   `DateTimeOriginal` works — that timestamp is what everything else
   (ordering, pacing, reference-frame choice) is built on. Files without
   it still work but fall back to file mtime, so keep those in original
   order if you can.

2. **Run `eclipse-timelapse centers`.** Watch the printed summary:
   - `Frame resolutions found: {...} -> normalizing all to ...` means your
     session mixed resolutions (e.g. one accidental full-res shot in a
     batch of normal ones) — harmless, it's resampled automatically.
   - `Radius curve built from X/Y reliable frames` tells you how many
     frames gave a clean, trustworthy size measurement to anchor
     everything else on. If X is small relative to Y, expect more
     Hough-rescued (lower-quality) frames downstream.
   - Frames it can't resolve at all (typically totality, or a crescent
     thin enough that even Hough can't lock on) open a one-click picker —
     click the center once and it moves on. Progress saves after every
     click, so it's safe to stop partway (Ctrl-C) and resume later; it
     picks up where it left off.

3. **Run `eclipse-timelapse process`.** This is where curation happens —
   read the "Skipping N frame(s)..." line it prints. That's expected and
   deliberate (see `is_excluded` below), not a bug to chase.

4. **Run `timelapse` and `composite`**, look at the output, then iterate.
   Every stage is cheap to re-run, and `centers.json` is a plain,
   hand-editable JSON file — the fastest way to fix a single bad frame is
   often to edit its entry directly rather than rerun detection.

### Reading and overriding curation decisions

`centers.json` has one entry per frame:

```json
"IMG_0421.jpg": {
  "cx": 812.3, "cy": 640.1, "r": 210.4,
  "source": "auto", "quality": "direct",
  "excluded_zoom_outlier": false, "excluded_flash": false
}
```

`stage_process` keeps a frame only if `source == "auto"`, `quality ==
"direct"`, and neither exclusion flag is set (`is_excluded` in
`pipeline.py`). That's deliberately strict — a handful of clean frames
beat a complete set with a few shaky ones flickering through the video.
If a frame you know is good got excluded (e.g. you can see in
`work/rotated/` that the detection was actually fine), you can:

- **Force it back in**: edit its `quality` to `"direct"` (or clear the
  relevant `excluded_*` flag) and re-run `process --force`.
- **Fix a bad detection**: delete that frame's key from `centers.json`
  entirely and re-run `centers` — only the missing keys get re-detected
  (or re-opened in the manual picker), everything else is left alone.
- **Loosen curation globally**: if you'd rather keep more frames at the
  cost of some flicker, relax `is_excluded` in `pipeline.py` (e.g. allow
  `quality == "rescued"` frames through) — it's one function, not spread
  across the codebase.

### Troubleshooting

- **Manual picker keeps opening for frames that clearly have a visible
  crescent.** Usually means the bright blob is under `MIN_BRIGHT_FRAC` of
  the frame (very thin crescent, hazy sky, or heavy foreground
  obstruction) or the automatic threshold is picking up something other
  than the sun (e.g. a bright cloud edge). Check the frame in
  `work/rotated/`; if it's a threshold issue, `MIN_BRIGHT_FRAC` /
  `MIN_RADIUS_FRAC` / `MAX_RADIUS_FRAC` near the top of `pipeline.py` are
  the knobs to loosen.
- **A frame's disc is oddly cropped or off-center in the final output.**
  Check its `centers.json` entry — a `clipped` bounding box (blob touches
  the frame edge) can produce an unreliable `cx/cy/r`. Delete the key and
  re-detect, or hand-pick it via the manual picker (delete the key,
  re-run `centers`, then decline/skip past it isn't supported, so instead
  just click where you know the true center is).
- **Overall color looks tinted (green/magenta cast) across the whole
  video.** Color correction matches every frame's chrominance to one
  automatically-chosen reference frame (largest kept radius). If that
  particular frame happens to be atypical (haze, odd white balance),
  the whole batch inherits it. Find `ref_name` in the `process` output
  log and sanity-check that frame; if needed, force a better reference by
  temporarily nudging its `r` value up/down in `centers.json` so a
  different frame wins the "largest radius" pick.
- **Sun size jumps abruptly partway through the session.** That's what
  `find_zoom_outliers` is for — it looks for a *sustained* multi-frame
  shift (real zoom/focus change) versus a single-frame dip (likely just a
  thin crescent), and excludes the former. If it's flagging frames it
  shouldn't (or missing ones it should), the `threshold=0.6` and window
  size in `find_zoom_outliers` are the tuning points.
- **One or two frames flash noticeably brighter than their neighbors in
  playback.** That's `find_flash_frames` under-triggering or
  over-triggering — it compares each frame's disc luminance to a local
  time-window median; adjust `ratio` (default 1.3) if it's too
  sensitive/insensitive for your source material.
- **`ffmpeg not found`.** Install it and make sure it's on `PATH`
  (`brew install ffmpeg` on macOS) — only the `timelapse` stage needs it.

## Notes on the source photos

- JPEGs only — the pipeline uses the phone's ISP-processed JPEG rather
  than the paired RAW/DNG, since it's already white-balanced/debayered
  and plenty for a timelapse. If your source has very high dynamic range
  data you want to recover (e.g. corona detail crushed at totality), a
  `rawpy`-based path for those specific frames would be a reasonable
  addition.
- Mixed capture resolutions within one session are handled automatically
  (resampled to the majority resolution before anything else happens).
- No location/ephemeris data is used anywhere — everything is derived
  from the images and their EXIF timestamps.

The raw JPEGs used to produce the example composite aren't included in
this repo (they're heavy, and not everyone wants a stranger's photo dump
in their clone) — open an issue or reach out if you'd like a copy to try
the pipeline against.

## Contributing

Issues and PRs are welcome — bug reports, new frame-curation heuristics,
support for other telescopes/capture setups, or just photos from your own
eclipse session that broke something. If the pipeline mishandles your
data, the most useful bug report is the frame(s) that tripped it up plus
the relevant slice of `centers.json`.

## License

MIT
