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
git clone https://github.com/<you>/eclipse-timelapse.git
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

## License

MIT
