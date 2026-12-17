# PRISM-VO as an RVF external module

Runs PRISM-VO inside the Robot Vision Framework (RVF C++) as an external-module
plugin, on the live output of RVF's CUDA light-field depth module
(`lf-depth`). RVF shows the trajectory and map in its 3D view and records
`trajectory.csv` / `keyframe_trajectory.csv` / `pointcloud.ply` with every
take. Interface: RVF's `ExternalModuleApi.h` (copied here) with its
**multi-input** and **geometry** extensions; see the RVF docs
`docs/external-modules.md` and `docs/geometry.md`.

```
lf-depth ── focus (MONO8) ───────► PRISM-VO plugin ── tracking (MONO8)
         ── depth (F32, iv) ─────►   (aux)       ── depth_overlay (BGR8, per keyframe)
         ── variance (F32) ──────►   (aux)       ── geometry: pose per frame,
                                                     keyframes + points (metres)
```

## What is where

| File | Role |
|---|---|
| `rvf_module.cpp` | the `rvf_xmod_*` entry points: config, input resampling + 16-bit re-encoding, driving `FullSystem`, resets |
| `CameraModelCalib.h` | RVF's camera model (`CameraModel.xml`, exported by RVF) -> PRISM-VO's plenoptic `camera.txt` for the working raster |
| `RvfOutputWrapper.h` | an `IOWrap::Output3DWrapper` (Pangolin's seam) that turns poses / keyframes / the depth overlay into RVF geometry |
| `module.yaml` | manifest: inputs, parameters (the GUI renders them) |
| `CMakeLists.txt` | standalone build of PRISM-VO's core sources, PIC + portable flags |
| `make_bundle.sh` | assembles the bundle (`librvf_module.so`, `module.yaml`, `lib/`) |
| `LfInputResample.h` | crop, k×k average, 16-bit re-encoding of lf-depth's output |
| `XmodHost.h` | minimal host for one bundle (dlopen + `rvf_xmod_*`), as RVF does it |
| `tools/prism_vo_rvf_replay.cpp` | feeds a recorded sequence through the plugin ABI; writes `result.txt`-style trajectories |
| `tools/prism_vo_lf_pipeline.cpp` | standalone: raw frames → lf-depth bundle → PRISM-VO bundle, both via the interface |

## Changes to PRISM-VO's code

Everything for the interface lives in `rvf_module/`. The changes to PRISM-VO
itself are one commit each on this branch (`feat/prism-vo-rvf`, based on
`write_readme`), also listed in `CHANGELOG`:

| Change | Files | Why | Effect on PRISM-VO results |
|---|---|---|---|
| Shared core source list | `cmake/PrismVoSources.cmake`, `CMakeLists.txt`, `rvf_module/CMakeLists.txt` | one list instead of a copy in `rvf_module/` | none (build only) |
| `mode=` / `modedepth=` switches as functions | `src/util/settings.cpp/.h`, `src/main_prism_vo_pangolin.cpp`, plugin | plugin and `PRISM_VO_dataset` share one implementation instead of a copy | none (blocks moved verbatim) |
| Zero-initialised depth / variance / RGB arrays | `src/util/ImageAndExposure.h` | `makeImages` read uninitialised memory when an input was missing | none on tracking: the arrays are only used when that input is given (removes undefined reads) |
| Ubuntu 22.04 build | `CMakeLists.txt`, `Dockerfile` | Boost ≥ 1.73 no longer provides bind's global `_1`.. via `boost/thread.hpp`; 22.04 (GCC 11) is needed to dlopen RVF bundles from `PRISM_VO_dataset` | none (no-op on 20.04 / Boost < 1.73) |
| **Undistort: remap of the last row** | `src/util/Undistort.cpp` | bug inherited from upstream DSO, see below | **changes results** |
| `PRISM_VO_dataset raw=` with live depth estimation | `src/main_prism_vo_pangolin.cpp`, `src/util/DatasetReader.h` (`FrameReader` base), new `src/util/LfDepthReader.h`, `README.md` (3.2) | `PRISM_VO_dataset` (Pangolin viewer, `result.txt`) on raw frames with the installed lf-depth bundle — the in-`PRISM_VO_dataset` counterpart of `tools/prism_vo_lf_pipeline` | none for the existing inputs (`ImageFolderReader` only gains a base class) |

**Undistort fix.** In `Undistort::readFromFile`'s rounding guard:

- `if(iy == hOrg-1) ix = ...` assigned `ix` instead of `iy`, so the bottom
  row was sampled at a constant x — on **every** image, square ones included;
- the guard tested `iy` against the *width*, so on landscape inputs (e.g.
  LiFMCR, 1632×1232) the last row read one row past the buffers (SIGSEGV in
  RVF). The plugin cannot work around it: the read hits the undistorter's
  internal buffers.

**This changes PRISM-VO's results.** Scale-Awareness seq_004,
`PRISM_VO_dataset mode=1 modedepth=4 preset=0 nomt=1` (deterministic: two runs
of the base give a byte-identical `result.txt`):

| | tracked frames | first pose | path length | `result.txt` |
|---|---|---|---|---|
| `write_readme` @ `17a155a` | 1768 | frame 14 | 32.9 m | |
| `write_readme` + only this fix | 1776 | frame 6 | 27.7 m | |
| this branch (all commits) | 1776 | frame 6 | 27.7 m | byte-identical to the row above |

The fix is therefore the only change of PRISM-VO's results on this branch; all
other commits leave `result.txt` byte-identical.

## Settings: PRISM-VO and the depth estimation stay separate

PRISM-VO has no settings for the depth estimation. With live depth estimation
(`PRISM_VO_dataset raw=` ... `depthconfig=`, `tools/prism_vo_lf_pipeline`) PRISM-VO takes only the
**path** of the depth estimation's own YAML settings file (schema of
`CudaDepthEstimation <settings.yaml>`, cuda-depth-estimation repo) and hands it
unchanged to the lf-depth bundle as `settings_file`. That file holds the MLA
calibration, the Bayer pattern of the raw frames (`input.bayer_pattern`), the
white balance / flat-field (`input.flat_field_image_path`, lfmlacalibration's
white image) and the estimator's `settings:`. PRISM-VO itself needs only the
`CameraModel.xml`.

## Build and install

Build inside the RVF container. GCC 11 is RVF's libstdc++, and every
dependency (Boost 1.74, Eigen, OpenCV headers) is in the image.

```bash
docker run --rm --user $(id -u):$(id -g) -v $(pwd):/work -v /opt/euresys:/opt/euresys \
  -v /opt/rvf-modules:/opt/rvf-modules \
  -w /work eit-kiiwi-i1:5000/robot-vision-framework-cpp:2.1.2 bash -c \
  "cmake -S rvf_module -B build-rvf && cmake --build build-rvf -j && \
   cmake --install build-rvf"
```

`cmake --install` assembles the bundle into `${RVF_MODULE_DIR}/prism-vo`
(cache variable, default `/opt/rvf-modules`, which must be writable by your
uid). By hand: `rvf_module/make_bundle.sh build-rvf <dest>`.

Then validate it in the container with RVF's probe, which exports the
calibration from a session's store as the GUI does:
`rvf_module_probe /opt/rvf-modules/prism-vo --size 1640x1237 --session <session> --serial <serial>`.

## Using it in RVF

1. Start `lf-depth` on the plenoptic camera, or on a playback take.
2. In the **PRISM-VO** tab, set the input channel to lf-depth's `focus` stream.
   `focus_color` also works, and RVF converts it to gray as `PRISM_VO_dataset`
   does. `depth` and `variance` bind themselves to the sibling streams.
3. Press Start. The calibration is not set in this tab: RVF exports the
   source camera's camera model (chosen in RVF's **Camera Calibration**
   window, or installed by LiFCal's **Apply to camera**) and passes it as
   `camera_model_xml` — the manifest's `calibration:` section asks for it in
   the `camera_model_raster_pixel` format. The tab shows which file it is.

The plugin accepts no other calibration source: there is no `camera.txt`
override and no pixel-size parameter.

## Standalone on raw frames (without RVF)

`prism_vo_lf_pipeline` does what RVF does live, on a folder of raw light-field
frames: the installed **lf-depth** bundle (CUDA depth estimator), then the
**PRISM-VO** bundle with focus as primary and depth / variance as auxiliary
inputs — both loaded through the external-module interface (`XmodHost.h`),
nothing of PRISM-VO linked in. The depth estimation is configured only by its
settings file (`--lfdepth-config`, see above); with `input.bayer_pattern` set
there, lf-depth gets the raw mosaic as stored. Build it with the module
(above); run it in the RVF image with a GPU:

```bash
docker run --rm --gpus all -v $(pwd):/work -v /opt/rvf-modules:/opt/rvf-modules:ro \
  -v <dataset>:/data eit-kiiwi-i1:5000/robot-vision-framework-cpp:2.1.2 \
  /work/build-rvf/prism_vo_lf_pipeline /data/<seq>/TypeE_<serial> out/<name> \
    --lfdepth-config /data/99_Calibration/06_Depth_Estimation/TypeE_<serial>_lf_depth.yaml \
    --kv camera_model_xml=/data/99_Calibration/04_Camera_Model/TypeE_<serial>_CameraModel.xml \
    --kv depth_mode=plenoptic_variance
```

`--kv` sets PRISM-VO's `module.yaml` keys; `--prism-vo` / `--lfdepth` choose
other bundle directories (e.g. a build dir), `--save-lf <dir>` also writes
lf-depth's output in the format `prism_vo_rvf_replay` reads. Output:
`<name>_tracked.txt`, `<name>_keyframes.txt`.

## How it works

**Calibration.** `CameraModelCalib.h` builds PRISM-VO's
`Plenoptic f cx cy bL0 B s k1 k2 r1 r2` line on the first frame, when the
frame size is known:

- the camera model's raster (`ImageSize`) is scaled onto the frame, then
  cropped and divided by `downscale`; the principal point follows with
  pixel-centre convention, `c' = (c + 0.5) / k - 0.5`;
- f_L, b_L0 and B are converted to pixels with the pixel size of the
  working raster. `CameraModel.xml` from LiFCal in RVF holds the native
  sensor pixel (0.0032 mm on the TypeE, with `ImageSize` at raw / 4), older
  exports the total-focus pixel; RVF's export replaces it by the result's
  `pixelSizeTotalFocus_mm` when the result describes the same raster, so the
  plugin always reads the raster's pixel from `PixelSize`;
- distortion is zero, as in all dataset calibrations: LiFCal's coefficients
  belong to a different model (sensor millimetres), not PRISM-VO's normalised
  k1 k2 r1 r2;
- the working size is trimmed (right / bottom, so the principal point is
  unaffected) to fit DSO's image pyramid as cropimagesforpyramid does: a
  multiple of 2^L for L in [`pyramid_min_levels`, `pyramid_max_levels`]
  (default 3..5) whose coarsest level has a side below `pyramid_min_size`
  (default 100); of those, the size that crops the fewest pixels. The fit
  runs after the downscale, so the downscale costs no pyramid level. The
  ExampleData of plenopticcameramodeltolfdso (R25, raw/2 = 2660×2300, /4)
  gives its 664×568 and the same f, b_L0, B and s; c_x / c_y differ by the
  half pixel described below.

On Scale-Awareness seq_004, the Lab calibration's `CameraModel.xml`
reproduces the dataset `camera.txt` exactly (f, b_L0, B, s), except for the
principal point: the dataset converter used `(c + 0.5) / 2`, half a pixel
off the pixel-centre mapping. The two calibrations of this camera differ by
4 px in c_x, so the half pixel is noise; see Validation.

**Resolution.** The PRISM-VO datasets were lf-depth output at raw/2 (e.g.
1024×1024), optionally cropped (`input_crop`), then downscaled by an integer
factor (to 512×512). The plugin reproduces those steps:

- the focus image is averaged over each k×k block (`cv::INTER_AREA`);
- depth and variance are combined over their **valid** pixels only, on their
  16-bit codes, as cropimagesforpyramid does (and PRISM-VO's own pyramid,
  `HessianBlocks.h`): depth as the mean weighted by 1 / variance code (plain
  mean without a variance input), variance as the harmonic mean
  n / Σ(1 / code). Depth is never interpolated across holes. On random maps
  the result is identical to cropimagesforpyramid's. (The older datasets used
  the plain mean, "Average_non_zero".)

**Encoding.** The float maps are re-encoded into the 16-bit values that
`PRISM_VO_dataset` reads from PNG, so the same `Undistort` → `FullSystem` code
runs:

- `D = (1 − x)·65535`;
- invalid depth is encoded as **0** and invalid variance as **65535**,
  matching the datasets.

The depth convention is not cosmetic. `Undistort` interpolates the codes
bilinearly before decoding them, so encoding invalid depth as 65535 turned
every hole edge into fake depth. Initialisation then took about 70 frames
and 33 restarts instead of about 10.

**Map points.** Points are back-projected with the model PRISM-VO optimises
with: the plenoptic thin-lens model, giving metres. Pangolin always used
pinhole. The map uses Pangolin's default point filter, which is exposed as
the `map_*` parameters.

**Globals.** PRISM-VO's configuration lives in process globals, so the plugin
allows **one instance per RVF process**. Each Start restores the defaults
first.

**Not killing RVF:**

- `setting_logStuff = false`, so there is no `rm -rf logs mats` in RVF's
  working directory;
- no Pangolin;
- built with `NDEBUG`, so DSO's asserts don't abort;
- the calibration file and frame sizes are validated before PRISM-VO code
  that would `exit(1)` runs.

**Tracking state:**

- a failed initialisation restarts as `PRISM_VO_dataset` does, and RVF receives
  a map reset;
- when tracking is lost, the plugin re-initialises (`reset_on_lost`).
- `realtime = false` (the default) runs tracking and mapping in sequence, as
  `PRISM_VO_dataset` does with `preset=0`.

## Validation

> Measured on the plugin's first base, tag `2.15.0` (`45d82be`). This branch
> sits on `write_readme`, whose tuned settings change PRISM-VO's results; the
> numbers below are therefore a reference, not this branch's.

`prism_vo_rvf_replay` replays a recorded sequence through the plugin's C
interface, exactly as RVF calls it. Results on Scale-Awareness seq_004,
`modedepth=4`, `mode=1`, preset 0, with ATE against `gt_data.txt` over the
frames both cover:

| Trajectory | Tracked | ATE SE3 | ATE Sim3 |
|---|---|---|---|
| offline `PRISM_VO_dataset` 2.11, 10 runs | 1768 | 0.196 (0.178–0.215) | 0.104 |
| offline `PRISM_VO_dataset`, this branch, 1 run | 1768 | 0.152 | 0.071 |
| plugin, dataset's 512×512 PNGs | 1774 | 0.154 | 0.082 |
| plugin, 1024×1024 + own resampling (= live input) | 1776 | 0.157 | 0.081 |

| plugin, 1024×1024, calibration from `CameraModel.xml`, 3 runs | 1764 | 0.145 (0.113–0.173) | 0.068 |
| plugin, 1024×1024, dataset `camera.txt`, 4 runs | 1776 | 0.163 (0.156–0.172) | 0.083 |

The rows with a dataset `camera.txt` were measured while the plugin still
accepted one (`camera_calib`, since removed: calibration comes only from RVF).

Plugin and offline runs agree within DSO's run-to-run spread. With the
camera model, initialisation retries about 6 times more at the start of the
sequence (first pose at frame 18 against 6); after that it tracks as well or
better. The plugin
initialises sooner (frame 4–6 against 14), because its timestamps differ and
it handles resets on its own.

```bash
./build-rvf/prism_vo_rvf_replay build-rvf <focus_dir> <depth_dir> <variance_dir> out/seq \
    --kv camera_model_xml=<CameraModel.xml> --kv depth_mode=plenoptic_variance
```

For batch runs (Argo) on the output of the CUDA depth estimation CLI
(`saving.layout: rvf`), straight from its RVF streams and LiFCal's result:

```bash
prism_vo_rvf_replay /opt/rvf-modules/prism-vo \
    <take>/<cam>_lf_focus <take>/<cam>_lf_depth <take>/<cam>_lf_variance out/seq \
    --camera-model <lifcal output>/CameraModel.xml --variance-format cde \
    --geometry out/<cam>_lf_focus_vo_geometry
```

- Stream folders are read through their `batch_*` folders; frames named
  `<frame_number>_<timestamp_us>` keep their number and time (else 10 Hz by position).
- `--camera-model` sets `PixelSize` to the pixel of the model's `ImageSize`
  raster from LiFCal's `calibration.yaml` beside it (`--calibration-result`), as
  RVF's `camera_model_raster_pixel` export does, and passes the copy
  (`<out_prefix>_camera_model.xml`) as `camera_model_xml`.
- `--variance-format cde` decodes the CLI's variance PNG (`v / 0.25 * 65535`,
  65535 = invalid) instead of lf-depth's export (`(1 - v) * 65535`).
- `--geometry` writes the run as RVF's geometry update log
  (`tools/RvfGeometryLog.h`, format `rvf.geometry_log` v1, poses in mm when the
  plugin reports metric). Placed in a take as `<focus stream>_vo_geometry`, RVF's
  Replay Manager publishes it as that stream's geometry channel; the 3D Viewer
  opens it anywhere.

The runtime image (`Dockerfile.runtime`) ships the bundle at
`/opt/rvf-modules/prism-vo` and the tools on `PATH`.
