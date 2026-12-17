<h1 align="center">PRISM-VO: Scale-Aware Visual Odometry Using Photometric Plenoptic Bundle Adjustment</h1>

<p align="center">
    <span>Aymeric Fleith<sup>1,2</sup></span> &emsp;&emsp;
    <span>Julian Zirbel<sup>1,2</sup></span> &emsp;&emsp;
    <span>Daniel Cremers<sup>1</sup></span> &emsp;&emsp;
    <span>Niclas Zeller<sup>2</sup></span>
</p>

<p align="center">
    <span><sup>1</sup>Technical University of Munich, Munich, Germany</span>
	<br>
    <span><sup>2</sup>Karlsruhe University of Applied Sciences, Karlsruhe, Germany</span>
</p>

<p align="center">
    Project page: <a href="https://prism-vo.github.io/">https://prism-vo.github.io/</a>
</p>

Some parts of this document are taken from the original <a href="https://github.com/jakobengel/dso">DSO</a> repository.

PRISM-VO runs on one of two inputs:
- **precomputed** totally focused, depth and depth variance images (sections 3.1 and 3.2), or
- **raw** light-field frames, with the depth estimated live per frame (sections 2.4 and 3.3).

## 1. Related Papers
* **PRISM-VO: Scale-Aware Visual Odometry Using Photometric Plenoptic Bundle Adjustment**, *A. Fleith, J. Zirbel, D. Cremers, N. Zeller*, In European Conference on Computer Vision (ECCV), 2026
* **LiFCal: Online Light Field Camera Calibration via Bundle Adjustment**, *A. Fleith, D. Ahmed, D. Cremers, N. Zeller*, In German Conference on Pattern Recognition (GCPR), 2025
* **Direct Sparse Odometry**, *J. Engel, V. Koltun, D. Cremers*, In Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2018


## 2. Installation

Clone the repository:

```bash
git clone https://github.com/RobotVisionHKA/PRISM-VO.git
```

### 2.1 Required Dependencies

#### suitesparse and eigen3 (required)

Required. Install with:

```bash
sudo apt-get install libsuitesparse-dev libeigen3-dev libboost-all-dev
```

### 2.2 Optional Dependencies

#### OpenCV (highly recommended)

Used to read / write / display images.
OpenCV is **only** used in `IOWrapper/OpenCV/*`. Without OpenCV, respective dummy functions from `IOWrapper/*_dummy.cpp` will be compiled into the library, which do nothing. The main binary will not be created, since it is useless if it can't read the datasets from disk.

Install with:

```bash
sudo apt-get install libopencv-dev
```

#### Pangolin (highly recommended)

Used for 3D visualization and for the GUI.
Pangolin is **only** used in `IOWrapper/Pangolin/*`. The code can be compiled without Pangolin, however then there is not going to be any visualization / GUI capability. 

Install from [https://github.com/stevenlovegrove/Pangolin](https://github.com/stevenlovegrove/Pangolin).


#### ziplib (recommended)

Used to read datasets with images as .zip. 
You can compile without this, however then images should be read directly (i.e., unzip the dataset image archives before loading them).

```bash
sudo apt-get install zlib1g-dev
cd dso/thirdparty
tar -zxvf libzip-1.1.1.tar.gz
cd libzip-1.1.1/
./configure
make
sudo make install
sudo cp lib/zipconf.h /usr/local/include/zipconf.h   # (no idea why that is needed).
```

#### sse2neon (required for ARM builds)

After cloning, run the following to include this:

```bash
`git submodule update --init`
```

It translates Intel-native SSE functions to ARM-native NEON functions during the compilation process.

### 2.3 Build

```bash
cd prism-vo
mkdir build
cd build
cmake ..
make -j4
```
	
This will compile a library `libPRISM-VO.a`, which can be linked from external projects. It will also build a binary `PRISM_VO_dataset`, to run PRISM-VO on datasets. However, for this OpenCV and Pangolin need to be installed.

### 2.4 Depth Estimation (optional)

Only needed to run PRISM-VO on raw light-field frames (section 3.3). The totally focused, depth and depth variance images are then computed by the CUDA depth estimation, which has its own repository:

[https://github.com/RobotVisionHKA/Light-Field-Depth-Estimation](https://github.com/RobotVisionHKA/Light-Field-Depth-Estimation)

This route runs in Docker and needs an NVIDIA GPU with the NVIDIA Container Toolkit. Sections 2.1 to 2.3 are not needed for it.

**1. Depth estimation.** Follow the section "Build the image and install to the host" in the README of the repository of the depth estimation: build its Docker image and copy the **lf-depth bundle** to the host (`/opt/rvf-modules/lf-depth`). Only these two steps are needed as the `/opt/CudaDepthEstimation` package of the same section is not used by PRISM-VO. `PRISM_VO_dataset` loads the bundle at run time. PRISM-VO does not link against it and needs no build option for it.

**2. PRISM-VO.** Loading the bundle needs a build of PRISM-VO with GCC 11 (Ubuntu 22.04). The `Dockerfile` defaults to Ubuntu 20.04, so build the image and PRISM-VO, from the root of this repository, with:

```bash
docker build --build-arg UBUNTU_VERSION=22.04 -t prism-vo:jammy .
docker run --rm --user $(id -u):$(id -g) -v $(pwd):/work -w /work prism-vo:jammy \
	bash -c "cmake -S . -B build-jammy && cmake --build build-jammy -j"
```

## 3 Usage

This section explains how to use the program, describing the structure of the different inputs and outputs.

### 3.1 Call of the Compiled File with a Depth Estimate Already Calculated

Run on a dataset from [https://plenopticodometrydataset.github.io/](https://plenopticodometrydataset.github.io/) using

```bash
bin/PRISM_VO_dataset \
	files=XXXXX/Images_Focused_Color.zip \
	filesdepth=XXXXX/Images_Depth.zip \
	filesdepthvariance=XXXXX/Images_DepthVar.zip \
	calib=XXXXX/camera.txt \
	preset=0 \
	mode=1 \
	saveoutput=1 \
	saveoutputpath=XXXXX/output_folder \
	modedepth=5
```

### 3.2 Input Data Format

The binary is run with:

- `files=XXX` where XXX is either a folder or .zip archive containing images. The images are totally focused images (either RGB or grayscale). They are sorted *alphabetically*. For .zip to work, it needs to be comipled with ziplib support.

- `filesdepth=XXX` where XXX is either a folder or .zip archive containing images. The images are the corresponding inverse virtual depth maps. They are sorted *alphabetically*. For .zip to work, it needs to be comipled with ziplib

- `filesdepthvariance=XXX` where XXX is either a folder or .zip archive containing images. The images are the corresponding inverse virtual depth uncertainty maps. They are sorted *alphabetically*. for .zip to work, need to comiple with ziplib support.

- `gamma=XXX` where XXX is a gamma calibration file, containing a single row with 256 values, mapping [0..255] to the respective irradiance value, i.e. containing the *discretized inverse response function*. Not necessary if the images have already been corrected before entering the pipeline (recommended).

- `vignette=XXX` where XXX is a monochrome 16bit or 8bit image containing the vignette as pixelwise attenuation factors. Not necessary if the images have already been corrected before entering the pipeline (recommended).

- `calib=XXX` where XXX is a geometric camera calibration file. See below.



#### Geometric Calibration File


##### Calibration File for Pre-Rectified Images

```bash
Pinhole fx fy cx cy 0
in_width in_height
"crop" / "full" / "none" / "fx fy cx cy 0"
out_width out_height
```

##### Calibration File for FOV camera model

```bash
FOV fx fy cx cy omega
in_width in_height
"crop" / "full" / "fx fy cx cy 0"
out_width out_height
```

##### Calibration File for Radio-Tangential camera model

```bash
RadTan fx fy cx cy k1 k2 r1 r2
in_width in_height
"crop" / "full" / "fx fy cx cy 0"
out_width out_height
```

##### Calibration File for Equidistant camera model

```bash
EquiDistant fx fy cx cy k1 k2 k3 k4
in_width in_height
"crop" / "full" / "fx fy cx cy 0"
out_width out_height
```

##### Calibration File for plenoptic camera model

```bash
Plenoptic f cx cy bL0 B s k1 k2 r1 r2
in_width in_height
"crop" / "full" / "fx fy cx cy 0"
out_width out_height
```

(note: for backwards-compatibility, "Pinhole", "FOV", "RadTan" and "Plenoptic" can be omitted). See the respective `::distortCoordinates` implementation in `Undistorter.cpp` for the exact corresponding projection function.


**Explanation:**
 Across all models `fx fy cx cy` denotes the focal length / principal point **relative to the image width / height**, 
i.e., the code computes the camera matrix `K` as

```bash
K(0,0) = width * fx
K(1,1) = height * fy
K(0,2) = width * cx - 0.5
K(1,2) = height * cy - 0.5
```

For backwards-compatibility, if the given `cx` and `cy` are larger than 1, the code assumes all four parameters to directly be the entries of K, and ommits the above computation. 


**That strange "0.5" offset:**

Internally, the pipeline uses the convention that the pixel at integer position (1,1) in the image, i.e. the pixel in the second row and second column, contains the integral over the continuous image function from (0.5,0.5) to (1.5,1.5), i.e., approximates a "point-sample" of the continuous image functions at (1.0, 1.0).
In turn, there seems to be no unifying convention across calibration toolboxes whether the pixel at integer position (1,1) contains the integral over (0.5,0.5) to (1.5,1.5), or the integral over (1,1) to (2,2). The above conversion assumes that the given calibration in the calibration file uses the latter convention, and thus applies the -0.5 correction.
Note that this is also taken into account when creating the scale-pyramid (see `globalCalib.cpp`).


**Rectification modes:**

For image rectification, the code either supports rectification to a user-defined pinhole model (`fx fy cx cy 0`), or has an option to automatically crop the image to the maximal rectangular, well-defined region (`crop`). `full` will preserve the full original field of view and is mainly meant for debugging - it will create black borders in undefined image regions, which is NOT ignored by the pipeline (i.e., this option will generate additional outliers along those borders, and corrupt the scale-pyramid).

**Data for the plenoptic camera:**

The parameters of the plenoptic camera are as follows:
- `f`: focal length of the plenoptic camera in pixels.
- `bL0`: distance between the main lens and the micro-lens array in pixels.
- `B`: distance between the micro-lens array and the sensor in pixels.
- `s`: pixel size in millimeters.
- `k1`, `k2`: radial distortion parameters (set to 0 if the images have already been corrected before entering the pipeline (recommended)).
- `r1`, `r2`: tangential distortion parameters (set to 0 if the images have already been corrected before entering the pipeline (recommended)).

More details about the plenoptic camera parameters are available in the <a href="https://lifcal.github.io/">LiFCal</a> paper.

### 3.3 Commandline Options

there are many command line options available (see `main_prism_vo_pangolin.cpp`).
- `mode=X`: 
    -  `mode=0` use iff a photometric calibration exists (e.g. TUM monoVO dataset). 
    -  `mode=1` use iff NO photometric calibration exists (e.g. ETH EuRoC MAV dataset). 
    -  `mode=2` use iff images are not photometrically distorted (e.g. synthetic datasets).

- `modedepth=X`: 
    -  `modedepth=0` use the classic pinhole camera model.
    -  `modedepth=1` initialize the depth data with the depth map.
    -  `modedepth=2` initialize the depth data with the depth map and use the plenoptic camera model.
    -  `modedepth=3` initialize the depth data with the depth map, use the plenoptic camera model, and integrate the depth residual.
    -  `modedepth=4` initialize the depth data with the depth map, use the plenoptic camera model, and integrate the depth residual with depth variance weighting.
    -  `modedepth=5` initialize the depth data with the depth map, use the plenoptic camera model, and integrate the depth residual with depth variance weighting and auto balancing wheight factor.

- `preset=X`
    - `preset=0`: default settings (2k pts etc.), not enforcing real-time execution
    - `preset=1`: default settings (2k pts etc.), enforcing 1x real-time execution
    - `preset=2`: fast settings (800 pts etc.), not enforcing real-time execution. WARNING: overwrites image resolution with 424 x 320.
    - `preset=3`: fast settings (800 pts etc.), enforcing 5x real-time execution. WARNING: overwrites image resolution with 424 x 320.

- `nolog=1`: disable logging of eigenvalues etc. (good for performance)
- `reverse=1`: play sequence in reverse
- `nogui=1`: disable gui (good for performance)
- `nomt=1`: single-threaded execution
- `start=X`: start at frame X
- `end=X`: end at frame X
- `speed=X`: force execution at X times real-time speed (0 = not enforcing real-time)
- `save=1`: save lots of images for video creation
- `quiet=1`: disable most console output (good for performance)
- `sampleoutput=1`: register a "SampleOutputWrapper", printing some sample output data to the commandline. meant as example.
- `saveoutput=1`: register a "SaveOutputWrapperGS", saving the point cloud of the reconstructed environment in a file as grayscale.
- `saveoutputRGB=1`: register a "SaveOutputWrapperRGB", saving the point cloud of the reconstructed environment in a file with RGB data.
- `saveoutputpath=1`: path to the folder that will contain the output files.
- `pathposeslifcal=1`: path to the ExtrinsicOrientations.txt file generated by LiFCal (<a href="https://lifcal.github.io/">https://lifcal.github.io/</a>) to initialize the camera poses during the initialization phase (for debugging purposes only).
- `pathanimation=1`: Path to a text file containing the keyframe poses for the camera view. Each line represents a pose in the following format: `frame_id tx ty tz qx qy qz qw`. This option is used only to record images for creating an animation. Camera poses can be recorded in advance during a previous run by manually moving the view and pressing the "p" key on the keyboard. This will save each pose to a file named "view_poses.txt" in the folder specified in `saveoutputpath`.


### 3.4 Live Depth Estimation from Raw Light-Field Frames

Instead of the precomputed images of section 3.1, `PRISM_VO_dataset` can also read the **raw** light-field frames and have the depth estimation (section 2.4) compute the totally focused, depth and depth variance image of each frame. PRISM-VO then gets exactly the input of its Robot Vision Framework (RVF) module (`rvf_module/`).

The depth estimation is configured only by its own settings file, given with the option `depthconfig` and handed over unchanged. For its content and for the installation of the bundle see the [depth estimation repository](https://git.ieem-ka.de/kiiwi/robotvision/cuda-depth-estimation).

Run from the root of this repository, with `<data>` the folder of the dataset and `<output>` an existing folder for the results:

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) \
	-v $(pwd):/work -v /opt/rvf-modules:/opt/rvf-modules:ro -v <data>:/data -v <output>:/out -w /out prism-vo:jammy \
	/work/build-jammy/bin/PRISM_VO_dataset \
	raw=XXXXX/raw_images \
	depthconfig=XXXXX/depth_estimation_config.yaml \
	cameramodel=XXXXX/CameraModel.xml \
	preset=0 \
	mode=1 \
	saveoutput=1 \
	saveoutputpath=XXXXX/output_folder \
	modedepth=4 \
	nogui=1
```

The option `nogui=1` is required as long as the container has no display. Without it, the program stops with `Pangolin X11: Failed to open X display`. The run ends with `EXIT NOW!` and leaves in `<output>`: `result.txt` (one pose per frame), `result_keyframes.txt` (keyframe poses) and `pointCloudGS.ply` (point cloud).

The following options replace the options `files`, `filesdepth`, `filesdepthvariance` and `calib`. Other options of section 3.3 apply unchanged.

- `raw=X`: folder of the raw frames (8 bit `.bmp`, `.png` or `.tif`, sorted by name). A `times.txt` next to the folder is optional, without it, all timestamps in the results are set to 0.
- `depthconfig=X`: settings file of the depth estimation (required with the option `raw`).
- `cameramodel=X`: plenoptic `CameraModel.xml` whose `PixelSize` is the pixel of its `ImageSize` raster. The calibration file of PRISM-VO is generated from it.
- `downscale=X` (default 2), `crop=x,y,w,h`: averaging of the depth estimation's output over X x X pixels (depth weighted by its variance, never interpolated) and crop before it.
- `pyrlevels=min,max` (default 3,5), `pyrminsize=X` (default 100): the working size is trimmed (right / bottom) to a multiple of 2^L, with L in [min, max], whose coarsest pyramid level has a side below X, cropping the fewest pixels.
- `lfdepth=X`: folder of the lf-depth bundle, if it is not in the default location.
- `gpu=X`: GPU of the depth estimation (default: the one of its settings file).
- `saveoutputRGB=1` works too: the colour comes from the depth estimation's colour totally focused image.
- `savelf=X`: also write the output of the depth estimation to folder X (`focus/` as 8 bit, `depth/` and `variance/` as 16 bit `(1-x)*65535`, 0 = invalid, plus the generated `camera.txt`).

### 3.5 Runtime Options
Some parameters can be reconfigured from the Pangolin GUI at runtime.


### 3.6 Accessing Data

The easiest way to access the Data (poses, pointclouds, etc.) computed by DSO (in real-time) is to create your own `Output3DWrapper`, and add it to the system, i.e., to `FullSystem.outputWrapper`. The respective member functions will be called on various occations (e.g., when a new KF is created, when a new frame is tracked, etc.), exposing the relevant data.

See `IOWrapper/Output3DWrapper.h` for a description of the different callbacks available,and some basic notes on where to find which data in the used classes.
See `IOWrapper/OutputWrapper/SampleOutputWrapper.h` for an example implementation, which just prints some example data to the commandline (use the options `sampleoutput=1 quiet=1` to see the result).

Note that these callbacks block the respective DSO thread, thus expensive computations should not be performed in the callbacks, a better practice is to just copy over / publish / output the data you need.

Per default, `dso_dataset` writes all keyframe poses to a file `result.txt` at the end of a sequence, using the TUM RGB-D / TUM monoVO format ([timestamp x y z qx qy qz qw] of the cameraToWorld transformation).


### 3.7 Notes
- the initializer is very slow, and does not work very reliably. Maybe replace by your own way to get an initialization.
- see [https://github.com/JakobEngel/dso_ros](https://github.com/JakobEngel/dso_ros) for a minimal example project on how to use the library with your own input / output procedures.
- see `settings.cpp` for a LOT of settings parameters. Most of which you shouldn't touch.
- `setGlobalCalib(...)` needs to be called once before anything is initialized, and globally sets the camera intrinsics and video resolution for convenience. probably not the most portable way of doing this though.


## 4 License Terms

PRISM-VO was developed in collaboration between the Technical University of Munich and the Karlsruhe University of Applied Sciences. The code is open-source under a GNU General Public License Version 3 (GPLv3).

## 5 BibTeX

```
@inproceedings{Fleith2026PRISMVO,
        title     = {PRISM-VO: Scale-Aware Visual Odometry Using Photometric Plenoptic Bundle Adjustment},
        author    = {Fleith, Aymeric and Zirbel, Julian and Cremers, Daniel and Zeller, Niclas},
        booktitle = {European Conference on Computer Vision (ECCV)},
        year      = {2026},
        publisher = {Springer Nature Switzerland},
        pages     = {408-426},
        isbn      = {978-3-032-37242-0},
        DOI       = {10.1007/978-3-032-37242-0_23}
    }
```
