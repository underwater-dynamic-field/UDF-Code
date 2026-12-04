<h1 align="center">Uncertainty-Aware 3D Reconstruction for Dynamic Underwater Scenes</h1>

<p align="center">
  Rui Liu* · Zhibo Duan* · Jianzhe Gao · Yi Yang · Wenguan Wang<br>
  Zhejiang University · <strong>ICLR 2026</strong><br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <a href="https://proceedings.iclr.cc/paper_files/paper/2026/hash/4a8ed79e89791f0c4ac7c44c18dd39a7-Abstract-Conference.html">Paper</a> |
  <a href="https://underwater-dynamic-field.github.io/UDF/">Project Page</a>
</p>

<p align="center">
  <a href="https://underwater-dynamic-field.github.io/UDF/">
    <img src="https://underwater-dynamic-field.github.io/UDF/static/images/teaser.png" width="900" alt="Overview of the UDF method">
  </a>
</p>

**Uncertainty-aware Dynamic Field (UDF)** reconstructs dynamic underwater scenes using deformable 3D Gaussians and a time-dependent volumetric medium. During training, estimated per-pixel uncertainty downweights observations affected by inconsistent motion or ambiguous appearance.

## Installation

The tested setup uses Linux, Python 3.7.16, an NVIDIA RTX 4090, and the CUDA 11.8 toolkit with a supported host compiler.

### Create the environment

```bash
python3.7 -m venv .venv
source .venv/bin/activate
```

### Install UDF

```bash
export CUDA_HOME=/path/to/cuda-11.8
bash scripts/install_runtime.sh "$VIRTUAL_ENV/bin/python"
```

The installer uses PyTorch 1.13.1 and torchvision 0.14.1 with CUDA 11.7 wheels, compiles the bundled CUDA extensions with the CUDA 11.8 toolkit, and installs stock Nerfstudio 0.2.2. The default build targets the RTX 4090 with `TORCH_CUDA_ARCH_LIST=8.6+PTX`. Set this variable for other supported GPUs. Allow at least 8 GB for the environment and temporary build files, or point `TMPDIR` to a separate filesystem with sufficient space.

## Data Preprocessing

Install COLMAP and download the NUSR RGB frames. Place one scene's ordered frames in a single directory with numeric names such as `000000.png` and `000001.png`. Use the original frame IDs in `reproduction/splits/<scene>.json` and keep the frame resolution used for reconstruction. [NUSR project and data](https://freebutuselesssoul.github.io/uwnerf/)

Like 4DGaussians, UDF uses COLMAP for geometry initialization. For NUSR, estimate the camera poses and sparse points from the input images, then convert the COLMAP model to the HyperNeRF-style layout used by UDF. The commands below use COLMAP 3.7 with CPU feature extraction and matching. [4DGaussians data preparation](https://github.com/hustvl/4DGaussians#data-preparation)

```bash
scene=sardine                  # turtle, sardine, coral, or composite
images="/path/to/the/numbered/frames"
work="data/colmap/$scene"      # choose a fresh workspace
data="data/nusr/$scene"
run="output/nusr/$scene"
```

```bash
mkdir -p "$work/sparse"
export QT_QPA_PLATFORM=offscreen

colmap feature_extractor \
  --database_path "$work/database.db" --image_path "$images" \
  --ImageReader.camera_model SIMPLE_RADIAL --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 8
colmap exhaustive_matcher --database_path "$work/database.db" \
  --SiftMatching.use_gpu 0 --SiftMatching.num_threads 8
colmap mapper \
  --database_path "$work/database.db" --image_path "$images" \
  --output_path "$work/sparse" --Mapper.num_threads 8

python scripts/prepare_nusr_colmap.py \
  --model "$work/sparse/0" --images "$images" \
  --split "reproduction/splits/$scene.json" --output "$data"
```

The converter writes the cameras, timestamps, initialization PLY, and fixed train/validation split to `$data`. It links to the original RGB files. If COLMAP creates several models, use the model that registered all frames listed in the split.

For an existing checkpoint, use the prepared scene that accompanied it. An existing PLY in the same model coordinates can be supplied with `--point-cloud /path/to/initialization.ply`.

## Training

Use a new output directory for each run. The launcher selects the configuration and the evaluation and checkpoint intervals for the requested scene.

```bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MPLBACKEND=Agg \
  python scripts/train_reproduction.py --scene "$scene" -s "$data" -m "$run"
```

For a quick installation check, use a separate output directory and append `--smoke-steps 8`. This runs eight coarse and eight fine steps and saves the fine checkpoint at step 8.

## Evaluation

Score every validation frame using the saved scene configuration and attenuation scale. The evaluator measures the clamped sum of the scene rendering and the medium contribution. It writes per-frame PSNR, SSIM, and LPIPS-Alex and their means to JSON.

```bash
CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg \
  python evaluate_full_val.py -s "$data" -m "$run" --iteration -1 \
  --output "$run/validation.json"
```

Use `--iteration -1` for the latest saved fine step, or pass a specific saved step. The first evaluation downloads the AlexNet weights. For offline use, set `TORCH_HOME` to a populated cache.

## Rendering

Export the full validation split as PNGs and videos. Use the same model directory and fine step as in evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg \
  python render.py -s "$data" -m "$run" --iteration -1 --skip_train --skip_video
```

The command saves the composited images, ground-truth frames, and MP4 previews under `$run/test/ours_<step>/`.

## Acknowledgements

UDF builds on 4D Gaussian Splatting, GraphDeco Gaussian Splatting, and WaterSplatting. See the third-party notices for component revisions and license details. [Third-party components](THIRD_PARTY.md)

## Citation

If you use UDF in your research, please cite the ICLR paper.

```bibtex
@inproceedings{liu2026udf,
  title     = {Uncertainty-Aware 3D Reconstruction for Dynamic Underwater Scenes},
  author    = {Liu, Rui and Duan, Zhibo and Gao, Jianzhe and Yang, Yi and Wang, Wenguan},
  booktitle = {ICLR},
  year      = {2026}
}
```
