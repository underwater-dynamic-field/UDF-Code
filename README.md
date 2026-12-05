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

Use Linux, Python 3.7.16, an NVIDIA GPU, and the CUDA 11.8 toolkit with a supported host compiler.

### Create the environment

```bash
git clone https://github.com/underwater-dynamic-field/UDF-Code.git
cd UDF-Code
python3.7 -m venv .venv
source .venv/bin/activate
```

### Install UDF

```bash
export CUDA_HOME=/path/to/cuda-11.8
bash scripts/install_runtime.sh "$VIRTUAL_ENV/bin/python"
```

The installer uses PyTorch 1.13.1 and torchvision 0.14.1 with CUDA 11.7 wheels, compiles the bundled CUDA extensions with the CUDA 11.8 toolkit, and installs stock Nerfstudio 0.2.2. The build defaults to `TORCH_CUDA_ARCH_LIST=8.6+PTX`. Set this variable for your GPU if needed. Allow at least 8 GB for the environment and temporary build files, or point `TMPDIR` to a separate filesystem with sufficient space.

## Data Preparation

Download and extract the RGB frames from the [NUSR dataset](https://freebutuselesssoul.github.io/uwnerf/). The [initialization bundle](reproduction/nusr-initialization.tar.gz) contains the camera parameters, sparse point clouds, timestamps, scene normalization, and train/validation splits for Turtle, Sardine, Coral, and Composite.

Run the commands below from the repository root. Set `images` to the scene's original `images` directory. The example uses Coral.

```bash
scene=coral   # turtle, sardine, coral, or composite
images="/path/to/underwater dataset/$scene/images"
data="data/nusr/$scene"
run="output/nusr/$scene"

mkdir -p data/nusr
tar -xzf reproduction/nusr-initialization.tar.gz -C data/nusr
(cd data/nusr && sha256sum --check --quiet SHA256SUMS)
python scripts/link_nusr_rgb.py --scene-dir "$data" --images "$images"
```

The script verifies the original PNGs and links them into `rgb/2x/` under their six-digit frame IDs. Keep the original image resolution.

<details>
<summary>Generate your own COLMAP initialization</summary>

For a different initialization, estimate camera poses and sparse points from the numbered RGB frames. These commands use COLMAP 3.7. [4DGaussians data preparation](https://github.com/hustvl/4DGaussians#data-preparation)

```bash
work="data/colmap/$scene"
custom_data="data/nusr-custom/$scene"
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
  --split "reproduction/splits/$scene.json" --output "$custom_data"
```

If COLMAP produces several models, choose the one that registered every frame in the split. Set `data="$custom_data"` to train with this initialization. To reuse a point cloud in the same camera coordinate system, pass `--point-cloud /path/to/initialization.ply` to the converter.

</details>

## Training

Choose a new output directory for each run. The launcher loads the scene configuration and sets the training and checkpoint intervals.

```bash
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MPLBACKEND=Agg
python scripts/train_reproduction.py --scene "$scene" -s "$data" -m "$run"
```

For a quick installation check, append `--smoke-steps 8` and use a separate output directory. Evaluate that run at step 8.

## Evaluation

Evaluate the saved checkpoint on every frame in the validation split. For Coral, use `step=10299` as shown below.

| Scene | Fine checkpoint |
| --- | ---: |
| Turtle | 8999 |
| Sardine | 5199 |
| Coral | 10299 |
| Composite | 9799 |

```bash
step=10299
python evaluate_full_val.py -s "$data" -m "$run" --iteration "$step" \
  --output "$run/validation-$step.json"
```

The output contains per-frame and mean PSNR, SSIM, and LPIPS-Alex for the composited render. Use `--iteration -1` to evaluate the latest fine checkpoint. The first LPIPS evaluation downloads the AlexNet weights.

## Rendering

```bash
python render.py -s "$data" -m "$run" --iteration "$step" --skip_train --skip_video
```

The rendered validation frames and ground-truth images are saved under `$run/test/ours_$step/`.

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
