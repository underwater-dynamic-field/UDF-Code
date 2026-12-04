# Third-party components

The source snapshot retains its original notices. UDF builds on 4D Gaussian Splatting and GraphDeco Gaussian Splatting. The CUDA component revisions below are included in this private release candidate to test clean builds without an internal Git remote. Review redistribution terms for every component before external publication. The top-level Apache-2.0 text does not replace notices or usage restrictions applicable to third-party code. [4D Gaussian Splatting](https://github.com/hustvl/4DGaussians) · [GraphDeco license](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md)

| Component | Source revision |
|---|---|
| `submodules/depth-diff-gaussian-rasterization` | `e49506654e8e11ed8a62d22bcb693e943fdecacf` |
| GLM inside the depth rasterizer | `5c46b9c07008ae65cb81ab79cd677ecc1934b903` |
| `submodules/simple-knn` | `44f764299fa305faf6ec5ebd99939e0508331503` |
| `submodules/watersplatting` | `102b4c5e32895970869b382d64b702fab77d85c9` |

The depth rasterizer and `simple-knn` come from the upstream projects linked below. The WaterSplatting CUDA source is the exact adapted revision from the experiment checkout. Its original `.gitmodules` entry used a relative remote. Source headers in the rasterizers and `simple-knn` include research and non-commercial use notices. GLM's notices are retained with its source. [Depth rasterizer](https://github.com/ingra14m/depth-diff-gaussian-rasterization) · [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) · [WaterSplatting project](https://water-splatting.github.io/)

The runtime installs stock Nerfstudio 0.2.2 as a dependency. UDF uses its Torch MLP and spherical harmonics encoder. The release changes the UDF caller to use that version's default Torch signature. [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio)
