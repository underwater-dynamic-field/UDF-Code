#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
os.path.dirname(os.path.abspath(__file__))

setup(
    name="watersplatting",
    packages = ['watersplatting'],
    ext_modules=[
        CUDAExtension(
            name="watersplatting._C",
            sources=[
            "cuda_rasterizer/backward.cu",
            # "cuda_rasterizer/backward.cuh",
            "cuda_rasterizer/bindings.cu",
            # "cuda_rasterizer/bindings.h",
            # "cuda_rasterizer/config.h",
            "cuda_rasterizer/forward.cu",
            # "cuda_rasterizer/forward.cuh",
            # "cuda_rasterizer/helpers.cuh",
            # "cuda_rasterizer/sh.cuh",
            "ext.cpp"],
            extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
) 
