#include <torch/extension.h>
#include "cuda_rasterizer/bindings.h"
#include <pybind11/stl.h>  // 支持 std::tuple

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // m.def("rasterize_gaussians", &RasterizeGaussiansCUDA, py::return_value_policy::reference);
    // m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA, py::return_value_policy::reference);
    // m.def("mark_visible", &markVisible, py::return_value_policy::reference);
    m.def("project_gaussians_forward", &project_gaussians_forward_tensor, py::return_value_policy::reference);
    m.def("compute_sh_forward", &compute_sh_forward_tensor);
    m.def("map_gaussian_to_intersects", &map_gaussian_to_intersects_tensor);
    m.def("get_tile_bin_edges", &get_tile_bin_edges_tensor);




    m.def("nd_rasterize_forward", &nd_rasterize_forward_tensor);
    m.def("nd_rasterize_backward", &nd_rasterize_backward_tensor);
    m.def("rasterize_forward", &rasterize_forward_tensor);
    m.def("rasterize_backward", &rasterize_backward_tensor);
    m.def("project_gaussians_backward", &project_gaussians_backward_tensor);
    m.def("compute_sh_backward", &compute_sh_backward_tensor);
    // utils
    m.def("compute_cov2d_bounds", &compute_cov2d_bounds_tensor);
}