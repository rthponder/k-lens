#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "rtree.hpp"

namespace py = pybind11;

PYBIND11_MODULE(rtree_cpp, m) {
    m.doc() = "Custom C++17 R-tree engine for k-lens image similarity search";

    py::class_<SearchStats>(m, "SearchStats")
        .def_readonly("nodes_visited", &SearchStats::nodes_visited)
        .def_readonly("total_nodes", &SearchStats::total_nodes)
        .def_readonly("dist_computations", &SearchStats::dist_computations)
        .def_property_readonly("pruning_ratio", &SearchStats::pruning_ratio);

    py::class_<RTree>(m, "RTree")
        .def(py::init<int, int>(), py::arg("dim"), py::arg("max_entries") = 16)
        .def("build", [](RTree& self, py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
            auto buf = arr.request();
            if (buf.ndim != 2 || buf.shape[1] != self.dim()) {
                throw std::invalid_argument("Expected 2D float32 array of shape (N, dim)");
            }
            const float* ptr = static_cast<const float*>(buf.ptr);
            const int n = static_cast<int>(buf.shape[0]);
            const int d = self.dim();
            for (int i = 0; i < n; ++i) {
                self.insert(i, ptr + static_cast<size_t>(i) * d);
            }
        }, py::arg("embeddings"))
        .def("insert", [](RTree& self, int item_id, py::array_t<float, py::array::c_style | py::array::forcecast> vec) {
            auto buf = vec.request();
            if (buf.ndim != 1 || buf.shape[0] != self.dim()) {
                throw std::invalid_argument("Expected 1D float32 array of length dim");
            }
            self.insert(item_id, static_cast<const float*>(buf.ptr));
        }, py::arg("item_id"), py::arg("vector"))
        .def("knn", [](const RTree& self, py::array_t<float, py::array::c_style | py::array::forcecast> query, int k) {
            auto buf = query.request();
            if (buf.ndim != 1 || buf.shape[0] != self.dim()) {
                throw std::invalid_argument("Expected 1D float32 query vector of length dim");
            }
            return self.knn(static_cast<const float*>(buf.ptr), k);
        }, py::arg("query"), py::arg("k") = 5)
        .def("save", &RTree::save, py::arg("path"))
        .def_static("load", &RTree::load, py::arg("path"))
        .def_property_readonly("dim", &RTree::dim)
        .def_property_readonly("size", &RTree::size)
        .def_property_readonly("num_nodes", &RTree::num_nodes);
}