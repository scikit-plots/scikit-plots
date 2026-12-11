// Authors: The scikit-plots developers
// SPDX-License-Identifier: BSD-3-Clause

// # scikitplot/cexperimental/bindings/py_cexperimental_api.cpp
// C++ Source File
// Pybind11 implementation write C++ directly
// Pybind11 focuses on bridging C++ with Python directly.
// .cpp Files: Pybind11 uses standard C++ source files.
// You write your binding code directly in C++ using the Pybind11 API
// to expose C++ functions and classes to Python.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // For STL bindings
#include <pybind11/numpy.h> // For numpy array bindings
#include "skplt_cpu.h"           // NumPy's CPU check at import (_core/src/skplt_cpu)

#include "hello.cpp"        // Include header or function prototypes if needed

namespace py = pybind11;

// Expose the functions to Python Module using Pybind11
// In practice, implementation and binding code will generally be located in separate files.
// https://pybind11.readthedocs.io/en/stable/reference.html#c.PYBIND11_MODULE
PYBIND11_MODULE(_py_cexperimental, m) {
    // NumPy's CPU check first: a CPU without the build's baseline gets
    // NumPy's RuntimeError instead of a SIGILL; adds the __cpu_*__ report.
    if (skplt_cpu_module_init(m.ptr()) < 0) {
        throw py::error_already_set();
    }
    m.doc() = R"(
      Experimental API Python module that uses C/C++ for numerical computations.
      Created by Pybind11 bindings.
    )"; // optional module docstring

    // Add bindings here
    // Define module functions using a Lambda Function and a docstring
    m.def("py_print",
        [](std::string message =
           "Hello, from Pybind11 C++!") {
            print_message(message);
        },
        py::arg("message") =
           "Hello, from Pybind11 C++!",
        "Prints a Unicode message. Default: 'Hello, from Pybind11 C++!'");
}
