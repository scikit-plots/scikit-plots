/*
 * skplt_cpu.c -- see skplt_cpu.h.
 *
 * Authors: The scikit-plots developers
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include "skplt_cpu.h"
#include "npy_cpu_dispatch.h"  /* npy_cpu_init, the report builders, the tracer */

static int skplt_cpu_ready = 0;

int
skplt_cpu_init(void)
{
    if (skplt_cpu_ready) {
        return 0;
    }
    if (npy_cpu_init() < 0) {
        return -1;
    }
    skplt_cpu_ready = 1;
    return 0;
}

static int
skplt_cpu_add(PyObject *module, const char *name, PyObject *value)
{
    if (value == NULL) {
        return -1;
    }
    if (PyModule_AddObject(module, name, value) < 0) {  /* steals on success */
        Py_DECREF(value);
        return -1;
    }
    return 0;
}

int
skplt_cpu_module_init(PyObject *module)
{
    if (module == NULL) {
        PyErr_SetString(PyExc_SystemError, "skplt_cpu_module_init: module is NULL");
        return -1;
    }
    if (skplt_cpu_init() < 0) {
        return -1;
    }
    if (skplt_cpu_add(module, "__cpu_features__", npy_cpu_features_dict()) < 0 ||
        skplt_cpu_add(module, "__cpu_baseline__", npy_cpu_baseline_list()) < 0 ||
        skplt_cpu_add(module, "__cpu_dispatch__", npy_cpu_dispatch_list()) < 0) {
        return -1;
    }
    /* A module of its own dict, not NumPy's process-wide tracer registry:
     * modules that support several interpreters (pybind11
     * per_interpreter_gil) must not share one Python object between them.
     * A module that dispatches kernels replaces it with NumPy's tracer
     * (npy_cpu_dispatch_tracer_init), which it may, being single-phase. */
    return skplt_cpu_add(module, "__cpu_targets_info__", PyDict_New());
}
