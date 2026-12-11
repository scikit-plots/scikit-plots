/*
 * _cpu_module.c -- scikitplot._core._cpu: the package-level CPU check.
 *
 * Authors: The scikit-plots developers
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * User notes
 * ----------
 * `import scikitplot` imports this module before any other compiled one, as
 * `import numpy` imports _multiarray_umath first. On a CPU without the
 * build's baseline it raises NumPy's RuntimeError naming the missing
 * features. It carries the build's report:
 *
 *   __cpu_baseline__   features every machine running this build must have
 *   __cpu_dispatch__   features compiled for optional, run-time use
 *   __cpu_features__   what this CPU has ({name: bool}, after
 *                      NPY_ENABLE_CPU_FEATURES / NPY_DISABLE_CPU_FEATURES)
 *
 * scikitplot.show_runtime() prints it with the kernels each module chose.
 *
 * Developer notes
 * ---------------
 * Multi-phase init, so the module declares itself free-threading safe
 * (Py_mod_gil) instead of re-enabling the GIL on 3.13t. The detection state
 * is written once, with identical values, by the first import in the
 * process; nothing here is mutable afterwards.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "skplt_cpu.h"

static int
skplt_cpu_exec(PyObject *module)
{
    return skplt_cpu_module_init(module);
}

static PyModuleDef_Slot skplt_cpu_slots[] = {
    {Py_mod_exec, (void *)skplt_cpu_exec},
#if PY_VERSION_HEX >= 0x030D0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef skplt_cpu_def = {
    PyModuleDef_HEAD_INIT,
    "_cpu",
    "NumPy's CPU check and report for scikit-plots (see scikitplot.show_runtime).",
    0,
    NULL,
    skplt_cpu_slots,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC
PyInit__cpu(void)
{
    return PyModuleDef_Init(&skplt_cpu_def);
}
