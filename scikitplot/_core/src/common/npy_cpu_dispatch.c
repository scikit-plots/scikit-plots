/*
 * scikit-plots: NumPy's numpy/_core/src/common/npy_cpu_dispatch.c (see
 * VENDOR.md for the commit), with one change. NumPy keeps the registry in
 * its module state (static_pydata.cpu_dispatch_registry); outside
 * _multiarray_umath that state does not exist, so an extension that links
 * this file keeps the registry in the file-local pointer below: one
 * registry per extension module, each with its own __cpu_targets_info__,
 * as _multiarray_umath has.
 */
#include "npy_cpu_dispatch.h"

/* Owned reference, as NumPy's module state owns it. */
static PyObject *npy__cpu_dispatch_registry = NULL;

NPY_VISIBILITY_HIDDEN int
npy_cpu_dispatch_tracer_init(PyObject *mod)
{
    if (npy__cpu_dispatch_registry != NULL) {
        PyErr_Format(PyExc_RuntimeError, "CPU dispatcher tracer already initialized");
        return -1;
    }
    PyObject *mod_dict = PyModule_GetDict(mod);
    if (mod_dict == NULL) {
        return -1;
    }
    PyObject *reg_dict = PyDict_New();
    if (reg_dict == NULL) {
        return -1;
    }
    int err = PyDict_SetItemString(mod_dict, "__cpu_targets_info__", reg_dict);
    if (err != 0) {
        Py_DECREF(reg_dict);
        return -1;
    }
    npy__cpu_dispatch_registry = reg_dict;
    return 0;
}

NPY_VISIBILITY_HIDDEN void
npy_cpu_dispatch_trace(const char *fname, const char *signature,
                       const char **dispatch_info)
{
    if (npy__cpu_dispatch_registry == NULL) {
        return;  /* tracer not initialized: nothing to record into */
    }
    PyObject *func_dict = PyDict_GetItemString(npy__cpu_dispatch_registry, fname); // noqa: borrowed-ref OK
    if (func_dict == NULL) {
        func_dict = PyDict_New();
        if (func_dict == NULL) {
            return;
        }
        int err = PyDict_SetItemString(npy__cpu_dispatch_registry, fname, func_dict);
        Py_DECREF(func_dict);
        if (err != 0) {
            return;
        }
    }
    // target info for each signature
    PyObject *sig_dict = PyDict_New();
    if (sig_dict == NULL) {
        return;
    }
    int err = PyDict_SetItemString(func_dict, signature, sig_dict);
    Py_DECREF(sig_dict);
    if (err != 0) {
        return;
    }
    // current dispatched target
    PyObject *current_target = PyUnicode_FromString(dispatch_info[0]);
    if (current_target == NULL) {
        return;
    }
    err = PyDict_SetItemString(sig_dict, "current", current_target);
    Py_DECREF(current_target);
    if (err != 0) {
        return;
    }
    // available targets
    PyObject *available = PyUnicode_FromString(dispatch_info[1]);
    if (available == NULL) {
        return;
    }
    err = PyDict_SetItemString(sig_dict, "available", available);
    Py_DECREF(available);
    if (err != 0) {
        return;
    }
}
