#include <Python.h>
#include "skplt_cpu.h"

// Module definition
static struct PyModuleDef _nc = {
    PyModuleDef_HEAD_INIT,
    "_nc", // module name
    "Minimal wrapper for nc::NdArray", // module doc
    -1, // size of per-interpreter state of the module
    nullptr, // no methods PyMethodDef
};

// Module initialization. CPython looks for PyInit_<last name component>;
// the extension is built as _nc (meson.build), so the hook is PyInit__nc.
// It was PyInit_nc, and `import scikitplot.nc._nc` failed with
// "dynamic module does not define module export function".
PyMODINIT_FUNC PyInit__nc(void) {
    PyObject *m = PyModule_Create(&_nc);
    // NumPy's CPU check (_core/src/skplt_cpu): RuntimeError, not a SIGILL,
    // on a CPU without the build's baseline; adds the __cpu_*__ report.
    if (m != NULL && skplt_cpu_module_init(m) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
