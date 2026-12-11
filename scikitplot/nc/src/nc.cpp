#include <Python.h>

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
    return PyModule_Create(&_nc);
}
