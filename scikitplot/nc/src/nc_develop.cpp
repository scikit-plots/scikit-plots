#include <Python.h>

// Module definition
static struct PyModuleDef _nc_develop = {
    PyModuleDef_HEAD_INIT,
    "_nc_develop", // module name
    "Minimal wrapper for nc_develop::NdArray", // module doc
    -1, // size of per-interpreter state of the module
    nullptr, // no methods PyMethodDef
};

// Module initialization. CPython looks for PyInit_<last name component>;
// the extension is built as _nc_develop (meson.build), so the hook is PyInit__nc_develop.
// It was PyInit_nc_develop, and `import scikitplot.nc._nc_develop` failed with
// "dynamic module does not define module export function".
PyMODINIT_FUNC PyInit__nc_develop(void) {
    return PyModule_Create(&_nc_develop);
}
