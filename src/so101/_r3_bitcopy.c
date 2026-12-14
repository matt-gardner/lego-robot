/* Owned-output prototype: CPython FULL C API, deliberately NOT Stable ABI.
 * No guessed offsets, private symbols, floating conversion/comparison or fenv.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#ifdef Py_LIMITED_API
#error "R3 bitcopy requires the actual CPython full-API PyFloatObject header"
#endif
_Static_assert(sizeof(double) == sizeof(uint64_t), "binary64 storage required");

static PyObject *float_bits(PyObject *self, PyObject *value) {
  (void)self;
  if (!PyFloat_CheckExact(value)) {
    PyErr_SetString(PyExc_TypeError, "exact builtin float object required");
    return NULL;
  }
  uint64_t bits;
  /* The member/address comes from the actual installed CPython header.
   * memcpy inspects storage, not a C double VALUE (including signaling NaN).
   */
  memcpy(&bits, &((PyFloatObject *)value)->ob_fval, sizeof(bits));
  return PyLong_FromUnsignedLongLong(bits);
}

static PyObject *api_info(PyObject *self, PyObject *unused) {
  (void)self; (void)unused;
  return Py_BuildValue("{s:s,s:s,s:i,s:i}",
      "api", "CPython full C API; not Stable ABI",
      "compiled_Python_version", PY_VERSION,
      "sizeof_PyFloatObject", (int)sizeof(PyFloatObject),
      "sizeof_double", (int)sizeof(double));
}

static PyMethodDef methods[] = {
  {"float_bits", (PyCFunction)float_bits, METH_O, "Copy exact builtin float storage into uint64 bits."},
  {"api_info", (PyCFunction)api_info, METH_NOARGS, "Report explicit full-API build dependency."},
  {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
  PyModuleDef_HEAD_INIT, "_r3_bitcopy", "Owned-output exact float-storage copy.", -1, methods
};
PyMODINIT_FUNC PyInit__r3_bitcopy(void) { return PyModule_Create(&module); }
