"""Opt-in exact R3 component. Not wired into any producer, renderer or model.

R3(a,b) = nearest-even binary64(exact sum of three exact binary64 products).
Only literal built-in float entries in literal list/tuple containers are accepted.
The implementation uses integer significands and bit construction, never BLAS.
"""
from __future__ import annotations
import struct
import sys
import sysconfig
import hashlib
import importlib.util
import json
from pathlib import Path


class R3InputError(ValueError):
    """Input is outside the explicit three-finite-binary64 domain."""


class R3ResultError(ArithmeticError):
    """The correctly rounded result would be nonfinite."""


class R3DependencyError(RuntimeError):
    """The explicit owned full-API helper/ABI provenance is unavailable or wrong."""


if not (sys.float_info.radix==2 and sys.float_info.mant_dig==53 and
        sys.float_info.max_exp==1024 and struct.calcsize('d')==8):
    raise RuntimeError('R3 requires an IEEE754 binary64 Python float host')


def _decompose(vector,name,read_bits):
    if not (type(vector) is list or type(vector) is tuple):
        raise R3InputError(name+' must be a literal list/tuple of exactly three builtin floats')
    snapshot=tuple(vector)
    if len(snapshot)!=3:
        raise R3InputError(name+' must contain exactly three builtin floats')
    terms=[]
    for index,value in enumerate(snapshot):
        if type(value) is not float:
            raise R3InputError(name+' entry '+str(index)+' is not a literal builtin float')
        # Proper full-C-API helper copies header-defined float storage to an
        # integer, without PyFloat_AsDouble, comparison or FP environment edits.
        bits=read_bits(value)
        exponent=(bits>>52)&0x7ff
        fraction=bits&((1<<52)-1)
        if exponent==0x7ff:
            raise R3InputError(name+' entry '+str(index)+' is nonfinite')
        if exponent==0:
            significand=fraction;power=-1074
        else:
            significand=(1<<52)|fraction;power=exponent-1075
        if bits>>63:significand=-significand
        terms.append((significand,power))
    return terms


def _rounded_shift(integer,shift):
    """Nearest-even nonnegative integer /2**shift, with exact integer remainder."""
    if shift<=0:return integer<<(-shift)
    quotient,remainder=divmod(integer,1<<shift)
    half=1<<(shift-1)
    if remainder>half or (remainder==half and quotient&1):quotient+=1
    return quotient


def _from_bits(bits):
    return struct.unpack('>d',bits.to_bytes(8,'big'))[0]


def _evaluate(a,b,read_bits):
    """Return exact-products/sum rounded ONCE to nearest-even binary64.

    Exact zero is +0.0. Nonzero underflow retains sign, including -0.0.
    Finite individual products may overflow ordinary floats: exact cancellation
    is supported. A nonfinite correctly rounded final result raises R3ResultError.
    No caller/global error, fenv, library, thread or rounding setting is changed.
    """
    left=_decompose(a,'a',read_bits);right=_decompose(b,'b',read_bits)
    products=[(x*y,px+py) for (x,px),(y,py) in zip(left,right) if x and y]
    if not products:return _from_bits(0)
    power=min(p for value,p in products)
    total=sum(value<<(p-power) for value,p in products)
    if total==0:return _from_bits(0)
    sign=(1<<63) if total<0 else 0
    integer=abs(total)
    exponent=integer.bit_length()-1+power
    if exponent < -1022:
        units=_rounded_shift(integer,-(power+1074))
        # At most the minimum normal can be reached from this branch.
        if units>(1<<52):raise AssertionError('Internal subnormal rounding invariant')
        return _from_bits(sign|units)
    shift=integer.bit_length()-53
    significand=_rounded_shift(integer,shift)
    rounded_power=power+shift
    if significand==(1<<53):
        significand>>=1;rounded_power+=1
    unbiased=rounded_power+52
    if unbiased>1023:
        raise R3ResultError('Correctly rounded R3 result would be nonfinite')
    if not ((1<<52)<=significand<(1<<53) and -1022<=unbiased<=1023):
        raise AssertionError('Internal normal rounding invariant')
    fraction=significand-(1<<52)
    return _from_bits(sign|((unbiased+1023)<<52)|fraction)


class _R3Component:
    __slots__=('_read_bits','helper_provenance')
    def __init__(self,module,receipt):
        self._read_bits=module.float_bits
        self.helper_provenance=receipt
    def __call__(self,a,b):return _evaluate(a,b,self._read_bits)


def load_r3_component(helper,build_receipt):
    """Explicitly opt into one owned CPython full-API helper, never install it.

    This is NOT Stable ABI. No import-time compilation, guessed offsets,
    ctypes object-memory reads, unsafe struct fallback or global configuration.
    Caller must build the supplied C source with this interpreter's headers.
    """
    def sha(path):
        with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    if sys.implementation.name!='cpython':raise R3DependencyError('CPython full API required')
    helper=Path(helper);receipt=json.loads(Path(build_receipt).read_text())
    if receipt.get('schema')!='owned-CPython-R3-bitcopy-build-v1':raise R3DependencyError('Explicit helper build receipt required')
    if (receipt.get('SOABI')!=sysconfig.get_config_var('SOABI') or
        receipt.get('EXT_SUFFIX')!=sysconfig.get_config_var('EXT_SUFFIX') or
        receipt.get('api')!='CPython full C API; not Stable ABI'):
        raise R3DependencyError('CPython full-API helper ABI mismatch')
    include=Path(sysconfig.get_path('include'))
    required_headers={str(include/'Python.h'),str(include/'cpython/floatobject.h')}
    if type(receipt.get('actual_header_sha256')) is not dict or set(receipt['actual_header_sha256'])!=required_headers:
        raise R3DependencyError('Both exact actual CPython header pins are required')
    if receipt['library_sha256']!=sha(helper):raise R3DependencyError('Helper binary hash mismatch')
    if receipt['source_sha256']!=sha(Path(__file__).with_name('_r3_bitcopy.c')):raise R3DependencyError('Helper source hash mismatch')
    for path,expected in receipt['actual_header_sha256'].items():
        if sha(path)!=expected:raise R3DependencyError('Actual CPython build header changed')
    spec=importlib.util.spec_from_file_location('_r3_bitcopy',helper)
    if spec is None or spec.loader is None:raise R3DependencyError('Cannot load explicit owned helper')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    info=module.api_info()
    if (info['compiled_Python_version']!=sys.version.split()[0] or info['sizeof_double']!=8 or
        info['api']!='CPython full C API; not Stable ABI'):
        raise R3DependencyError('Header-defined helper build identity mismatch')
    receipt['runtime_api_info']=info
    return _R3Component(module,receipt)
