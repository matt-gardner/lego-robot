"""Fixed CPU validation inputs/oracles, never production producer arithmetic."""
from decimal import Decimal,localcontext,Inexact,Rounded
from fractions import Fraction
import math
import random
import struct

SEED=0x5233
RANDOM_CASES=64


def bits(value):return struct.pack('>d',value).hex()


def fixtures():
    z=0.0;one=1.0;u=float.fromhex('0x0.0000000000001p-1022')
    n=float.fromhex('0x1p-1022');m=float.fromhex('0x1.fffffffffffffp1023')
    maxsub=float.fromhex('0x0.fffffffffffffp-1022')
    cases=[]
    def add(name,a,b,expected=None):cases.append(dict(name=name,a=a,b=b,expected=expected))
    add('exact_zero_positive',[z,z,z],[one,one,one],'0000000000000000')
    add('exact_zero_negative_inputs',[-z,-z,-z],[one,one,one],'0000000000000000')
    add('exact_cancel_signed_zero',[one,-one,-z],[one,one,one],'0000000000000000')
    add('small_integers',[1.,2.,3.],[4.,5.,6.],bits(32.))
    add('positive_normal',[.25,.5,1.],[2.,2.,2.],bits(3.5))
    add('negative_normal',[-.25,-.5,-1.],[2.,2.,2.],bits(-3.5))
    add('minimum_subnormal',[u,z,z],[one,one,one],'0000000000000001')
    add('negative_minimum_subnormal',[-u,z,z],[one,one,one],'8000000000000001')
    add('half_min_sub_even_zero',[u,z,z],[.5,one,one],'0000000000000000')
    add('negative_half_min_sub_signed_zero',[-u,z,z],[.5,one,one],'8000000000000000')
    add('one_and_half_min_sub_even_two',[u,z,z],[1.5,one,one],'0000000000000002')
    add('two_and_half_min_sub_even_two',[u,z,z],[2.5,one,one],'0000000000000002')
    add('below_half_min_sub',[u,z,z],[.25,one,one],'0000000000000000')
    add('far_underflow',[u,z,z],[u,one,one],'0000000000000000')
    add('negative_far_underflow',[-u,z,z],[u,one,one],'8000000000000000')
    add('maximum_subnormal',[maxsub,z,z],[one,one,one],bits(maxsub))
    add('minimum_normal',[n,z,z],[one,one,one],bits(n))
    add('midpoint_subnormal_to_normal',[n,u,z],[one,-.5,one],bits(n))
    add('below_midpoint_to_maxsub',[n,u,z],[one,-.75,one],bits(maxsub))
    add('normal_tie_even_one',[one,float.fromhex('0x1p-53'),z],[one,one,one],bits(one))
    add('normal_tie_odd_up',[one,float.fromhex('0x1p-52'),float.fromhex('0x1p-53')],
        [one,one,one],bits(float.fromhex('0x1.0000000000002p0')))
    add('addition_cancellation_large',[float.fromhex('0x1p100'),one,-float.fromhex('0x1p100')],
        [one,one,one],bits(one))
    add('exact_product_cancellation',[one+float.fromhex('0x1p-27'),-one,z],
        [one-float.fromhex('0x1p-27'),one,one],bits(-float.fromhex('0x1p-54')))
    add('finite_product_overflow_cancel_one',[m,m,one],[2.,-2.,one],bits(one))
    add('product_overflow_cancel_min_sub',[m,m,u],[m,-m,one],bits(u))
    add('maximum_finite',[m,z,z],[one,one,one],bits(m))
    add('below_overflow_midpoint',[m,float.fromhex('0x1p969'),z],[one,one,one],bits(m))
    add('overflow_midpoint',[m,float.fromhex('0x1p970'),z],[one,one,one],'overflow')
    add('above_overflow_midpoint',[m,float.fromhex('0x1.8p970'),z],[one,one,one],'overflow')
    add('negative_overflow',[-m,z,z],[2.,one,one],'overflow')
    add('mixed_exponent_signs',[float.fromhex('0x1p-500'),-float.fromhex('0x1p500'),.125],
        [float.fromhex('0x1p500'),float.fromhex('0x1p-500'),.25])
    add('exact_zero_after_huge_products',[m,-m,z],[m,m,one],'0000000000000000')
    assert len(cases)==32
    rng=random.Random(SEED)
    def finite():
        value=rng.getrandbits(64)
        if ((value>>52)&0x7ff)==0x7ff:value^=1<<52
        return struct.unpack('>d',value.to_bytes(8,'big'))[0]
    for i in range(RANDOM_CASES):add('fixed_bits_'+str(i),[finite() for _ in range(3)],[finite() for _ in range(3)])
    return cases


def decimal_oracle(a,b):
    # Any finite binary64 decimal expansion has scale at least -1074.
    # Products need scale >=-2148; even max magnitude plus min product has
    # <2800 significant decimal digits. Precision5000 with traps is exact here.
    with localcontext() as context:
        context.prec=5000;context.Emax=999999;context.Emin=-999999
        context.traps[Inexact]=True;context.traps[Rounded]=True
        total=sum((Decimal.from_float(x)*Decimal.from_float(y) for x,y in zip(a,b)),Decimal(0))
    if total==0:return 0.0
    result=float(total)
    if not math.isfinite(result):raise OverflowError('Oracle correctly rounded result nonfinite')
    return result


def fraction_oracle(a,b):
    total=sum((Fraction.from_float(x)*Fraction.from_float(y) for x,y in zip(a,b)),Fraction(0))
    if total==0:return 0.0
    try:result=float(total)
    except OverflowError:raise OverflowError('Oracle correctly rounded result nonfinite') from None
    if not math.isfinite(result):raise OverflowError('Oracle correctly rounded result nonfinite')
    return result
