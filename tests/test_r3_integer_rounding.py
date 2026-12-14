"""Bounded INTEGER-only primitive checks. No extra float R3/operator/proof calls."""
import pytest
from so101.deterministic_r3 import _rounded_shift


@pytest.mark.parametrize('shift',range(-4,13))
def test_small_integer_domain_against_exhaustive_lattice_distance(shift):
    # Predeclared N=0..255, shifts-4..12. Search an entire independent candidate
    # lattice rather than duplicating quotient/remainder/half logic.
    for integer in range(256):
        if shift<0:
            expected=integer
            for _ in range(-shift):expected*=2
        else:
            denominator=1<<shift
            expected=min(range(257),key=lambda candidate:
                (abs(integer-candidate*denominator),candidate%2,candidate))
        assert _rounded_shift(integer,shift)==expected


@pytest.mark.parametrize('shift',[1,2,7,53,1074,4145])
def test_large_bounded_integer_tie_neighborhoods_by_distance(shift):
    denominator=1<<shift;half=denominator//2
    residues=sorted({v for v in (0,1,half-1,half,half+1,denominator-1) if 0<=v<denominator})
    quotients=(0,1,2,3,(1<<52)-1,1<<52,(1<<53)-1)
    for quotient in quotients:
        for remainder in residues:
            integer=quotient*denominator+remainder
            assert integer.bit_length()<=4198
            candidates=range(max(0,quotient-1),quotient+3)
            expected=min(candidates,key=lambda candidate:
                (abs(integer-candidate*denominator),candidate%2,candidate))
            assert _rounded_shift(integer,shift)==expected
