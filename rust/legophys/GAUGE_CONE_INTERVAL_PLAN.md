# Frozen original Coulomb-cone gauge interval algebra —24scalar falsifiers

Status: METHOD/COHORT/WORK fixed BEFORE interval-solver implementation/execution.
Useful next bounded producing-layer mathematics: the audited both-sticking
internal force is NONUNIQUE, so do not regularize a singular7x7system or invent
one calibrated force. This phase implements only gauge FEASIBILITY intervals,
not a contact-force solution/World integration/spin policy or source adoption.
Prior force-root/physical failures and original auditserializationRED remain.

## Exact unchanged cone problem

Inputs are weak/strong tangent vectors w,s in an orthonormal tangent plane,
normal loads Lw,Ls, gauge tangent a and normal slope b. Gauge force family:
weak tangent=w+t*a, normal=Lw+b*t; strong tangent=s-t*a, normal=Ls-b*t.
No magnitude of t is prescribed or selected for dynamics. Return the complete
scalar feasible interval, EMPTY or NUMERIC_REJECT; endpoints retain open/closed
normal-domain semantics, infinities allowed as interval bounds. Originalmu1:

    Lw+b*t>0, Ls-b*t>0,
    ||w+t*a||<=Lw+b*t, ||s-t*a||<=Ls-b*t.

No cone/normal/force clipping, tolerance inflation, physical regularizer,
coefficient/geometry rewrite or approximate force-uniqueness claim.

First intersect STRICT positive-normal linear halfspaces. Then intersect with
quadratic inequalities Aw*t²+Bw*t+Cw<=0 and As*t²+Bs*t+Cs<=0:
A=|a|²-b² (shared), Bw=2(w dot a-Lw*b), Bs=-2(s dot a-Ls*b),
Cw=|w|²-Lw², Cs=|s|²-Ls². Squaring BEFORE retaining positive normals is WRONG.
Analytic real polynomial components: positiveA interval between roots;
negativeA outside roots (normal-positive domain eliminates spurious component);
exactA0 linear, exactB0 constant. NEVER epsilon-drop a small nonzero quadratic
coefficient or clamp discriminant/negative loads. D<0 means empty forA>0,
allreal forA<0. D0 gives singleton forA>0,allreal forA<0. Stable finite roots:
q=-0.5*(B+copysign(sqrt(D),B)), rootsq/A,C/q; zeroD handled separately.
Intersect components and merge exact touching/overlap intervals consistently
with endpoint closure. Convex SOC preimages should leave at mostONE component;
unresolved floating-point disjointness/nonfinite coefficients/roots =>explicit
NUMERIC_REJECT, not a repaired physical operator or hidden iterative fallback.

Rustcfg(test) standalone scalar module only, not called from any World/contact
solver. Exact sign/equality branches, no iterative root search or warm/rootseed.
All interval algorithms work only from these current scalar coefficients.
Source may use f64mul_add for ordinary arithmetic, no physical parameter change.

## Frozen complete24case population

Notation (w,Lw;s,Ls;a,b), tangent pairs written(x,y). Scalars native arbitrary
impulse units; direction may be unnormalized because t reparameterization does
not change the gauge family. Expected analytic intervals are verification-only.

1.center_tangent: (0,2;0,4;(1,0),0) =>[-2,2].
2.normal_only: (0,2;0,4;0,1) =>(-2,4).
3.parabolic_equal_slopes: (0,2;0,4;(1,0),1) =>[-1,2].
4.negative_quadratic: (0,2;0,4;(.6,0),.8) =>approximately[-10/7,20/7].
5.zero_gauge: (0,2;0,4;0,0) =>allreal, NOT unique force.
6.tangent_singleton: ((0,2),2;0,4;(1,0),0) =>{0}closed.
7.impossible_total_tangent: ((4,0),2;(4,0),4;(1,0),0) =>EMPTY.
8.negative_normal_squared_trap: (0,-2;0,4;0,0) =>EMPTY, despite squaredcones.
9.zero_total_normal: (0,0;0,0;(1,0),0) =>EMPTY(strictloadedbranch).
10.shifted_nonroot_cache: ((7,0),2;(-7,0),4;(1,0),0) =>[-9,-5].
11.negative_normal_slope: (0,2;0,4;0,-1) =>(-4,2).
12.perpendicular_singleton: ((2,0),2;0,4;(0,1),0) =>{0}closed.
13.linear_squared_trap: ((4,0),2;0,4;(1,0),1) =>EMPTY.
14.force_scale2: (0,4;0,8;(1,0),0) =>[-4,4].
15.gauge_reversal: case1witha=(-1,0) =>[-2,2].
16.tangent_basis_rotation: ((0,7),2;(0,-7),4;(0,1),0) =>[-9,-5].
17.role_exchange: ((-7,0),4;(7,0),2;(-1,0),0) =>[-9,-5].
18.tiny_positive_quadratic: (0,2;0,4;(1,0),1-2^-40), keepNONZEROA;
   exactinput-defined interval[-2/(1+b),4/(1+b)]near[-1,2].
19.tiny_negative_quadratic: same,b=1+2^-40; same endpointformula.
20.tiny_positive_discriminant: ((0,2-2^-40),2;0,4;(1,0),0), interval
   ±sqrt(4-(2-2^-40)^2); doNOTround it to singleton/empty.
21.nan_input: case1withw.x=NaN =>NUMERIC_REJECT before coefficient arithmetic.
22.coefficient_overflow: case1withw.x=1e308 =>NUMERIC_REJECT, no fallback/rootclip.
23.strict_normal_endpoint: (0,0;0,4;(1,0),1) =>(0,2].
24.strict_normal_only_endpoint: (0,0;0,4;0,1) =>(0,4).

All24must execute in one frozen native scalar cohort, new output; explicit
nonfinite/overflow rejections are expected safe classifications, not physical
force solves. No case dropped/retuned based on results. Cases18/19 exercise
smallA without topology/tolerance hacks;20smallD;6/12exact tangency;8/13squared
negative-load traps;23/24strict normal endpoint semantics.

## Independent verification and charged work

Report all input f64hex (includingNaN explicitly), result statuses, complete
interval/endpoints/openness, coefficient/root/intersection counts. Solve work:
input validation1; positive-normal domains2; coefficient assemblies2; each
polynomial classification1 and at mostONEsqrt/rootfactorization1; two interval
intersections2; exact convexity check1. Maximum12logical scalar units/case;
no equal-flop/time/nativePGS claim. No uncounted retries, newtons/bisection,
force/native candidate/map/World calls. Reject before malformed arithmetic.

Independent standard-library Python Decimal at128digits reconstructs EXACT
binary64 input values, forms cones/polynomial coefficients independently and
intersects strict domains/real polynomial components. It must not import or
call Rust/native interval solver or use its endpoints as seeds. Compare result
status, topology/open flags and finite endpoints within256eps*(1+|reference|),
except tinyD case20 uses512eps*(actual small endpoint scale) to prevent a false
singletonpass. Manual analytic expectations above also checked by oracle; they
are NOT solver operands. No physical bounds enlarged by comparison tolerance.

Any status/topology/control/work/endpoint/oracle mismatch =>aggregateRED;
preserve source/binary/all24reports/failure logs. Compile-only and pin complete
implementation BEFORE sole scalar cohort. Even24/24 would qualify only this
mathematical interval routine, not contact dynamics, general gauge families,
force uniqueness/calibration, original52task-slip repair or World integration.
