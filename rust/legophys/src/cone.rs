//! The step of soft.rs with load and friction in one cone, by an interior point method: a jam, where each of the two
//! needs the other, comes about within one solve.
//!
//! A contact's impulse is r = (load p, friction f) with |f| <= mu p. Its springs give z = (push - w v along the normal,
//! held - w v across it), and r - z = W y, where W holds the springs' weights and y, a speed, lies in the dual cone:
//! y along the normal >= mu |y across|, with r . y = 0. Taken alone that law lifts a sliding contact by mu times its
//! slip. The push is therefore lowered by just that much (de Saxce), with the slip of the step before.
//!
//! Vectors have three numbers along the axes. Contacts with a reach against twisting and rolling (`Spot::reach`) have
//! three more, for turning times that reach: so sliding, twisting and rolling draw on one friction.
//!
//! In each step every contact moves its r and its y as far as their cones allow, so that only the speeds are shared and
//! no contact holds up another. What is then missing from r - z = W y is part of the next step.
//!
//! That way is quick but has no guarantee. A solve that does not settle is done again with slips that stay, and if even
//! that does not, by `descend`, which has a guarantee.
use crate::sparse::{Six, Symbolic};
use crate::soft::{cross, gather, reached, times, Cost, Law, Path, Problem, Push, Spot, Turn, S, T, ZERO};
use std::array::from_fn;
use std::ops::Range;
use std::time::Instant;

/// Friction coefficients below this count as this: the cone must have an inside.
const LEAST_MU: f64 = 1e-3;
/// Steps before the slips begin to follow.
const FAR_OFF: usize = 3;
/// Speed (mm/s) by which a contact that holds may still yield because the cone's sides are rounded.
const ROUNDING: f64 = 0.01;
/// How many times stricter contacts of the hand are than others about impulses that no contact can give.
const HAND: f64 = 100.;

#[inline(always)]
fn dot<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    let mut sum = 0.;
    for k in 0..D {
        sum += a[k] * b[k];
    }
    sum
}

/// The part along the axes; the part for turning, 0 without one; and both together.
#[inline(always)]
fn upper<const D: usize>(x: &[f64; D]) -> T {
    [x[0], x[1], x[2]]
}

#[inline(always)]
fn lower<const D: usize>(x: &[f64; D]) -> T {
    from_fn(|k| if D == 6 { x[k + D - 3] } else { 0. })
}

#[inline(always)]
fn join<const D: usize>(a: &T, b: &T) -> [f64; D] {
    from_fn(|k| if k < 3 { a[k] } else { b[k - 3] })
}

/// A contact; `D` is 6 with a reach, else 3.
#[derive(Clone, Copy)]
struct Point<const D: usize> {
    at: T,
    n: [f64; D],
    reach: [f64; 2],
    mu: f64,
    firm: f64,
    soft: f64,
    push: f64,
    held: [f64; D],
    v: [f64; D],
    slip: f64,
    /// Impulse, and the dual speed.
    p: f64,
    f: [f64; D],
    s: f64,
    t: [f64; D],
    /// Of this step: impulse at no change of speed, and the stiffness as in `Push`.
    aim: (f64, [f64; D]),
    d: [f64; D],
    along: f64,
    slide: f64,
    twist: f64,
    across: f64,
    given: [f64; D],
}

impl<const D: usize> Default for Point<D> {
    fn default() -> Self {
        let o = [0.; D];
        Point { at: [0.; 3], n: o, reach: [0.; 2], mu: 0., firm: 0., soft: 0., push: 0., held: o, v: o, slip: 0., p: 0., f: o, s: 0., t: o, aim: (0., o), d: o, along: 0., slide: 0., twist: 0., across: 0., given: o }
    }
}

/// Share of the way from inside the cone |b| <= a along (da, db) at which it is left; infinite if it is not.
fn room<const D: usize>(a: f64, b: &[f64; D], da: f64, db: &[f64; D]) -> f64 {
    // x t^2 + 2 y t + z = 0 with z > 0: the smallest root above 0.
    let (x, y, z) = (da * da - dot(db, db), a * da - dot(b, db), (a * a - dot(b, b)).max(0.));
    let inner = y * y - x * z;
    if inner < 0. || (y >= 0. && x >= 0.) {
        return f64::INFINITY;
    }
    let root = inner.sqrt();
    let t = if y <= 0. { z / (root - y) } else { (y + root) / -x };
    if t >= 0. { t } else { f64::INFINITY }
}

/// Move by `far` of the way, at most the whole, and never by rounding across the side of the cone |b| <= scale a.
fn walk<const D: usize>(a: &mut f64, b: &mut [f64; D], da: f64, db: &[f64; D], scale: f64, far: f64) {
    let mut far = far.min(1.);
    for _ in 0..60 {
        let (x, y) = (*a + far * da, from_fn(|k| b[k] + far * db[k]));
        if x * scale > dot(&y, &y).sqrt() {
            (*a, *b) = (x, y);
            return;
        }
        far *= 0.5;
    }
}

impl<const D: usize> Point<D> {
    /// A contact whose bodies move against each other by `r`, at the common origin.
    fn of(s: &Spot, r: &S, law: &Law) -> Self {
        let w = law.weight * s.stiff;
        let along = dot(&s.normal, &s.impulse);
        // Damping counts in full only for what touches already; elsewhere it must not act before the gap is closed.
        let firm = w + s.damp;
        let closing = if along > 0. { w } else { firm };
        // A load that is remembered yields to a hair's gap as slowly as it grows from overlap: at the full pace the load
        // of a piece on few points jumps between them in every step, and it never comes to rest.
        let pace = if s.gap > 0. && !(along > 0. && s.gap < law.hair) { law.step } else { law.step + law.ease };
        let push = law.keep * along.max(0.) - if s.gap > 0. { closing } else { w } * s.gap / pace;
        let turning = if D == 6 { reached(&s.normal, &s.reach.map(|x| if x > 0. { 1. / x } else { 0. }), &s.couple) } else { [0.; 3] };
        let held = join(&from_fn(|k| s.impulse[k] - along * s.normal[k]), &turning);
        let mut c = Point { at: s.at, n: join(&s.normal, &[0.; 3]), reach: s.reach, mu: s.mu.max(LEAST_MU), firm, soft: w, push, held, ..Point::default() };
        c.v = c.felt(r);
        c
    }

    /// Speed at the point, and of turning times the reach, if the bodies move against each other by `r`.
    #[inline(always)]
    fn felt(&self, r: &S) -> [f64; D] {
        let spin = lower(r);
        let t = cross(&spin, &self.at);
        let turning = if D == 6 { reached(&upper(&self.n), &self.reach, &spin) } else { [0.; 3] };
        join(&[r[0] + t[0], r[1] + t[1], r[2] + t[2]], &turning)
    }

    /// Speed along the normal and across it.
    #[inline(always)]
    fn split(&self, v: &[f64; D]) -> (f64, [f64; D]) {
        let along = dot(&self.n, v);
        (along, from_fn(|k| v[k] - along * self.n[k]))
    }

    #[inline(always)]
    fn pushed(&self) -> Push {
        let turn = if D == 6 {
            let n = upper(&self.n);
            Some(Turn { pull: reached(&n, &self.reach, &lower(&self.aim.1)), d: reached(&n, &self.reach, &lower(&self.d)), reach: self.reach })
        } else {
            None
        };
        Push { pull: from_fn(|k| self.aim.0 * self.n[k] + self.aim.1[k]), n: upper(&self.n), along: self.along - self.across, d: upper(&self.d), slide: self.slide, twist: self.twist, across: self.across, turn }
    }

    /// What the springs give at the present speed, less the lift that the slip would add.
    fn springs(&self) -> (f64, [f64; D]) {
        let (along, v) = self.split(&self.v);
        (self.push - self.firm * (along + self.mu * self.slip), from_fn(|k| self.held[k] - self.soft * v[k]))
    }
    /// The slip that goes with the load: what of the springs' pull friction cannot hold. Only `share` of the way there,
    /// or it swings back and forth between contacts.
    fn follow(&mut self, share: f64) {
        let last = self.slip;
        self.slip = last + share * (self.slip_now() - last);
    }
    fn slip_now(&self) -> f64 {
        let (along, v) = self.split(&self.v);
        let q: [f64; D] = from_fn(|k| self.held[k] - self.soft * v[k]);
        (dot(&q, &q).sqrt() - self.mu * (self.push - self.firm * along).max(0.)).max(0.) / self.soft
    }
    /// The dual speed that fits an impulse.
    fn dual(&self, p: f64, f: &[f64; D]) -> (f64, [f64; D]) {
        let (x, q) = self.springs();
        ((p - x) / self.firm, from_fn(|k| (f[k] - q[k]) / self.soft))
    }

    /// The impulse at the present speed: the springs' answer, moved to the nearest place in the cone, nearest as the
    /// springs measure it. It is the slope of a convex function of the speed. Sets `aim` to it and the stiffness to its
    /// own slope.
    fn project(&mut self) {
        let (x, q) = self.springs();
        let (mu, firm, soft) = (self.mu, self.firm, self.soft);
        let size = dot(&q, &q).sqrt();
        (self.along, self.slide, self.twist, self.across) = (0., 0., 0., 0.);
        self.d = [0.; D];
        self.aim = if size <= mu * x {
            (self.along, self.across) = (firm, soft);
            (x, q)
        } else if -x / firm >= mu * size / soft {
            (0., [0.; D])
        } else {
            let whole = 1. / firm + mu * mu / soft;
            let p = (x / firm + mu * size / soft) / whole;
            self.d = q.map(|k| k / size);
            (self.along, self.twist, self.across) = (1. / whole, mu / whole, mu * p * soft / size);
            self.slide = mu * mu / whole - self.across;
            (p, self.d.map(|k| k * mu * p))
        };
    }

    /// Begin at the nearest impulse in the cone, moved inside.
    fn begin(&mut self, inside: f64) {
        self.project();
        (self.p, self.f) = self.aim;
        self.p += inside;
        (self.s, self.t) = self.dual(self.p, &self.f);
    }

    /// Move towards the forecast (p, f) and the dual speed that fits it, `hold` short of the cones' sides.
    fn advance(&mut self, p: f64, f: &[f64; D], hold: f64) {
        let mu = self.mu;
        let (s, t) = self.dual(p, f);
        let (dp, df): (f64, [f64; D]) = (p - self.p, from_fn(|k| f[k] - self.f[k]));
        let (ds, dt): (f64, [f64; D]) = (s - self.s, from_fn(|k| t[k] - self.t[k]));
        // Both by the same share, or one reaches its side while the other is still far from it.
        let far = (1. - hold) * room(self.p * mu, &self.f, dp * mu, &df).min(room(self.s / mu, &self.t, ds / mu, &dt));
        walk(&mut self.p, &mut self.f, dp, &df, mu, far);
        walk(&mut self.s, &mut self.t, ds, &dt, 1. / mu, far);
    }

    /// Prepare a step towards r o y = `product`, or towards `shrink` of what this contact has if that is more: one that
    /// lags behind the others would run into the side of its cone and stay there.
    fn prepare(&mut self, product: f64, shrink: f64) {
        let mu = self.mu;
        let product = product.max(shrink * (self.s * self.p + dot(&self.t, &self.f)));
        // In both, the cone is |b| <= a: a = mu p, b = f and a = s / mu, b = t. (Their product is that of r and y.)
        let (ra, ya) = (mu * self.p, self.s / mu);
        let inside = |a: f64, b: &[f64; D]| { let b = dot(b, b).sqrt(); ((a - b) * (a + b)).max(1e-20 * a * a).max(1e-40) };
        let (rr, yy) = (inside(ra, &self.f), inside(ya, &self.t));
        let (r, y) = (rr.sqrt(), yy.sqrt());
        let size = y / r;
        // Nesterov and Todd's H = size (2 g g' - J) with H r = y.
        let both = (ya * ra + dot(&self.t, &self.f)) / (r * y);
        let half = 1. / (2. * (1. + both.max(0.))).sqrt();
        let across: [f64; D] = from_fn(|k| (self.t[k] / y - self.f[k] / r) * half);
        let g = dot(&across, &across).sqrt();
        self.d = if g > 1e-12 { across.map(|k| k / g) } else { [0.; D] };
        let g = if g > 1e-12 { g } else { 0. };
        // 1/W + H in the plane of the normal and d, and inverted.
        let a = 1. / self.firm + size * mu * mu * (1. + 2. * g * g);
        let b = 2. * size * mu * (1. + g * g).sqrt() * g;
        let side = 1. / self.soft + size;
        let c = side + 2. * size * g * g;
        // a c - b b without its cancelling part.
        let det = c / self.firm + size * mu * mu * ((1. + 2. * g * g) / self.soft + size);
        self.along = c / det;
        self.twist = -b / det;
        self.across = 1. / side;
        self.slide = a / det - self.across;
        // Aim of the step where no speed changes: towards the product, and what is missing from r - z = W y.
        let (s, t) = self.dual(self.p, &self.f);
        let x = mu * (product * ra / rr - ya) + self.s - s;
        let z: [f64; D] = from_fn(|k| -product * self.f[k] / rr - t[k]);
        let (dp, df) = self.stiff(x, &z);
        self.aim = (self.p + dp, from_fn(|k| self.f[k] + df[k]));
    }

    /// Stiffness times a speed (along, across).
    fn stiff(&self, x: f64, z: &[f64; D]) -> (f64, [f64; D]) {
        let d = dot(&self.d, z);
        (self.along * x + self.twist * d, from_fn(|k| self.across * z[k] + (self.slide * d + self.twist * x) * self.d[k]))
    }

    /// What `descend` needs of the contact at `v` + `far` times `dv`: how much its impulse gives along `dv`, and how
    /// fast that falls with `far`.
    fn slope(&mut self, v: &S, dv: &S, far: f64) -> (f64, f64) {
        self.v = from_fn(|k| v[k] + far * dv[k]);
        self.project();
        let (along, across) = self.split(&from_fn(|k| dv[k]));
        let (dp, df) = self.stiff(along, &across);
        (self.aim.0 * along + dot(&self.aim.1, &across), dp * along + dot(&df, &across))
    }

    /// The impulse after a change `dv` of the speed at the point, if the contact goes on as it is.
    fn foresee(&mut self, dv: &[f64; D]) {
        let (along, across) = self.split(dv);
        let (dp, df) = self.stiff(along, &across);
        self.given = from_fn(|k| (self.aim.0 - dp) * self.n[k] + self.aim.1[k] - df[k]);
    }

    /// By how much the impulse foreseen pulls or its friction exceeds what its load allows, and how far it is from the
    /// one that the contact gives at its present speed, as speed.
    fn foresaw(&self) -> (f64, f64) {
        let (p, f) = self.split(&self.given);
        let off: [f64; D] = from_fn(|k| f[k] - self.aim.1[k]);
        (self.excess(p, &f), (dot(&off, &off) + (p - self.aim.0).powi(2)).sqrt() / self.soft)
    }

    /// By how much an impulse pulls, or its friction exceeds what its load allows. Contacts of the hand (those with a
    /// reach) count `HAND` times: a pull there looks like a second jaw that presses from behind.
    fn excess(&self, p: f64, f: &[f64; D]) -> f64 {
        (dot(f, f).sqrt() - self.mu * p).max(-p) * if D == 6 { HAND } else { 1. }
    }

    /// Take on the change `r` of the bodies' speeds. Returns the squares of the change of speed at the point and of how far
    /// its impulse is from the one it moves to in its cone, as speed; and by how much the impulse pulls, or its friction
    /// exceeds what its load allows.
    fn take(&mut self, r: &S, hold: f64) -> (f64, f64, f64) {
        let dv = self.felt(r);
        let (along, across) = self.split(&dv);
        let (dp, df) = self.stiff(along, &across);
        let (p, f): (f64, [f64; D]) = (self.aim.0 - dp, from_fn(|k| self.aim.1[k] - df[k]));
        self.given = from_fn(|k| p * self.n[k] + f[k]);
        (0..D).for_each(|k| self.v[k] += dv[k]);
        self.advance(p, &f, hold);
        let left: [f64; D] = from_fn(|k| f[k] - self.f[k]);
        let missed = dot(&left, &left) + (p - self.p) * (p - self.p);
        (dot(&dv, &dv), missed / (self.soft * self.soft), self.excess(p, &f))
    }

    fn end(&self, s: &mut Spot) {
        // Remembered is the load of the spring at the speed that came out. The solver's own is off by what its slip is off,
        // and by what it has not settled, and a contact that remembered that would sink by as much in every tick. Only a
        // load that comes from the rounding of the cone's side stays: it may be all that carries a light piece.
        let along = dot(&self.n, &self.v);
        let spring = (self.push - self.firm * along).max(0.);
        let load = spring.max(self.p.min(spring + self.firm * ROUNDING));
        // What damping gives is not remembered: it would add up instead of calming anything.
        let load = (load + s.damp * along).clamp(0., 2. * load);
        // Nor the friction that only the damping's load has held: it must fit the load it is remembered with.
        let part = (self.mu * load / dot(&self.f, &self.f).sqrt().max(1e-30)).min(1.);
        let f: [f64; D] = self.f.map(|k| part * k);
        s.kept = from_fn(|k| load * self.n[k] + f[k]);
        s.impulse = upper(&self.given);
        (s.kept_couple, s.couple) = (s.reached(&lower(&f)), s.reached(&lower(&self.given)));
    }
}

/// The contacts of all pairs, those with a reach apart from the others, and where each pair's are.
#[derive(Clone)]
struct Contacts {
    plain: Vec<Point<3>>,
    wide: Vec<Point<6>>,
    runs: Vec<(bool, Range<usize>)>,
}

/// Do something with every contact, or with those of one pair as a slice.
macro_rules! each {
    ($all:expr, $c:ident => $do:expr) => {{
        $all.plain.iter_mut().for_each(|$c| $do);
        $all.wide.iter_mut().for_each(|$c| $do);
    }};
}
macro_rules! of_pair {
    ($all:expr, $pair:expr, $points:ident => $do:expr) => {{
        let (wide, run) = $all.runs[$pair].clone();
        if wide {
            let $points = &mut $all.wide[run];
            $do
        } else {
            let $points = &mut $all.plain[run];
            $do
        }
    }};
}

/// Steps that Newton's method may take where the quick way has not settled.
const DESCENT: usize = 48;
/// Further steps that slips which follow may take until the change is small enough: often it nearly is, and to begin
/// again takes longer.
const LONGER: usize = 8;

/// A step that is not finite must not be taken: the largest change of speed does not tell, for `max` passes over NaN.
fn finite(du: &[S]) -> bool {
    du.iter().flatten().all(|x| x.is_finite())
}

impl Problem {
    fn contacts(&self, u: &[S], law: &Law) -> Contacts {
        let mut all = Contacts { plain: Vec::with_capacity(self.spots.len()), wide: Vec::new(), runs: Vec::with_capacity(self.pairs.len()) };
        for pair in &self.pairs {
            let (r, spots) = (self.between(pair, u), &self.spots[pair.spots.clone()]);
            let wide = spots.iter().any(|s| s.reach[0] > 0.);
            let from = if wide { all.wide.len() } else { all.plain.len() };
            if wide {
                all.wide.extend(spots.iter().map(|s| Point::of(s, &r, law)));
            } else {
                all.plain.extend(spots.iter().map(|s| Point::of(s, &r, law)));
            }
            all.runs.push((wide, from..from + spots.len()));
        }
        all
    }

    /// Mass times what is missing to the speeds without contacts, and all contacts' pulls and stiffnesses.
    fn assemble(&self, u: &[S], all: &mut Contacts, order: &Symbolic, h: &mut [Six], g: &mut [S]) {
        h.fill(ZERO);
        for i in 0..u.len() {
            let off: S = from_fn(|k| self.free[i][k] - u[i][k]);
            g[i] = times(&self.mass[i], &off);
            h[order.at(i, i).0] = self.mass[i];
        }
        for (k, pair) in self.pairs.iter().enumerate() {
            let (from, speed) = (pair.spots.start, if pair.drag.is_some() { self.between(pair, u) } else { [0.; 6] });
            of_pair!(all, k, points => gather(pair, &speed, |i| points[i - from].at, u.len() - 1, order, h, g, |i| points[i - from].pushed()));
        }
    }

    /// The sure way: Newton's method with a line search. For given slips the equations are the slope of a convex
    /// function, and every step goes down on it; its impulses never leave the cones, so whatever comes out cannot pull.
    /// It takes more steps than the quick way where many contacts change between holding, sliding and open.
    fn descend(&self, all: &mut Contacts, path: &Path, u: &mut [S], order: &Symbolic, cost: &mut Cost) {
        let n = u.len();
        let (mut h, mut g) = (vec![ZERO; order.blocks()], vec![[0.; 6]; n]);
        let (mut x, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        // Of every spot: speed at the start of a step, and its change.
        let (mut from, mut dv) = (vec![[0.; 6]; self.spots.len()], vec![[0.; 6]; self.spots.len()]);
        each!(all, c => c.project());
        for _ in 0..DESCENT {
            cost.steps += 1;
            self.assemble(u, all, order, &mut h, &mut g);
            order.factor(&mut h);
            (0..n).for_each(|i| x[order.place(i)] = g[i]);
            order.solve(&h, &mut x);
            (0..n).for_each(|i| du[i] = x[order.place(i)]);
            if !finite(&du) {
                break;
            }
            // Slope of the function on the way along du: a line from the masses, and what the contacts give.
            let (mut a, mut b) = (0., 0.);
            for i in 0..n {
                let off: S = from_fn(|k| u[i][k] - self.free[i][k]);
                a += dot(&du[i], &times(&self.mass[i], &off));
                b += dot(&du[i], &times(&self.mass[i], &du[i]));
            }
            for (k, pair) in self.pairs.iter().enumerate() {
                let r = self.between(pair, &du);
                if pair.drag.is_some() {
                    let slowed = pair.dragged(&lower(&r));
                    a += dot(&slowed, &lower(&self.between(pair, u)));
                    b += dot(&slowed, &lower(&r));
                }
                of_pair!(all, k, points => for (c, i) in points.iter_mut().zip(pair.spots.clone()) {
                    from[i] = join(&upper(&c.v), &lower(&c.v));
                    let x = c.felt(&r);
                    dv[i] = join(&upper(&x), &lower(&x));
                    c.foresee(&x);
                });
            }
            let mut slope = |far: f64| {
                let (mut s, mut ds) = (a + b * far, b);
                for (k, pair) in self.pairs.iter().enumerate() {
                    of_pair!(all, k, points => for (c, i) in points.iter_mut().zip(pair.spots.clone()) {
                        let (gives, falls) = c.slope(&from[i], &dv[i], far);
                        s -= gives;
                        ds += falls;
                    });
                }
                (s, ds)
            };
            // At the start of the way it is what is missing to balance, along du, and that is already known.
            let first: f64 = (0..n).map(|i| dot(&du[i], &g[i])).sum::<f64>().abs();
            let (mut low, mut high, mut far, mut at) = (0f64, f64::INFINITY, 1f64, f64::NAN);
            // The whole step balances exactly, with the impulses that the contacts foresaw. Where these are also what the
            // contacts give at its end, nothing is left to do.
            let (s, ds) = slope(1.);
            let (mut wrong, mut missed) = (0f64, 0f64);
            each!(all, c => { let (a, b) = c.foresaw(); (wrong, missed) = (wrong.max(a), missed.max(b)); });
            if wrong < path.neat && missed < path.settled {
                (0..n).for_each(|i| (0..6).for_each(|k| u[i][k] += du[i][k]));
                each!(all, c => (c.p, c.f) = c.aim);
                let largest = dv.iter().map(|v| dot(v, v)).fold(0., f64::max).sqrt();
                (cost.change, cost.missed, cost.wrong) = (largest, missed, wrong);
                return;
            }
            let mut slope = |far: f64| {
                let (mut s, mut ds) = (a + b * far, b);
                for (k, pair) in self.pairs.iter().enumerate() {
                    of_pair!(all, k, points => for (c, i) in points.iter_mut().zip(pair.spots.clone()) {
                        let (gives, falls) = c.slope(&from[i], &dv[i], far);
                        s -= gives;
                        ds += falls;
                    });
                }
                (s, ds)
            };
            let mut known = Some((s, ds));
            for _ in 0..30 {
                at = far;
                let (s, ds) = known.take().unwrap_or_else(|| slope(far));
                if s.abs() <= 0.1 * first {
                    break;
                }
                if s > 0. { high = far } else { low = far }
                let next = far - s / ds;
                far = if next > low && next < high { next } else if high.is_finite() { 0.5 * (low + high) } else { 2. * far };
            }
            if at != far {
                slope(far);
            }
            (0..n).for_each(|i| (0..6).for_each(|k| u[i][k] += far * du[i][k]));
            let largest = dv.iter().map(|v| dot(v, v)).fold(0., f64::max).sqrt();
            (cost.change, cost.missed, cost.wrong) = (largest * far, 0., 0.);
            // Only where nothing moves any more: to end here, short of a whole step that will do, leaves the impulses out of
            // balance, by most for light pieces.
            if largest < 1e-3 * path.settled {
                break;
            }
        }
        each!(all, c => {
            (c.p, c.f) = c.aim;
            c.given = from_fn(|k| c.p * c.n[k] + c.f[k]);
        });
    }

    /// Improve the speeds `u`, and leave in every spot the impulse that they contain.
    pub fn solve(&mut self, law: &Law, path: &Path, u: &mut [S], order: &Symbolic) -> Cost {
        let clock = Instant::now();
        let mut cost = Cost::default();
        let mut all = self.contacts(u, law);
        each!(all, c => c.follow(1.));
        let (first, begun) = (all.clone(), u.to_vec());
        if !self.approach(&mut all, path, path.near, true, u, order, &mut cost) && path.sure {
            // The slips have led each other round in circles. With slips that stay the problem is convex and settles:
            // first with those of the start, then with those that go with the answer.
            all = first;
            u.copy_from_slice(&begun);
            for round in 0..path.rounds {
                // Halfway only from the third on, or two contacts may swing against each other.
                each!(all, c => c.follow(if round < 2 { 1. } else { 0.5 }));
                let (from, before) = (all.clone(), u.to_vec());
                let near = if round == 0 { path.begin } else { path.near.min(0.1 * path.begin) };
                if !self.approach(&mut all, path, near, false, u, order, &mut cost) {
                    // Not even that has a guarantee; this has.
                    all = from;
                    u.copy_from_slice(&before);
                    self.descend(&mut all, path, u, order, &mut cost);
                }
                // A slip that is off by this much lets its contact yield, or lifts it, with the speed `off`.
                let mut off = 0f64;
                each!(all, c => off = off.max(c.mu * (c.slip_now() - c.slip).abs()));
                if round > 0 && off < path.agreed {
                    break;
                }
            }
        }
        if cost.wrong >= path.neat {
            // Near enough for the speeds, but some contact pulls, or holds more than its load allows. From here the sure way
            // is short, and its impulses are ones that contacts can give.
            self.descend(&mut all, path, u, order, &mut cost);
        }
        for (k, pair) in self.pairs.iter().enumerate() {
            of_pair!(all, k, points => points.iter().zip(&mut self.spots[pair.spots.clone()]).for_each(|(c, s)| c.end(s)));
        }
        cost.rest = clock.elapsed().as_secs_f64() * 1e6 - cost.assembly - cost.factor;
        cost
    }

    /// The quick way, from `near` on; the slips `follow` or stay. Whether it has settled.
    fn approach(&self, all: &mut Contacts, path: &Path, near: f64, follow: bool, u: &mut [S], order: &Symbolic, cost: &mut Cost) -> bool {
        let n = u.len();
        // Load and dual speed of a point come to the square of `speed`, mm/s, times its spring.
        let mut speed = near;
        each!(all, c => c.begin(c.soft * speed));
        let (mut h, mut g) = (vec![ZERO; order.blocks()], vec![[0.; 6]; n]);
        let (mut x, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        for step in 1..=path.steps + if follow { LONGER } else { 0 } {
            if step > path.steps && cost.change < path.loose && cost.missed < path.missed {
                return true;
            }
            cost.steps += 1;
            let began = Instant::now();
            each!(all, c => c.prepare(c.soft * speed * speed, path.shrink));
            self.assemble(u, all, order, &mut h, &mut g);
            cost.assembly += began.elapsed().as_secs_f64() * 1e6;
            let began = Instant::now();
            order.factor(&mut h);
            (0..n).for_each(|i| x[order.place(i)] = g[i]);
            order.solve(&h, &mut x);
            (0..n).for_each(|i| du[i] = x[order.place(i)]);
            cost.factor += began.elapsed().as_secs_f64() * 1e6;
            if !finite(&du) {
                // Contacts so near to the sides of their cones that the equations break down.
                cost.change = f64::INFINITY;
                return false;
            }
            let (mut largest, mut missed, mut wrong) = (0f64, 0f64, 0f64);
            for i in 0..n {
                (0..6).for_each(|k| u[i][k] += du[i][k]);
            }
            let last = speed <= path.least;
            speed = (speed * path.shrink.sqrt()).max(path.least);
            for (k, pair) in self.pairs.iter().enumerate() {
                let r = self.between(pair, &du);
                of_pair!(all, k, points => for c in points {
                    let (change, miss, excess) = c.take(&r, path.hold);
                    (largest, missed, wrong) = (largest.max(change), missed.max(miss), wrong.max(excess));
                    // The speeds of the first steps are far off, and slips that go after them take long to return.
                    if follow && step > FAR_OFF {
                        c.follow(path.share);
                    }
                });
            }
            // What the speeds contain that no contact may give: a pull, or more friction than its load allows.
            (cost.change, cost.missed, cost.wrong) = (largest.sqrt(), missed.sqrt(), wrong);
            if cost.change < path.settled && last && cost.missed < path.settled {
                return true;
            }
        }
        cost.change < path.loose && cost.missed < path.missed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(push: f64, held: T, v: T) -> Point<3> {
        Point { n: [0., 0., 1.], mu: 0.5, firm: 3., soft: 2., push, held, v, ..Point::default() }
    }

    /// Solve one contact at a fixed speed.
    fn settle(c: &mut Point<3>) {
        c.follow(1.);
        c.begin(1.);
        for k in 0..40 {
            c.prepare(10. * 0.3f64.powi(k), 0.1);
            let (p, f) = c.aim;
            c.advance(p, &f, 0.05);
            c.follow(1.);
        }
    }

    fn spot(at: T, normal: T, gap: f64) -> Spot {
        Spot { at, normal, gap, stiff: 1., mu: 0.5, impulse: [0.; 3], damp: 0., kept: [0.; 3], reach: [0.; 2], couple: [0.; 3], kept_couple: [0.; 3] }
    }

    fn body(m: f64, turn: f64) -> Six {
        from_fn(|i| from_fn(|j| if i != j { 0. } else if i < 3 { m } else { turn }))
    }

    const LAW: Law = Law { weight: 45., ease: 0.02, hair: 0.01, step: 0.002, keep: 1. };
    const PATH: Path = Path { begin: 10., near: 10., least: 1e-4, shrink: 0.1, share: 0.5, hold: 0.05, steps: 200, settled: 1e-6, sure: false, loose: 30., missed: 0., neat: 1., rounds: 2, agreed: 0. };

    /// Solve for a body, with the arm at rest beside it.
    fn solved(free: S, inertia: Six, spots: Vec<Spot>, path: Path) -> (Problem, S, Cost) {
        let mut u = vec![free, [0.; 6]];
        let pairs = vec![crate::soft::Pair { nodes: [crate::sparse::FIXED, 0], link: None, spots: 0..spots.len(), drag: None }];
        let mut p = Problem { mass: vec![inertia, body(100., 100.)], free: u.clone(), pairs, spots };
        let order = Symbolic::new(2, &p.joined());
        let cost = p.solve(&LAW, &path, &mut u, &order);
        (p, u[0], cost)
    }

    #[test]
    fn the_sure_way_pushes_only_and_finds_the_same_answer() {
        // A brick that lands turning and sliding on its four corners, which may also hold against twisting.
        for reach in [[0.; 2], [5., 0.]] {
            let spots = || (0..4).map(|i| Spot { reach, ..spot([if i % 2 == 0 { 8. } else { -8. }, if i < 2 { 4. } else { -4. }, -3.], [0., 0., 1.], 0.1 * i as f64) }).collect();
            let free = [300., -200., -900., 20., -35., 10.];
            let (_, quick, _) = solved(free, body(1., 30.), spots(), PATH);
            // One quick step does not do: the sure way takes over from the start.
            let (p, sure, cost) = solved(free, body(1., 30.), spots(), Path { steps: 1, sure: true, neat: 1e-9, ..PATH });
            assert!(cost.missed < 1e-6 && cost.change < 1e-2, "{cost:?}");
            for s in &p.spots {
                let across = (s.impulse[0].powi(2) + s.impulse[1].powi(2)).sqrt();
                assert!(s.impulse[2] >= 0. && across <= 0.5 * s.impulse[2] + 1e-9, "outside its cone: {:?}", s.impulse);
            }
            for (a, b) in quick.iter().zip(&sure) {
                // Slips that stay for a round are not quite those of the answer.
                assert!((a - b).abs() < 3., "{quick:?} against {sure:?}");
            }
        }
    }

    #[test]
    fn a_solve_whose_equations_break_down_goes_the_sure_way() {
        // A body whose mass is no longer positive in one direction of spin: no step of the quick way is finite.
        let spots = || vec![spot([0.; 3], [0., 0., 1.], 0.)];
        let mut mass = body(1., 30.);
        mass[5][5] = -1e9;
        let (p, u, cost) = solved([0., 0., -10., 0., 0., 0.], mass, spots(), Path { sure: true, ..PATH });
        assert!(u.iter().all(|x| x.is_finite()) && p.spots[0].impulse.iter().all(|x| x.is_finite()), "{u:?} {cost:?}");
    }

    #[test]
    fn a_solve_that_stops_early_leaves_no_contact_pulling() {
        // The same landing, stopped after few steps: near enough for the speeds, but not for every contact's impulse.
        let ends = |steps: usize, neat: f64| {
            let spots = (0..4).map(|i| spot([if i % 2 == 0 { 8. } else { -8. }, if i < 2 { 4. } else { -4. }, -3.], [0., 0., 1.], 0.1 * i as f64)).collect();
            let path = Path { steps, sure: true, loose: f64::INFINITY, missed: f64::INFINITY, neat, ..PATH };
            let (p, u, cost) = solved([300., -200., -900., 20., -35., 10.], body(1., 30.), spots, path);
            // The impulses are those that the speeds contain, also where the sure way has ended it.
            for (k, free) in [300., -200., -900.].iter().enumerate() {
                let given: f64 = p.spots.iter().map(|s| s.impulse[k]).sum();
                assert!((u[k] - free - given).abs() < 1e-6, "{steps} {neat}: {u:?} {given}");
            }
            let outside = |s: &Spot| (s.impulse[0].hypot(s.impulse[1]) - 0.5 * s.impulse[2]).max(-s.impulse[2]);
            (p.spots.iter().map(outside).fold(0., f64::max), cost.wrong)
        };
        let mut most = 0f64;
        for steps in 1..8 {
            let ((left, told), (none, _)) = (ends(steps, f64::INFINITY), ends(steps, 1e-3));
            assert!((left - told.max(0.)).abs() < 1e-6, "{steps}: {left} {told}");
            assert!(none < 1e-3 + 1e-9, "{steps}: {none}");
            most = most.max(left);
        }
        assert!(most > 1., "{most}");
    }

    #[test]
    fn a_pinch_with_reach_holds_a_piece_against_its_weight() {
        // Two points press a piece from both sides at z = 0; its weight hangs 20 mm to the side and turns it about x.
        let turned = |reach: [f64; 2], pressed: f64, push: f64| {
            let side = |up: f64| Spot { impulse: [pressed * up, 0., 0.], reach, mu: 1., ..spot([-4. * up, 0., 0.], [up, 0., 0.], 0.) };
            solved([0., 0., 0., push, 0., 0.], body(1., 30.), vec![side(1.), side(-1.)], PATH).1[3]
        };
        // Mere points let it swing, whatever they press; with reach the most torque is load times friction times reach.
        assert!((turned([0.; 2], 1000., 3.) - 3.).abs() < 1e-3);
        // Within a tick the springs yield: 30 x 3 against 30 + 2 x 45 x 5 x 5.
        assert!((turned([5., 0.], 1000., 3.) - 90. / 2280.).abs() < 1e-3);
        // Two loads of 1 at 5 mm hold a tenth of the turning impulse of 30 x 3.33.
        let left = turned([5., 0.], 1., 100. / 30.);
        assert!((left - 90. / 30.).abs() < 0.05, "{left}");
    }

    #[test]
    fn sliding_contact_keeps_the_load_of_its_spring() {
        let mut c = point(4., [0.; 3], [-10., 0., 0.]);
        settle(&mut c);
        assert!((c.p - 4.).abs() < 1e-6 && (c.f[0] - 2.).abs() < 1e-6, "{} {:?}", c.p, c.f);
    }

    #[test]
    fn a_wrong_slip_is_not_remembered_in_the_load() {
        // A point that holds still, solved with the slip of a fast slide: its load comes out too low.
        let mut c = point(4., [0.; 3], [0.; 3]);
        c.slip = 1.;
        c.project();
        (c.p, c.f) = c.aim;
        assert!(c.p < 3., "{}", c.p);
        let mut s = spot([0.; 3], [0., 0., 1.], 0.);
        c.end(&mut s);
        assert!((s.kept[2] - 4.).abs() < 1e-9, "{:?}", s.kept);
        // A load so small that it is only the rounding of the cone's side stays: it may be all that carries a light piece.
        let mut c = point(0., [0.; 3], [0.; 3]);
        (c.p, c.s) = (0.02, 0.007);
        c.end(&mut s);
        assert!((s.kept[2] - 0.02).abs() < 1e-9, "{:?}", s.kept);
        // Nor does a point that parts remember any.
        let mut c = point(-1., [0.; 3], [0.; 3]);
        settle(&mut c);
        c.end(&mut s);
        assert!(s.kept[2] < 1e-6, "{:?}", s.kept);
    }

    #[test]
    fn friction_that_only_damping_has_held_is_not_remembered() {
        // A point that closes fast: nearly all its load is damping's, and friction leans on that.
        let mut c = Point { firm: 103., soft: 3., held: [40., 0., 0.], v: [0., 0., -1.], ..point(4., [0.; 3], [0.; 3]) };
        settle(&mut c);
        let mut s = Spot { damp: 100., ..spot([0.; 3], [0., 0., 1.], 0.) };
        c.end(&mut s);
        assert!(c.p > 100. && (c.f[0] - 40.).abs() < 0.1, "{} {:?}", c.p, c.f);
        assert!((s.kept[2] - 7.).abs() < 0.1 && (s.kept[0] - 0.5 * s.kept[2]).abs() < 1e-6, "{:?}", s.kept);
    }

    #[test]
    fn sticking_contact_gives_what_its_springs_ask() {
        let mut c = point(4., [0.5, 0.2, 0.], [-0.1, 0., 0.]);
        settle(&mut c);
        assert!((c.p - 4.).abs() < 1e-6 && (c.f[0] - 0.7).abs() < 1e-6 && (c.f[1] - 0.2).abs() < 1e-6, "{} {:?}", c.p, c.f);
    }

    #[test]
    fn parting_contact_gives_nothing() {
        let mut c = point(-1., [0.; 3], [3., 0., 2.]);
        settle(&mut c);
        assert!(c.p.abs() < 1e-6 && dot(&c.f, &c.f) < 1e-10, "{} {:?}", c.p, c.f);
    }

    #[test]
    fn way_out_of_a_cone() {
        assert!((room(1., &[0.; 3], -1., &[0.; 3]) - 1.).abs() < 1e-12);
        assert!((room(1., &[0.; 3], 0., &[2., 0., 0.]) - 0.5).abs() < 1e-12);
        assert!((room(1., &[0.5, 0., 0.], 1., &[2., 0., 0.]) - 0.5).abs() < 1e-12);
        assert!(room(1., &[0.5, 0., 0.], 1., &[0.5, 0., 0.]).is_infinite());
    }
}
