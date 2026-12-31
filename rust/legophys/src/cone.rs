//! The step of soft.rs with load and friction in one cone, by an interior point method: a jam, where each of the two
//! needs the other, comes about within one solve.
//!
//! A contact's impulse is r = (load p, friction f) with |f| <= mu p. Its springs give z = (push - w v along the normal,
//! held - w v across it), and r - z = W y, where W holds the springs' weights and y, a speed, lies in the dual cone:
//! y along the normal >= mu |y across|, with r . y = 0. Taken alone that law lifts a sliding contact by mu times its
//! slip. The push is therefore lowered by just that much (de Saxce), with the slip of the step before.
//!
//! In each step every contact moves its r and its y as far as their cones allow, so that only the speeds are shared and
//! no contact holds up another. What is then missing from r - z = W y is part of the next step.
//!
//! That way is quick but has no guarantee. A solve that does not settle is done again with slips that stay, and if even
//! that does not, by `descend`, which has a guarantee.
use crate::newton::{Six, Symbolic};
use crate::soft::{cross, dot, gather, times, Cost, Law, Path, Problem, Push, Spot, S, T, ZERO};
use std::time::Instant;

/// Friction coefficients below this count as this: the cone must have an inside.
const LEAST_MU: f64 = 1e-3;
/// Steps before the slips begin to follow.
const FAR_OFF: usize = 3;

#[derive(Clone, Copy, Default)]
struct Point {
    at: T,
    n: T,
    mu: f64,
    firm: f64,
    soft: f64,
    push: f64,
    held: T,
    v: T,
    slip: f64,
    /// Impulse, and the dual speed.
    p: f64,
    f: T,
    s: f64,
    t: T,
    /// Of this step: impulse at no change of speed, and the stiffness as in `Push`.
    aim: (f64, T),
    d: T,
    along: f64,
    slide: f64,
    twist: f64,
    across: f64,
    given: T,
}

/// Share of the way from inside the cone |b| <= a along (da, db) at which it is left; infinite if it is not.
fn room(a: f64, b: &T, da: f64, db: &T) -> f64 {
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
fn walk(a: &mut f64, b: &mut T, da: f64, db: &T, scale: f64, far: f64) {
    let mut far = far.min(1.);
    for _ in 0..60 {
        let (x, y) = (*a + far * da, std::array::from_fn(|k| b[k] + far * db[k]));
        if x * scale > dot(&y, &y).sqrt() {
            (*a, *b) = (x, y);
            return;
        }
        far *= 0.5;
    }
}

impl Point {
    /// What the springs give at the present speed, less the lift that the slip would add.
    fn springs(&self) -> (f64, T) {
        let along = dot(&self.n, &self.v);
        let q: T = std::array::from_fn(|k| self.held[k] - self.soft * (self.v[k] - along * self.n[k]));
        (self.push - self.firm * (along + self.mu * self.slip), q)
    }
    /// The slip that goes with the load: what of the springs' pull friction cannot hold. Only `share` of the way there,
    /// or it swings back and forth between contacts.
    fn follow(&mut self, share: f64) {
        let last = self.slip;
        self.slip = 0.;
        let (x, q) = self.springs();
        self.slip = last + share * ((dot(&q, &q).sqrt() - self.mu * x.max(0.)).max(0.) / self.soft - last);
    }
    /// The dual speed that fits an impulse.
    fn dual(&self, p: f64, f: &T) -> (f64, T) {
        let (x, q) = self.springs();
        ((p - x) / self.firm, std::array::from_fn(|k| (f[k] - q[k]) / self.soft))
    }

    /// Begin at the nearest impulse in the cone, moved inside.
    fn begin(&mut self, inside: f64) {
        self.follow(1.);
        let (x, q) = self.springs();
        let (mu, firm, soft) = (self.mu, self.firm, self.soft);
        let size = dot(&q, &q).sqrt();
        (self.p, self.f) = if size <= mu * x {
            (x, q)
        } else if -x / firm >= mu * size / soft {
            (0., [0.; 3])
        } else {
            let load = (x / firm + mu * size / soft) / (1. / firm + mu * mu / soft);
            (load, q.map(|k| k * mu * load / size))
        };
        self.p += inside;
        (self.s, self.t) = self.dual(self.p, &self.f);
    }

    /// Move towards the forecast (p, f) and the dual speed that fits it, `hold` short of the cones' sides.
    fn advance(&mut self, p: f64, f: &T, hold: f64) {
        let mu = self.mu;
        let (s, t) = self.dual(p, f);
        let (dp, df): (f64, T) = (p - self.p, std::array::from_fn(|k| f[k] - self.f[k]));
        let (ds, dt): (f64, T) = (s - self.s, std::array::from_fn(|k| t[k] - self.t[k]));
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
        let inside = |a: f64, b: &T| { let b = dot(b, b).sqrt(); ((a - b) * (a + b)).max(1e-20 * a * a).max(1e-40) };
        let (rr, yy) = (inside(ra, &self.f), inside(ya, &self.t));
        let (r, y) = (rr.sqrt(), yy.sqrt());
        let size = y / r;
        // Nesterov and Todd's H = size (2 g g' - J) with H r = y.
        let both = (ya * ra + dot(&self.t, &self.f)) / (r * y);
        let half = 1. / (2. * (1. + both.max(0.))).sqrt();
        let across: T = std::array::from_fn(|k| (self.t[k] / y - self.f[k] / r) * half);
        let g = dot(&across, &across).sqrt();
        self.d = if g > 1e-12 { across.map(|k| k / g) } else { [0.; 3] };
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
        let z: T = std::array::from_fn(|k| -product * self.f[k] / rr - t[k]);
        let (dp, df) = self.stiff(x, &z);
        self.aim = (self.p + dp, std::array::from_fn(|k| self.f[k] + df[k]));
    }

    /// Stiffness times a speed (along, across).
    fn stiff(&self, x: f64, z: &T) -> (f64, T) {
        let d = dot(&self.d, z);
        (self.along * x + self.twist * d, std::array::from_fn(|k| self.across * z[k] + (self.slide * d + self.twist * x) * self.d[k]))
    }
}

impl Point {
    /// A contact at speed `v`.
    fn of(s: &Spot, v: T, law: &Law) -> Self {
        let w = law.weight;
        let along = dot(&s.normal, &s.impulse);
        // Damping counts in full only for what touches already; elsewhere it must not act before the gap is closed.
        let firm = w + s.damp;
        let closing = if along > 0. { w } else { firm };
        // A load that is remembered yields to a hair's gap as slowly as it grows from overlap: at the full pace the load
        // of a piece on few points jumps between them in every step, and it never comes to rest.
        let pace = if s.gap > 0. && !(along > 0. && s.gap < law.hair) { law.step } else { law.step + law.ease };
        let push = law.keep * along.max(0.) - if s.gap > 0. { closing } else { w } * s.gap / pace;
        let held: T = std::array::from_fn(|k| s.impulse[k] - along * s.normal[k]);
        Point { at: s.at, n: s.normal, mu: s.mu.max(LEAST_MU), firm, soft: w, push, held, v, ..Point::default() }
    }

    /// The impulse at the present speed: the springs' answer, moved to the nearest place in the cone, nearest as the
    /// springs measure it. It is the slope of a convex function of the speed. Sets `aim` to it and the stiffness to its
    /// own slope.
    fn project(&mut self) {
        let (x, q) = self.springs();
        let (mu, firm, soft) = (self.mu, self.firm, self.soft);
        let size = dot(&q, &q).sqrt();
        (self.along, self.slide, self.twist, self.across) = (0., 0., 0., 0.);
        self.d = [0.; 3];
        self.aim = if size <= mu * x {
            (self.along, self.across) = (firm, soft);
            (x, q)
        } else if -x / firm >= mu * size / soft {
            (0., [0.; 3])
        } else {
            let whole = 1. / firm + mu * mu / soft;
            let p = (x / firm + mu * size / soft) / whole;
            self.d = q.map(|k| k / size);
            (self.along, self.twist, self.across) = (1. / whole, mu / whole, mu * p * soft / size);
            self.slide = mu * mu / whole - self.across;
            (p, self.d.map(|k| k * mu * p))
        };
    }

    /// Speed along the normal and across it.
    fn split(&self, v: &T) -> (f64, T) {
        let along = dot(&self.n, v);
        (along, std::array::from_fn(|k| v[k] - along * self.n[k]))
    }
}

/// Steps that Newton's method may take where the quick way has not settled.
const DESCENT: usize = 48;
/// Solves with slips that stay, where slips that follow did not settle.
const ROUNDS: usize = 3;

impl Problem {
    /// Mass times what is missing to the speeds without contacts, and all contacts' pulls and stiffnesses.
    fn assemble(&self, u: &[S], points: &[Point], order: &Symbolic, h: &mut [Six], g: &mut [S]) {
        h.fill(ZERO);
        for i in 0..u.len() {
            let off: S = std::array::from_fn(|k| self.free[i][k] - u[i][k]);
            g[i] = times(&self.mass[i], &off);
            h[order.at(i, i).0] = self.mass[i];
        }
        for pair in &self.pairs {
            gather(pair, |i| points[i].at, u.len() - 1, order, h, g, |i| {
                let c = &points[i];
                Push { pull: std::array::from_fn(|k| c.aim.0 * c.n[k] + c.aim.1[k]), n: c.n, along: c.along - c.across, d: c.d, slide: c.slide, twist: c.twist, across: c.across }
            });
        }
    }

    /// The sure way: Newton's method with a line search. For given slips the equations are the slope of a convex
    /// function, and every step goes down on it; its impulses never leave the cones, so whatever comes out cannot pull.
    /// It takes more steps than the quick way where many contacts change between holding, sliding and open.
    fn descend(&self, points: &mut [Point], path: &Path, u: &mut [S], order: &Symbolic, cost: &mut Cost) {
        let n = u.len();
        let (mut h, mut g) = (vec![ZERO; order.blocks()], vec![[0.; 6]; n]);
        let (mut x, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        let mut dv = vec![[0.; 3]; points.len()];
        points.iter_mut().for_each(|c| { c.follow(1.); c.project(); });
        for _ in 0..DESCENT {
            cost.steps += 1;
            self.assemble(u, points, order, &mut h, &mut g);
            order.factor(&mut h);
            (0..n).for_each(|i| x[order.place(i)] = g[i]);
            order.solve(&h, &mut x);
            (0..n).for_each(|i| du[i] = x[order.place(i)]);
            // Slope of the function on the way along du: a line from the masses, and what the contacts give.
            let (mut a, mut b) = (0., 0.);
            for i in 0..n {
                let off: S = std::array::from_fn(|k| u[i][k] - self.free[i][k]);
                let (m, d) = (times(&self.mass[i], &off), times(&self.mass[i], &du[i]));
                (0..6).for_each(|k| { a += du[i][k] * m[k]; b += du[i][k] * d[k]; });
            }
            for pair in &self.pairs {
                let r = self.between(pair, &du);
                for i in pair.spots.clone() {
                    let t = cross(&[r[3], r[4], r[5]], &points[i].at);
                    dv[i] = [r[0] + t[0], r[1] + t[1], r[2] + t[2]];
                }
            }
            let from: Vec<T> = points.iter().map(|c| c.v).collect();
            let slope = |far: f64, points: &mut [Point]| {
                let (mut s, mut ds) = (a + b * far, b);
                for ((c, v), dv) in points.iter_mut().zip(&from).zip(&dv) {
                    c.v = std::array::from_fn(|k| v[k] + far * dv[k]);
                    c.project();
                    let (along, across) = c.split(dv);
                    s -= c.aim.0 * along + dot(&c.aim.1, &across);
                    let (dp, df) = c.stiff(along, &across);
                    ds += dp * along + dot(&df, &across);
                }
                (s, ds)
            };
            let first = slope(0., points).0.abs();
            let (mut low, mut high, mut far) = (0f64, f64::INFINITY, 1f64);
            for _ in 0..30 {
                let (s, ds) = slope(far, points);
                if s.abs() <= 0.1 * first {
                    break;
                }
                if s > 0. { high = far } else { low = far }
                let next = far - s / ds;
                far = if next > low && next < high { next } else if high.is_finite() { 0.5 * (low + high) } else { 2. * far };
            }
            (0..n).for_each(|i| (0..6).for_each(|k| u[i][k] += far * du[i][k]));
            let largest = dv.iter().map(|v| dot(v, v)).fold(0., f64::max).sqrt();
            (cost.change, cost.missed) = (largest * far, 0.);
            if largest < path.settled {
                break;
            }
        }
        for c in points {
            (c.p, c.f) = c.aim;
            c.given = std::array::from_fn(|k| c.p * c.n[k] + c.f[k]);
        }
    }

    /// Improve the speeds `u`, and leave in every spot the impulse that they contain.
    pub fn solve(&mut self, law: &Law, path: &Path, u: &mut [S], order: &Symbolic) -> Cost {
        let clock = Instant::now();
        let mut cost = Cost::default();
        let mut points: Vec<Point> = self.spots.iter().zip(&self.point_speeds(u)).map(|(s, &v)| Point::of(s, v, law)).collect();
        let (first, begun) = (points.clone(), u.to_vec());
        if !self.approach(&mut points, path, path.near, true, u, order, &mut cost) && path.sure {
            // The slips have led each other round in circles. With slips that stay the problem is convex and settles:
            // first with those of the start, then with those that go with the answer.
            points.copy_from_slice(&first);
            u.copy_from_slice(&begun);
            for round in 0..ROUNDS {
                let (from, before) = (points.clone(), u.to_vec());
                let near = if round == 0 { path.begin } else { path.near.min(0.1 * path.begin) };
                if !self.approach(&mut points, path, near, false, u, order, &mut cost) {
                    // Not even that has a guarantee; this has.
                    points.copy_from_slice(&from);
                    u.copy_from_slice(&before);
                    self.descend(&mut points, path, u, order, &mut cost);
                }
            }
        }
        for (s, c) in self.spots.iter_mut().zip(&points) {
            // What damping gives is not remembered: it would add up instead of calming anything.
            let load = (c.p + s.damp * dot(&c.n, &c.v)).clamp(0., 2. * c.p);
            s.kept = std::array::from_fn(|k| load * c.n[k] + c.f[k]);
            s.impulse = c.given;
        }
        cost.rest = clock.elapsed().as_secs_f64() * 1e6 - cost.assembly - cost.factor;
        cost
    }

    /// The quick way, from `near` on; the slips `follow` or stay. Whether it has settled.
    fn approach(&self, points: &mut [Point], path: &Path, near: f64, follow: bool, u: &mut [S], order: &Symbolic, cost: &mut Cost) -> bool {
        let n = u.len();
        // Load and dual speed of a point come to the square of `speed`, mm/s, times its spring.
        let mut speed = near;
        points.iter_mut().for_each(|c| c.begin(c.soft * speed));
        let (mut h, mut g) = (vec![ZERO; order.blocks()], vec![[0.; 6]; n]);
        let (mut x, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        for step in 1..=path.steps {
            cost.steps += 1;
            let began = Instant::now();
            points.iter_mut().for_each(|c| c.prepare(c.soft * speed * speed, path.shrink));
            self.assemble(u, points, order, &mut h, &mut g);
            cost.assembly += began.elapsed().as_secs_f64() * 1e6;
            let began = Instant::now();
            order.factor(&mut h);
            (0..n).for_each(|i| x[order.place(i)] = g[i]);
            order.solve(&h, &mut x);
            (0..n).for_each(|i| du[i] = x[order.place(i)]);
            cost.factor += began.elapsed().as_secs_f64() * 1e6;
            let (mut largest, mut missed) = (0f64, 0f64);
            for i in 0..n {
                (0..6).for_each(|k| u[i][k] += du[i][k]);
            }
            let last = speed <= path.least;
            speed = (speed * path.shrink.sqrt()).max(path.least);
            for pair in &self.pairs {
                let r = self.between(pair, &du);
                for c in &mut points[pair.spots.clone()] {
                    let t = cross(&[r[3], r[4], r[5]], &c.at);
                    let dv = [r[0] + t[0], r[1] + t[1], r[2] + t[2]];
                    largest = largest.max(dot(&dv, &dv));
                    let along = dot(&c.n, &dv);
                    let (dp, df) = c.stiff(along, &std::array::from_fn(|k| dv[k] - along * c.n[k]));
                    let (p, f): (f64, T) = (c.aim.0 - dp, std::array::from_fn(|k| c.aim.1[k] - df[k]));
                    c.given = std::array::from_fn(|k| p * c.n[k] + f[k]);
                    (0..3).for_each(|k| c.v[k] += dv[k]);
                    c.advance(p, &f, path.hold);
                    let left: T = std::array::from_fn(|k| f[k] - c.f[k]);
                    missed = missed.max((dot(&left, &left) + (p - c.p) * (p - c.p)) / (c.soft * c.soft));
                    // The speeds of the first steps are far off, and slips that go after them take long to return.
                    if follow && step > FAR_OFF {
                        c.follow(path.share);
                    }
                }
            }
            // What the speeds contain that no contact may give: a pull, or more friction than its load allows.
            (cost.change, cost.missed) = (largest.sqrt(), missed.sqrt());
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

    fn point(push: f64, held: T, v: T) -> Point {
        Point { n: [0., 0., 1.], mu: 0.5, firm: 3., soft: 2., push, held, v, ..Point::default() }
    }

    /// Solve one contact at a fixed speed.
    fn settle(c: &mut Point) {
        c.begin(1.);
        for k in 0..40 {
            c.prepare(10. * 0.3f64.powi(k), 0.1);
            let (p, f) = c.aim;
            c.advance(p, &f, 0.05);
            c.follow(1.);
        }
    }

    /// A brick, 100 g with an arm's worth of mass behind, that lands turning and sliding on its four corners.
    fn landing() -> (Problem, Vec<S>) {
        let mass = |m: f64, turn: f64| std::array::from_fn(|i| std::array::from_fn(|j| if i != j { 0. } else if i < 3 { m } else { turn }));
        let u = vec![[300., -200., -900., 20., -35., 10.], [0.; 6]];
        let spots = (0..4).map(|i| Spot { at: [if i % 2 == 0 { 8. } else { -8. }, if i < 2 { 4. } else { -4. }, -3.], normal: [0., 0., 1.], gap: 0.1 * i as f64, mu: 0.5, impulse: [0.; 3], damp: 0., kept: [0.; 3] }).collect();
        let pairs = vec![crate::soft::Pair { nodes: [crate::newton::FIXED, 0], link: None, spots: 0..4 }];
        (Problem { mass: vec![mass(1., 30.), mass(100., 100.)], free: u.clone(), pairs, spots }, u)
    }

    #[test]
    fn the_sure_way_pushes_only_and_finds_the_same_answer() {
        let law = Law { weight: 45., ease: 0.02, hair: 0.01, step: 0.002, keep: 1. };
        let path = Path { begin: 10., near: 10., least: 1e-4, shrink: 0.1, share: 0.5, hold: 0.05, steps: 200, settled: 1e-6, sure: false, loose: 30., missed: 0. };
        let run = |path: Path| {
            let (mut p, mut u) = landing();
            let order = Symbolic::new(2, &p.joined());
            let cost = p.solve(&law, &path, &mut u, &order);
            (p, u, cost)
        };
        let (_, quick, _) = run(path.clone());
        // One quick step does not do: the sure way takes over from the start.
        let (p, sure, cost) = run(Path { steps: 1, sure: true, ..path });
        assert!(cost.change < 1e-6 && cost.steps < 49, "{cost:?}");
        for s in &p.spots {
            let across = (s.impulse[0].powi(2) + s.impulse[1].powi(2)).sqrt();
            assert!(s.impulse[2] >= 0. && across <= 0.5 * s.impulse[2] + 1e-9, "outside its cone: {:?}", s.impulse);
        }
        for (a, b) in quick[0].iter().zip(&sure[0]) {
            assert!((a - b).abs() < 0.1, "{quick:?} against {sure:?}");
        }
    }

    #[test]
    fn sliding_contact_keeps_the_load_of_its_spring() {
        let mut c = point(4., [0.; 3], [-10., 0., 0.]);
        settle(&mut c);
        assert!((c.p - 4.).abs() < 1e-6 && (c.f[0] - 2.).abs() < 1e-6, "{} {:?}", c.p, c.f);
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
