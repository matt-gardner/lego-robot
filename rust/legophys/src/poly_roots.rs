//! Real roots of polynomials up to degree 4, for the closed-form seeds of a stud in a tube (tube.rs).
//!
//! The answer is that of plain bisection to the last bit (`tests::plain`), which halves an interval about 60 times, each
//! time with a jump the processor cannot foresee. Here Newton steps enclose the root so tightly that outside the
//! enclosure the sign is certain. The few numbers inside are all looked at; if the sign changes once among them, that is
//! where bisection ends.

/// Candidates in the order they were found. Degree 4 has at most 7 critical candidates and one root in each of the 8
/// intervals between them.
#[derive(Clone, Copy)]
pub(crate) struct Roots {
    x: [f64; 16],
    n: usize,
}

impl Roots {
    fn new() -> Self {
        Roots { x: [0.; 16], n: 0 }
    }
    fn push(&mut self, x: f64) {
        self.x[self.n] = x;
        self.n += 1;
    }
}

impl std::ops::Deref for Roots {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.x[..self.n]
    }
}

#[inline(always)]
fn value(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0., |acc, k| acc * x + k)
}

/// Candidate set containing every real root of a polynomial (coefficients
/// low → high): roots are separated by the roots of p', so bisect every sign
/// change between consecutive critical points within the Cauchy bound; the
/// critical points themselves are included too (they carry any even-
/// multiplicity root). Callers evaluate candidates, so extras are harmless.
pub(crate) fn roots(c: &[f64]) -> Roots {
    let mut len = c.len();
    while len > 1 && c[len - 1].abs() <= 1e-300 {
        len -= 1;
    }
    let (c, n) = (&c[..len], len - 1);
    let mut out = Roots::new();
    if n == 0 {
        return out;
    }
    if n == 1 {
        out.push(-c[0] / c[1]);
        return out;
    }
    let lead = c[n];
    let bound = 1. + c[..n].iter().map(|x| (x / lead).abs()).fold(0., f64::max);
    let mut slope = [0.; 4];
    for k in 1..=n {
        slope[k - 1] = c[k] * k as f64;
    }
    for &x in roots(&slope[..n]).iter().filter(|x| x.abs() < bound) {
        out.push(x);
    }
    let critical = out.n;
    out.x[..critical].sort_by(f64::total_cmp);
    let mut lo = -bound;
    let mut at_lo = value(c, lo);
    for i in 0..=critical {
        let hi = if i < critical { out.x[i] } else { bound };
        let at_hi = value(c, hi);
        if at_lo == 0. {
            out.push(lo);
        } else if at_lo.signum() != at_hi.signum() {
            out.push(halve(c, &slope[..n], lo, hi, at_lo, at_hi));
        }
        (lo, at_lo) = (hi, at_hi);
    }
    out
}

/// Bisection between two points of different sign. The polynomial is monotone between them.
fn halve(c: &[f64], slope: &[f64], mut lo: f64, mut hi: f64, at_lo: f64, at_hi: f64) -> f64 {
    let sign = at_lo.signum();
    // All these halvings end at the two neighbouring numbers between which the sign changes.
    if let Some(x) = enclose(c, slope, (lo, at_lo), (hi, at_hi)).and_then(|(from, to)| only_change(c, from, to, sign)) {
        return x;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if value(c, mid).signum() == sign { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// The middle of the two neighbouring numbers between which the sign changes, if it does so just once on the way from
/// `from`, where it is `sign`, to `to`, where it is not.
fn only_change(c: &[f64], from: f64, to: f64, sign: f64) -> Option<f64> {
    // Within 200 halvings plain bisection cannot get close to a root this near zero.
    if from.signum() != to.signum() || from.abs().min(to.abs()) < 1e-20 {
        return None;
    }
    let (first, last) = (from.to_bits(), to.to_bits());
    let count = first.abs_diff(last);
    if count > MANY {
        return None;
    }
    let along = |k: u64| f64::from_bits(if last > first { first + k } else { first - k });
    let negative = sign.is_sign_negative();
    // How many of the numbers still have the first sign, and the last of them.
    let (mut same, mut end, mut k) = (0, 0, 0);
    while k < count {
        let x: [f64; 8] = std::array::from_fn(|i| along(k + i as u64));
        let mut v = [0.; 8];
        for &a in c.iter().rev() {
            for i in 0..8 {
                v[i] = v[i] * x[i] + a;
            }
        }
        for i in 0..8 {
            let holds = u64::from(v[i].is_sign_negative() == negative && k + (i as u64) < count);
            same += holds;
            end = end.max(holds * (k + i as u64));
        }
        k += 8;
    }
    (same == end + 1).then(|| 0.5 * (along(end) + along(end + 1)))
}

/// More numbers than this between the certain ones are left to plain bisection.
const MANY: u64 = 256;

/// Points around the root between which alone rounding can decide the sign: from `lo` up to the first and from the second
/// up to `hi` the value is further from zero than its rounding error. The polynomial is monotone there, so this holds
/// between two points if it holds for the smaller value and the larger error of the two.
fn enclose(c: &[f64], slope: &[f64], (lo, at_lo): (f64, f64), (hi, at_hi): (f64, f64)) -> Option<(f64, f64)> {
    // Horner's scheme errs by at most 8 rounding units (9e-16) of the sum of the terms' sizes at degree 4.
    let noise = |x: f64| 2e-15 * c.iter().rev().fold(0., |acc, k| acc * x.abs() + k.abs());
    // A NaN or an overflow is left to plain bisection.
    let (mut from, mut to) = ((lo, noise(lo)), (hi, noise(hi)));
    if !(at_lo.abs() > from.1 && at_hi.abs() > to.1) {
        return None;
    }
    let sign = at_lo.signum();
    let mut x = 0.5 * (lo + hi);
    for _ in 0..40 {
        let (v, d, e) = (value(c, x), value(slope, x), noise(x));
        let side = if v.signum() == sign { &mut from } else { &mut to };
        let near = 2. * e / d.abs();
        let next = x - v / d;
        if v.abs() > e {
            if !(v.abs() > e.max(side.1)) {
                return None;
            }
            *side = (x, e);
        }
        if (next - x).abs() <= near {
            for (x, side) in [(next - near, &mut from), (next + near, &mut to)] {
                let (v, e) = (value(c, x), noise(x));
                let inside = if x < next { x > side.0 } else { x < side.0 };
                if inside && v.abs() > e.max(side.1) && (v.signum() == sign) == (x < next) {
                    *side = (x, e);
                }
            }
            return Some((from.0, to.0));
        }
        x = if next > from.0 && next < to.0 { next } else { 0.5 * (from.0 + to.0) };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain bisection: what the answer has to equal.
    fn plain(c: &[f64]) -> Vec<f64> {
        let mut c = c.to_vec();
        while c.len() > 1 && c.last().unwrap().abs() <= 1e-300 { c.pop(); }
        let n = c.len() - 1;
        if n == 0 { return Vec::new(); }
        if n == 1 { return vec![-c[0] / c[1]]; }
        let lead = c[n];
        let bound = 1. + c[..n].iter().map(|x| (x / lead).abs()).fold(0., f64::max);
        let d: Vec<f64> = (1..=n).map(|k| c[k] * k as f64).collect();
        let mut pts = vec![-bound];
        let mut crit: Vec<f64> = plain(&d).into_iter().filter(|x| x.abs() < bound).collect();
        crit.sort_by(f64::total_cmp);
        pts.extend(crit.iter().copied());
        pts.push(bound);
        let ev = |x: f64| c.iter().rev().fold(0., |acc, k| acc * x + k);
        let mut out = crit;
        for w in pts.windows(2) {
            let (mut lo, mut hi) = (w[0], w[1]);
            let (flo, fhi) = (ev(lo), ev(hi));
            if flo == 0. { out.push(lo); continue; }
            if flo.signum() == fhi.signum() { continue; }
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid == lo || mid == hi { break; }
                if ev(mid).signum() == flo.signum() { lo = mid } else { hi = mid }
            }
            out.push(0.5 * (lo + hi));
        }
        out
    }

    fn same(c: &[f64]) {
        let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&plain(c)), bits(&roots(c)), "{c:?}");
    }

    struct Dice(u64);
    impl Dice {
        /// Between -1 and 1.
        fn roll(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.
        }
    }

    #[test]
    fn equal_to_plain_bisection_for_any_coefficients() {
        let mut dice = Dice(88172645463325252);
        for i in 0..200_000 {
            let mut c = [0.; 5];
            for x in &mut c {
                *x = dice.roll() * 10f64.powf(dice.roll() * [0., 3., 12.][i % 3]);
            }
            if i % 7 == 0 { c[(i / 7) % 5] = 0. }
            same(&c);
        }
    }

    #[test]
    fn equal_to_plain_bisection_for_close_and_multiple_roots() {
        let mut dice = Dice(1234567890123457);
        for i in 0..200_000 {
            let first = dice.roll() * 3.;
            let apart = 10f64.powf(-8. + 8. * dice.roll());
            let r = [first, first + apart * dice.roll(), if i % 2 == 0 { first } else { dice.roll() }, dice.roll() * 50.];
            let mut c = vec![dice.roll()];
            for x in &r[..2 + i % 3] {
                let mut next = vec![0.; c.len() + 1];
                for (k, a) in c.iter().enumerate() {
                    next[k + 1] += a;
                    next[k] -= a * x;
                }
                c = next;
            }
            same(&c);
        }
    }

    #[test]
    #[ignore = "timing: how much faster than plain bisection"]
    fn time_against_plain_bisection() {
        let mut dice = Dice(99);
        let all: Vec<[f64; 5]> = (0..20_000).map(|_| std::array::from_fn(|_| dice.roll())).collect();
        for _ in 0..5 {
            let start = std::time::Instant::now();
            let a: usize = all.iter().map(|c| std::hint::black_box(plain(c)).len()).sum();
            let middle = std::time::Instant::now();
            let b: usize = all.iter().map(|c| std::hint::black_box(roots(c)).len()).sum();
            assert_eq!(a, b);
            println!("plain {:.0} ns, here {:.0} ns", (middle - start).as_nanos() as f64 / 2e4, middle.elapsed().as_nanos() as f64 / 2e4);
        }
    }

    #[test]
    fn equal_to_plain_bisection_at_the_edges() {
        for c in [&[0.][..], &[1.], &[0., 0.], &[0., 0., 0., 0., 0.], &[0., 0., 1.], &[0., 0., 0., 0., 1.], &[-1., 0., 0., 0., 1.],
                  &[1e-310, 1., 1.], &[1., 2., 1e-301], &[1., 0., 0., 0., 1e-290], &[f64::NAN, 1., 1.], &[1., 1., f64::INFINITY], &[-1e-200, 0., 1.]] {
            same(c);
        }
    }
}
