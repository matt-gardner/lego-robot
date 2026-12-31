//! Native curved cylinder/halfspace support, then annular tangent-cap union.
//! No polygonized cylinder, filled bore, post-hoc witness deletion or auto mass.
use super::*;
use crate::collision::ClipPlane;
use rapier3d::na::Matrix3;
use std::cell::OnceCell;
type D=Vector3<f64>;
fn n(p:&ClipPlane)->D {D::from(p.normal)}
fn plane(normal:D,offset_mm:f64)->ClipPlane {ClipPlane{normal:normal.into(),offset_mm}}

/// Closed cylinder intersected with linear halfspaces. Candidate strata are:
/// three planes; curved cylinder+two planes; curved cylinder+one plane. A linear
/// objective attains its maximum on one of these strata. Curves remain exact.
struct ConvexCylinder {r:f64,planes:Vec<ClipPlane>,points:Vec<D>}
impl ConvexCylinder {
    fn new(r:f64,h:f64,extra:&[ClipPlane])->Option<Self> {
        let mut planes=vec![plane(D::y(),h),plane(-D::y(),h)];planes.extend_from_slice(extra);
        let mut s=Self{r,planes,points:vec![]};let count=s.planes.len();
        for i in 0..count {
            let a=s.planes[i].clone();let na=n(&a);
            if na.y!=0. {for (x,z) in [(r,0.),(-r,0.),(0.,r),(0.,-r)] {
                s.add(D::new(x,(a.offset_mm-na.x*x-na.z*z)/na.y,z));
            }}
            for j in i+1..count {
                let b=s.planes[j].clone();let nb=n(&b);let u=na.cross(&nb);let den=u.norm_squared();
                if den>0. {
                    let p=(nb.cross(&u)*a.offset_mm+u.cross(&na)*b.offset_mm)/den;
                    let aa=u.x*u.x+u.z*u.z;let bb=2.*(p.x*u.x+p.z*u.z);let cc=p.x*p.x+p.z*p.z-r*r;
                    if aa>0. {
                        let discriminant=bb*bb-4.*aa*cc;
                        let roundoff=256.*f64::EPSILON*(bb*bb+(4.*aa*cc).abs()).max(1e-300);
                        if discriminant>=-roundoff {
                            let root=discriminant.max(0.).sqrt();
                            let q=-0.5*(bb+if bb>=0. {root}else{-root});
                            if q!=0. {s.add(p+u*(q/aa));s.add(p+u*(cc/q));}
                            else {s.add(p+u*(-bb/(2.*aa)));}
                        }
                    }
                }
                for k in j+1..count {
                    let c=&s.planes[k];
                    let matrix=Matrix3::from_rows(&[na.transpose(),nb.transpose(),n(c).transpose()]);
                    if let Some(inv)=matrix.try_inverse() {s.add(inv*D::new(a.offset_mm,b.offset_mm,c.offset_mm));}
                }
            }
        }
        // Bounded cylinder ensures an extremum. Fixed strata seed the valid
        // convex set; a zero-volume cap is allowed as a boundary subset only.
        if s.points.is_empty() {
            for d in [D::x(),-D::x(),D::z(),-D::z(),D::y(),-D::y()] {
                if let Some(p)=s.curved_best(&d) {s.add(p);break;}
            }
        }
        (!s.points.is_empty()).then_some(s)
    }
    fn feasible(&self,p:&D)->bool {
        if !p.iter().all(|v|v.is_finite()) {return false;}
        let radial=p.x*p.x+p.z*p.z;let square=self.r*self.r;
        radial.is_finite() && radial<=square+256.*f64::EPSILON*radial.max(square).max(1e-300)
            && self.planes.iter().all(|a| {
                let products=n(a).component_mul(p);
                let tolerance=256.*f64::EPSILON*(products.abs().sum()+a.offset_mm.abs()).max(1e-300);
                products.sum()<=a.offset_mm+tolerance
            })
    }
    fn add(&mut self,p:D) {if self.feasible(&p) {self.points.push(p);}}
    fn curved_best(&self,d:&D)->Option<D> {
        let mut best:Option<D>=None;
        for a in &self.planes {
            let normal=n(a);if normal.y==0. {continue;}
            let effective=D::new(d.x-d.y*normal.x/normal.y,0.,d.z-d.y*normal.z/normal.y);
            let length=effective.norm();if length==0. || !length.is_finite() {continue;}
            let radial=effective*(self.r/length);
            let p=D::new(radial.x,(a.offset_mm-normal.x*radial.x-normal.z*radial.z)/normal.y,radial.z);
            if self.feasible(&p) && best.as_ref().is_none_or(|old|d.dot(&p)>d.dot(old)) {best=Some(p);}
        }
        best
    }
    fn support(&self,d:&D)->D {
        let mut best=*self.points.iter().max_by(|a,b|d.dot(a).total_cmp(&d.dot(b))).unwrap();
        if let Some(p)=self.curved_best(d) {if d.dot(&p)>d.dot(&best) {best=p;}}
        best
    }
}

/// Correct strict volume check for 1–2 end planes. Sequentially require a plane
/// to leave points strictly above its minimum support on the current solid.
/// With <=2 radial halfspaces there is always a nonzero radial recession
/// direction; any positive-volume clipped cylinder therefore reaches the outer
/// radius and retains positive annular material when inner<outer.
pub(crate) fn well_formed(cylinder:&Cylinder,inner:f32,clips:&[ClipPlane])->Result<(),String> {
    well_formed_dimensions(cylinder.radius as f64,cylinder.half_height as f64,inner as f64,clips)
}
pub(crate) fn well_formed_dimensions(r:f64,h:f64,inner:f64,clips:&[ClipPlane])->Result<(),String> {
    if clips.len()>4 {return Err("round primitives support at most four end_clip_planes".into());}
    if !r.is_finite() || !h.is_finite() || !(h>0. && inner>=0. && inner<r) {return Err("invalid clipped radii or half length".into());}
    let mut previous=Vec::new();
    for clip in clips {
        let normal=n(clip);
        if !normal.iter().all(|v|v.is_finite()) || !clip.offset_mm.is_finite() || !(clip.offset_mm as f32).is_finite() || (normal.norm_squared()-1.).abs()>1e-8 {
            return Err("end_clip_planes require finite unit outward normals and finite offsets".into());
        }
        let solid=ConvexCylinder::new(r,h,&previous).ok_or("empty clipped cylinder")?;
        let point=solid.support(&-normal);let minimum=normal.dot(&point);
        let tolerance=512.*f64::EPSILON*(normal.component_mul(&point).abs().sum()+clip.offset_mm.abs()).max(1e-300);
        if clip.offset_mm-minimum<=tolerance {return Err("end_clip_planes leave empty, zero-volume or unrepresentable material".into());}
        previous.push(clip.clone());
    }
    // #282: with 3–4 planes the kept convex region can lie entirely inside
    // the bore. Radial distance is convex, so its maximum over the clipped
    // solid is at an extreme point: a plane-intersection vertex or a point of
    // the outer curved wall. Require wall material (radius above the bore).
    if inner>0. && !clips.is_empty() {
        let solid=ConvexCylinder::new(r,h,clips).ok_or("empty clipped cylinder")?;
        let mut reach=solid.points.iter().map(|p|p.x.hypot(p.z)).fold(0.,f64::max);
        for k in 0..64 {
            let a=k as f64*std::f64::consts::TAU/64.;
            for y in [-1.,0.,1.] {
                if let Some(p)=solid.curved_best(&D::new(a.cos(),y,a.sin())) {reach=reach.max(p.x.hypot(p.z));}
            }
        }
        if reach<=inner*(1.+1e-9)+1e-9 {
            return Err("end_clip_planes keep no annular wall material (clipped region lies within the bore)".into());
        }
    }
    Ok(())
}

enum CapShape {Plain(Cap),Clipped(ConvexCylinder)}
impl CapShape {
    fn new(t:&Tube,clips:&[ClipPlane],axis:Vector3<f32>)->Option<Self> {
        if clips.is_empty() {return Some(Self::Plain(Cap{cylinder:t.outer,axis,bore:t.bore as f32}));}
        let mut planes=clips.to_vec();planes.push(plane(-axis.cast::<f64>().normalize(),-t.bore));
        ConvexCylinder::new(t.outer.radius as f64,t.outer.half_height as f64,&planes).map(Self::Clipped)
    }
}
impl SupportMap for CapShape {
    fn local_support_point(&self,d:&Vector3<f32>)->Point3<f32> {
        match self {Self::Plain(p)=>p.local_support_point(d),Self::Clipped(p)=>p.support(&d.cast::<f64>()).cast::<f32>().into()}
    }
}
pub(crate) struct SolidClip(ConvexCylinder);
impl SolidClip {
    pub(crate) fn new(cylinder:&Cylinder,clips:&[ClipPlane])->Option<Self> {
        ConvexCylinder::new(cylinder.radius as f64,cylinder.half_height as f64,clips).map(Self)
    }
}
impl SupportMap for SolidClip {
    fn local_support_point(&self,d:&Vector3<f32>)->Point3<f32> {
        self.0.support(&d.cast::<f64>()).cast::<f32>().into()
    }
}
pub(crate) fn solid_contact(first:&SharedShape,first_clips:&[ClipPlane],second:&SharedShape,
    second_clips:&[ClipPlane],pose:&Isometry3<f32>,prediction:f32)->Vec<Contact> {
    let a=if first_clips.is_empty(){None}else{first.as_cylinder().and_then(|c|SolidClip::new(c,first_clips))};
    let b=if second_clips.is_empty(){None}else{second.as_cylinder().and_then(|c|SolidClip::new(c,second_clips))};
    let asupport=a.as_ref().map(|s|s as &dyn SupportMap).or_else(||if first_clips.is_empty(){crate::hull_support::support_map(first.as_ref())}else{None});
    let bsupport=b.as_ref().map(|s|s as &dyn SupportMap).or_else(||if second_clips.is_empty(){crate::hull_support::support_map(second.as_ref())}else{None});
    let single:Vec<Contact>=match (asupport,bsupport) {(Some(a),Some(b))=>contact_support_map_support_map(pose,a,b,prediction).into_iter().collect(),_=>Vec::new()};
    // Flat face of a clipped cylinder on a polygonal face (s1092: 24246p09's half-height
    // cylinder cap 0.24 mm deep in a 3069bpx0 box): the support of a flat face is a tie,
    // so the single GJK witness jumped between opposite rim corners (8 mm) every tick and
    // pumped energy. Replace it with the exact face patch. Off: LEGOPHYS_CLIPPED_NO_FACE_PATCH.
    if single.len()==1 && !crate::env_flag!("LEGOPHYS_CLIPPED_NO_FACE_PATCH") {
        if let (Some(s),None)=(a.as_ref(),b.as_ref()) {
            if let Some(p)=face_patch(&s.0,second,pose,&single[0],prediction) {return p;}
        } else if let (None,Some(s))=(a.as_ref(),b.as_ref()) {
            let inv=pose.inverse();
            let flipped=Contact::new(single[0].point2,single[0].point1,single[0].normal2,single[0].normal1,single[0].dist);
            if let Some(p)=face_patch(&s.0,first,&inv,&flipped,prediction) {
                return p.into_iter().map(|c|Contact::new(c.point2,c.point1,c.normal2,c.normal1,c.dist)).collect();
            }
        }
    }
    single
}

/// Exact contact patch of a flat face of the clipped cylinder `s` (frame 1) against a cuboid or
/// convex hull `other` (frame 2; `pose` maps 2 -> 1), used when the GJK normal is face-on to that
/// flat face (within END_ON, the ring alignment). The depth along the face normal is linear on
/// every partner edge, so the patch's extremes are: partner vertices whose projection lies on the
/// face region, partner edge points where the projection crosses the region boundary (rim,
/// clip lines) or the prediction band, and the face's own vertices/rim points with the partner
/// surface along the normal. Output: the deepest point plus up to 3 spread points (as `ring`).
/// s1092: 3069bpx0's box EDGE lies across the cap; GJK alternated between the two rim ends.
fn face_patch(s:&ConvexCylinder,other:&SharedShape,pose:&Isometry3<f32>,c:&Contact,prediction:f32)->Option<Vec<Contact>> {
    let n1=c.normal1.cast::<f64>();
    let face=s.planes.iter().filter(|p|n(p).dot(&n1)>=END_ON as f64).max_by(|a,b|n(a).dot(&n1).total_cmp(&n(b).dot(&n1)))?.clone();
    let f=n(&face);
    let tol=1e-7*(1.+s.r);
    let inside_cap=|p:&D|p.x*p.x+p.z*p.z<=(s.r+tol)*(s.r+tol) && s.planes.iter().all(|pl|n(pl).dot(p)<=pl.offset_mm+tol);
    let crossings=|p0:&D,dp:&D,visit:&mut dyn FnMut(f64)|{
        let (aa,bb,cc)=(dp.x*dp.x+dp.z*dp.z,2.*(p0.x*dp.x+p0.z*dp.z),p0.x*p0.x+p0.z*p0.z-s.r*s.r);
        let disc=bb*bb-4.*aa*cc;
        if aa>0. && disc>=0. {visit((-bb-disc.sqrt())/(2.*aa));visit((-bb+disc.sqrt())/(2.*aa));}
        for pl in &s.planes {let den=n(pl).dot(dp);if den.abs()>1e-12 {visit((pl.offset_mm-n(pl).dot(p0))/den);}}
    };
    // The solid's vertices on this face and rim points.
    let on_face=|p:&D|(f.dot(p)-face.offset_mm).abs()<=1e-9*(1.+face.offset_mm.abs()+p.norm());
    let mut caps:Vec<D>=s.points.iter().copied().filter(|p|on_face(p)).collect();
    if f.y.abs()>1e-12 {
        for k in 0..64 {let th=k as f64*std::f64::consts::TAU/64.;let (x,z)=(s.r*th.cos(),s.r*th.sin());caps.push(D::new(x,(face.offset_mm-f.x*x-f.z*z)/f.y,z));}
    }
    let region=crate::flat_patch::Region{f,off:face.offset_mm,points:caps,inside:&inside_cap,crossings:&crossings};
    let pts=crate::flat_patch::patch(&region,other.as_ref(),pose,prediction)?;
    let inv=pose.inverse();
    let n2=inv.rotation*(-f).cast::<f32>();
    Some(pts.into_iter().map(|(gap,p,x)|{
        Contact::new(Point3::from(p.cast::<f32>()),inv*Point3::from(x.cast::<f32>()),rapier3d::na::Unit::new_normalize(f.cast::<f32>()),rapier3d::na::Unit::new_normalize(n2),gap as f32)
    }).collect())
}

fn angles(t:&Tube,clips:&[ClipPlane],center:Vector3<f32>)->Vec<f32> {
    let mut angles=(0..12).map(|k|k as f32*std::f32::consts::TAU/12.).collect::<Vec<_>>();
    if center.x!=0. || center.z!=0. {angles.push(center.z.atan2(center.x));}
    if !clips.is_empty() {
        if let Some(outer)=ConvexCylinder::new(t.outer.radius as f64,t.outer.half_height as f64,clips) {
            // Actual support strata provide seeds even for a thin clipped crescent,
            // rather than declaring it empty when a fixed azimuth grid misses it.
            for p in &outer.points {if p.x.hypot(p.z)>t.bore {angles.push(p.z.atan2(p.x) as f32);}}
            let a=n(&clips[0]);let mut recession=D::new(-a.z,0.,a.x);
            if recession.norm_squared()==0. {recession=if clips.len()==2 {-D::new(clips[1].normal[0],0.,clips[1].normal[2])}else{D::x()};}
            if recession.norm_squared()==0. {recession=D::x();}
            if clips.len()==2 && n(&clips[1]).dot(&recession)>0. {recession=-recession;}
            let p=outer.support(&recession);angles.push(p.z.atan2(p.x) as f32);
        }
    }
    angles.sort_by(f32::total_cmp);angles.dedup_by(|a,b|a.to_bits()==b.to_bits());
    angles
}

pub(crate) fn contact(t:&Tube,clips:&[ClipPlane],pose:&Isometry3<f32>,other:&dyn SupportMap,
    other_tube:Option<(&Tube,&[ClipPlane])>,prediction:f32)->Vec<Contact> {
    if QUICK.with(|q|q.get()) {
        // The tube is part of its clipped solid cylinder (see `tilted`). A flat face keeps the search below, for its patch.
        let solid=|t:&Tube,clips:&[ClipPlane]|if clips.is_empty() {Some(None)} else {
            ConvexCylinder::new(t.outer.radius as f64,t.outer.half_height as f64,clips).map(|s|Some(CapShape::Clipped(s)))
        };
        let Some(first)=solid(t,clips) else {return Vec::new();};
        let one:&dyn SupportMap=first.as_ref().map_or(&t.outer as &dyn SupportMap,|s|s);
        let second=match other_tube {None=>None,Some((b,c))=>{let Some(s)=solid(b,c) else {return Vec::new();};s}};
        let two:&dyn SupportMap=second.as_ref().map_or(other,|s|s);
        if let Some(c)=contact_support_map_support_map(pose,one,two,prediction) {
            let flat=c.normal1.y.abs()>0.999 || clips.iter().any(|p|n(p).dot(&c.normal1.cast::<f64>())>0.999);
            if !flat && t.shows(&c.point1,c.dist) && other_tube.is_none_or(|(b,_)|b.shows(&c.point2,c.dist)) {return vec![c];}
        } else if surely_apart(pose,one,two,prediction) {return Vec::new();}
    }
    let first_angles=angles(t,clips,pose.translation.vector);
    let second_angles=other_tube.map(|(b,c)|angles(b,c,pose.inverse().translation.vector)).unwrap_or_else(||vec![0.]);
    let mut best:Option<Contact>=None;let mut selected=(0f32,0f32);
    // #282 (B): clipped tubes keep the seed contacts too, so a flat clipped
    // end face resting on a surface gets a face manifold (clip4 wall cell on
    // the table had ONE witness at a clip corner and pivoted/sank 3.5 mm).
    let mut seeds:Vec<(Contact,(f32,f32))>=Vec::new();
    let quick=QUICK.with(|q|q.get());
    let back=pose.inverse();
    // A cap lies beyond the bore along its axis: a partner that ends before it is out of its reach.
    let reaches=|a:f32,margin:f32| {
        let axis=Vector3::new(a.cos(),0.,a.sin());
        (pose*other.local_support_point(&back.transform_vector(&axis))).coords.dot(&axis)>=t.bore as f32-margin
    };
    let reached=|b:f32,margin:f32| other_tube.is_none_or(|(tube,_)| {
        let axis=Vector3::new(b.cos(),0.,b.sin());
        (back*t.outer.local_support_point(&pose.transform_vector(&axis))).coords.dot(&axis)>=tube.bore as f32-margin
    });
    let mut consider=|a:f32,b:f32,margin:f32,built:Option<(&CapShape,Option<&CapShape>)>| {
        let fresh=if built.is_none() {let Some(s)=CapShape::new(t,clips,Vector3::new(a.cos(),0.,a.sin())) else {return;};Some(s)} else {None};
        let first=built.map_or_else(||fresh.as_ref().unwrap(),|x|x.0);
        let found=if let Some((tube,planes))=other_tube {
            if let Some((_,Some(second)))=built {contact_support_map_support_map(pose,first,second,margin)} else {
                let Some(second)=CapShape::new(tube,planes,Vector3::new(b.cos(),0.,b.sin())) else {return;};
                contact_support_map_support_map(pose,first,&second,margin)
            }
        }else{contact_support_map_support_map(pose,first,other,margin)};
        if let Some(c)=found {
            seeds.push((c,(a,b)));
            if best.as_ref().is_none_or(|old|c.dist<old.dist) {best=Some(c);selected=(a,b);}
        }
    };
    let initial_margin=prediction+(t.bore as f32+other_tube.map_or(0.,|(t,_)|t.bore as f32))*(1.-(std::f32::consts::TAU/24.).cos());
    if quick {
        let axis=|a:f32|Vector3::new(a.cos(),0.,a.sin());
        let ours:Vec<(f32,CapShape)>=first_angles.iter().filter(|&&a|reaches(a,initial_margin)).filter_map(|&a|Some((a,CapShape::new(t,clips,axis(a))?))).collect();
        if let Some((tube,planes))=other_tube {
            let theirs:Vec<(f32,CapShape)>=second_angles.iter().filter(|&&b|reached(b,initial_margin)).filter_map(|&b|Some((b,CapShape::new(tube,planes,axis(b))?))).collect();
            for (a,first) in &ours {for (b,second) in &theirs {consider(*a,*b,initial_margin,Some((first,Some(second))));}}
        } else {
            for (a,first) in &ours {consider(*a,0.,initial_margin,Some((first,None)));}
        }
    } else {
        for &a in &first_angles {for &b in &second_angles {consider(a,b,initial_margin,None);}}
    }
    drop(consider);
    // Local refinement of a seed (the deepest, and under ANNULAR_REGIONS each
    // separate seed region).
    let refine=|start:Contact,origin:(f32,f32)|->Contact {
        let (mut best,mut selected)=(start,origin);
        let mut step=std::f32::consts::TAU/12.;
        for _ in 0..if quick {4} else {8} {
            let origin=selected;step*=0.5;
            let margin=prediction+(t.bore as f32+other_tube.map_or(0.,|(t,_)|t.bore as f32))*(1.-(step*0.5).cos());
            // Each cap serves up to three pairs, so it is made once, when first asked for.
            let turned=[-1,0,1].map(|i|(origin.0+i as f32*step,origin.1+i as f32*step));
            let firsts=[const {OnceCell::new()};3];
            let seconds=[const {OnceCell::new()};3];
            for i in 0..3usize {for j in if other_tube.is_some(){0..3usize}else{1..2} {
                if i==1 && j==1 {continue;}
                let (a,b)=(turned[i].0,turned[j].1);
                if quick && !(reaches(a,margin) && reached(b,margin)) {continue;}
                let first:&Option<CapShape>=firsts[i].get_or_init(||CapShape::new(t,clips,Vector3::new(a.cos(),0.,a.sin())));
                let Some(first)=first else {continue;};
                // Only what is nearer than the best so far counts: the query may give up beyond that.
                let within=margin.min(best.dist.max(0.));
                let found=if let Some((tube,planes))=other_tube {
                    let second:&Option<CapShape>=seconds[j].get_or_init(||CapShape::new(tube,planes,Vector3::new(b.cos(),0.,b.sin())));
                    let Some(second)=second else {continue;};
                    contact_support_map_support_map(pose,first,second,within)
                }else{contact_support_map_support_map(pose,first,other,within)};
                if let Some(c)=found {if c.dist<best.dist {best=c;selected=(a,b);}}
            }}
        }
        best
    };
    let best=best.map(|b|refine(b,selected));
    let best=best.filter(|c|c.dist<=prediction);
    let Some(best)=best else {return Vec::new();};
    let mut out=vec![best];
    if !clips.is_empty() && best.normal1.y.abs()>0.999 && !crate::env_on("LEGOPHYS_NO_CLIP_FACE_WITNESSES") {
        // End-face contacts only (normal along the tube axis, local y): same
        // normal family, within the prediction band, at least 1 mm from every
        // kept point; deepest first, at most 8.
        let mut seeds:Vec<Contact>=seeds.into_iter().map(|s|s.0).collect();
        seeds.retain(|c|c.dist<=prediction && c.normal1.dot(&best.normal1)>0.999);
        seeds.sort_by(|x,y|x.dist.total_cmp(&y.dist));
        for c in seeds {
            if out.len()>=8 {break;}
            if out.iter().all(|k|(k.point1-c.point1).norm()>=1.) {out.push(c);}
        }
    } else if !crate::env_on("LEGOPHYS_NO_CLIP_REGIONS") {
        // Disjoint touching regions of a clipped annulus (s1747 3298p20 tube
        // under 38799's tube: two rim regions 1.9 mm apart, both penetrating
        // ~5 um; only the deepest was kept, so the witness alternated between
        // them every few ticks and the brick rocked). As the unclipped
        // annular producer (s713): every seed within its grid bound that is
        // not already covered is refined exactly as the deepest; keep each
        // that touches, at least 1 mm from the kept points, at most 3.
        seeds.sort_by(|x,y|x.0.dist.total_cmp(&y.0.dist));
        let mut seen:Vec<Point3<f32>>=vec![best.point1];
        for (c,at) in seeds {
            if out.len()>=3 {break;}
            if seen.iter().any(|p|(p-c.point1).norm()<1.) {continue;}
            let r=refine(c,at);
            seen.push(c.point1);seen.push(r.point1);
            if r.dist<=prediction && out.iter().all(|k|(k.point1-r.point1).norm()>=1.) {out.push(r);}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipped_solid_cap_under_a_box_edge_gets_a_stable_line_patch() {
        // s1092: 24246p09's half-disc cylinder (r 4, half length 0.8, clipped z >= 0) with a
        // 3069bpx0 box edge lying across its cap 0.2 mm deep. One GJK witness jumped between
        // the two rim ends (8 mm) every tick; the patch must hold both ends at the true depth
        // and not change under a tiny rotation.
        let cyl=SharedShape::cylinder(0.8,4.);
        let clips=[plane(-D::z(),0.)];
        let bx=SharedShape::cuboid(10.,1.,1.);
        let at=|tilt:f32|{
            // box rotated 45 deg about x so an edge (along x) points down onto the cap y=0.8
            let r=rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x()*(std::f32::consts::FRAC_PI_4+tilt));
            let edge=1.0f32*std::f32::consts::SQRT_2;
            Isometry3::from_parts(rapier3d::na::Translation3::new(0.,0.8+edge-0.2,1.5),r)
        };
        for tilt in [0f32,1e-4,-1e-4] {
            let rows=solid_contact(&cyl,&clips,&bx,&[],&at(tilt),0.02);
            assert!(rows.len()>=2,"tilt {tilt}: {} rows",rows.len());
            let xs:Vec<f32>=rows.iter().map(|c|c.point1.x).collect();
            let span=xs.iter().cloned().fold(f32::MIN,f32::max)-xs.iter().cloned().fold(f32::MAX,f32::min);
            // chord of the half disc at z = 1.5: 2 sqrt(16 - 2.25)
            assert!((span-2.*(16f32-2.25).sqrt()).abs()<1e-3,"tilt {tilt}: span {span}");
            // the two chord ends are at the full depth; any interior strip row is no deeper
            let lo=rows.iter().min_by(|a,b|a.point1.x.total_cmp(&b.point1.x)).unwrap();
            let hi=rows.iter().max_by(|a,b|a.point1.x.total_cmp(&b.point1.x)).unwrap();
            for c in [lo,hi] {assert!((c.dist+0.2).abs()<2e-3,"tilt {tilt}: end depth {}",c.dist);}
            for c in &rows {assert!(c.dist>=-0.2-2e-3,"tilt {tilt}: depth {}",c.dist);}
        }
    }
    #[test]
    fn pure_clipped_flat_end_face_gets_a_face_manifold() {
        // #282 clip4 wall cell (annulus r 6.5 / bore 1.6, half length 0.8,
        // clipped to an 8 x 9.6 rectangle) resting 5 um into a table: the
        // contact set must span the face (it was ONE clip-corner witness, the
        // cell pivoted on it and sank 3.5 mm in clip4_wall_cell_rests).
        let t=Tube{outer:Cylinder::new(0.8,6.5),bore:1.6};
        let clips=[plane(D::x(),4.),plane(-D::x(),4.),plane(D::z(),4.8),plane(-D::z(),4.8)];
        let table=rapier3d::parry::shape::Cuboid::new(Vector3::new(50.,1.,50.));
        let hits=contact(&t,&clips,&Isometry3::translation(0.,-1.8+0.005,0.),&table,None,0.02);
        assert!(hits.len()>=3,"{} contacts",hits.len());
        let (xs,zs):(Vec<f32>,Vec<f32>)=hits.iter().map(|c|(c.point1.x,c.point1.z)).unzip();
        let span=|v:&[f32]|v.iter().cloned().fold(f32::MIN,f32::max)-v.iter().cloned().fold(f32::MAX,f32::min);
        assert!(span(&xs)>=4. && span(&zs)>=4.,"support span x {} z {}",span(&xs),span(&zs));
        for c in &hits {
            assert!((c.dist+0.005).abs()<1e-4 && c.normal1.y< -0.999,"{c:?}");
            assert!(c.point1.x.abs()<=4.+1e-4 && c.point1.z.abs()<=4.8+1e-4,"witness outside the clipped face: {c:?}");
        }
    }
    #[test]
    fn pure_curved_clipped_support_and_empty_validation() {
        let c=Cylinder::new(4.,3.2);let clips=[plane(D::new(0.,1.,0.),1.)];
        well_formed(&c,2.4,&clips).unwrap();
        let support=ConvexCylinder::new(3.2,4.,&clips).unwrap();
        let top=support.support(&D::y());assert!((top.y-1.).abs()<1e-12);
        let slope=plane(D::new(0.6,0.8,0.),0.5);
        let solid=ConvexCylinder::new(3.2,4.,&[slope.clone()]).unwrap();
        for d in [D::x(),-D::x(),D::y(),-D::y(),D::new(0.3,1.,0.7)] {
            let p=solid.support(&d);assert!(solid.feasible(&p));
            assert!(n(&slope).dot(&p)<=slope.offset_mm+1e-12);
        }
        assert!(well_formed(&c,2.4,&[plane(D::y(),-4.)]).is_err());
        assert!(well_formed(&c,2.4,&[plane(D::y(),0.),plane(-D::y(),-1.)]).is_err());
        assert!(well_formed(&c,2.4,&[plane(D::new(0.,2.,0.),1.)]).is_err());
        let redundant=ConvexCylinder::new(3.2,4.,&[plane(D::y(),1e30)]).unwrap();
        let p=redundant.support(&D::new(1.,1.,0.));
        assert!(p.x.hypot(p.z)<=3.2+1e-12 && p.y<=4.+1e-12,"redundant far plane must not enlarge the cylinder");
    }
    #[test]
    fn pure_cut_face_removed_volume_and_bore_are_real_material() {
        let t=Tube{outer:Cylinder::new(4.,3.2),bore:2.4};
        let clips=[plane(D::y(),0.)];let b=rapier3d::parry::shape::Cuboid::new(Vector3::repeat(0.1));
        assert!(contact(&t,&clips,&Isometry3::translation(2.8,1.,0.),&b,None,0.).is_empty());
        assert!(contact(&t,&clips,&Isometry3::translation(0.,-1.,0.),&b,None,0.).is_empty());
        let hits=contact(&t,&clips,&Isometry3::translation(2.8,0.05,0.),&b,None,0.);
        assert!(!hits.is_empty(),"cut surface must generate NEW contacts, not just delete old outer witnesses");
        let c=&hits[0];assert!((c.dist+0.05).abs()<2e-5 && c.normal1.y>0.999 && c.point1.y.abs()<2e-5,"{c:?}");
        let normal=D::new(0.6,0.8,0.);let slope=[plane(normal,0.5)];
        let p=D::new(2.8,(0.5-0.6*2.8)/0.8,0.);
        let center=p+normal*0.05;
        let hits=contact(&t,&slope,&Isometry3::translation(center.x as f32,center.y as f32,0.),&b,None,0.);
        assert!(!hits.is_empty());let c=&hits[0];
        assert!(c.normal1.cast::<f64>().dot(&normal)>0.999 && (normal.dot(&c.point1.coords.cast::<f64>())-0.5).abs()<3e-5,"{c:?}");
    }
    #[test]
    fn pure_solid_cylinder_clips_have_no_accidental_bore() {
        let cylinder=SharedShape::cylinder(4.,3.2);
        let box_shape=SharedShape::cuboid(0.1,0.1,0.1);let clips=[plane(D::y(),0.)];
        well_formed(cylinder.as_cylinder().unwrap(),0.,&clips).unwrap();
        assert!(solid_contact(&cylinder,&clips,&box_shape,&[],&Isometry3::translation(0.,1.,0.),0.).is_empty());
        let hits=solid_contact(&cylinder,&clips,&box_shape,&[],&Isometry3::translation(0.,0.05,0.),0.);
        assert!(!hits.is_empty());let c=&hits[0];
        assert!((c.dist+0.05).abs()<2e-5 && c.normal1.y>0.999 && c.point1.y.abs()<2e-5,"{c:?}");
    }
    #[test]
    fn pure_both_clipped_annuli_honor_their_own_cut_faces() {
        let a=Tube{outer:Cylinder::new(4.,3.2),bore:2.4};
        let b=Tube{outer:Cylinder::new(4.,3.2),bore:2.4};
        let lower=[plane(D::y(),0.)];let upper=[plane(-D::y(),0.)];
        assert!(contact(&a,&lower,&Isometry3::translation(0.,1.,0.),&b.outer,Some((&b,&upper)),0.).is_empty());
        let hits=contact(&a,&lower,&Isometry3::translation(0.,-0.05,0.),&b.outer,Some((&b,&upper)),0.);
        assert!(!hits.is_empty());let c=&hits[0];
        assert!((c.dist+0.05).abs()<3e-5 && c.normal1.y>0.999,"{c:?}");
    }
    #[test]
    fn pure_four_plane_wall_with_round_hole() {
        // #282: 16x16x1.6 mm wall with a 2.4 mm-radius through-hole. Hole axis
        // is the tube axis (Y); outer radius = square half-diagonal.
        let t=Tube{outer:Cylinder::new(0.8,8.*std::f32::consts::SQRT_2+0.01),bore:2.4};
        let square=[plane(D::x(),8.),plane(-D::x(),8.),plane(D::z(),8.),plane(-D::z(),8.)];
        well_formed(&t.outer,2.4,&square).unwrap();
        // Region entirely inside the bore keeps no wall material.
        let inside=[plane(D::x(),1.),plane(-D::x(),1.),plane(D::z(),1.),plane(-D::z(),1.)];
        assert!(well_formed(&t.outer,2.4,&inside).is_err());
        // More than four planes is rejected.
        let mut five=square.to_vec();five.push(plane(D::y(),0.5));
        assert!(well_formed(&t.outer,2.4,&five).is_err());
        let b=rapier3d::parry::shape::Cuboid::new(Vector3::repeat(0.1));
        // Flat cut face at x=8.
        let hits=contact(&t,&square,&Isometry3::translation(8.05,0.,3.),&b,None,0.);
        assert!(!hits.is_empty());let c=&hits[0];
        assert!((c.dist+0.05).abs()<3e-5 && c.normal1.x>0.999 && (c.point1.x-8.).abs()<3e-5,"{c:?}");
        // Top face of the wall.
        let hits=contact(&t,&square,&Isometry3::translation(5.,0.85,-4.),&b,None,0.);
        assert!(!hits.is_empty());let c=&hits[0];
        assert!((c.dist+0.05).abs()<3e-5 && c.normal1.y>0.999,"{c:?}");
        // Peg in the hole pressing the bore wall (-x side of the hole).
        let hits=contact(&t,&square,&Isometry3::translation(-2.35,0.,0.),&b,None,0.);
        assert!(!hits.is_empty());let c=&hits[0];
        // Box corner (-2.45, ±0.1) lies at radius 2.452: true depth 0.052.
        let expect=-((2.45f32).hypot(0.1)-2.4);
        assert!((c.dist-expect).abs()<3e-4 && c.normal1.x>0.99,"bore wall: {c:?}");
        // Free hole centre and cut-away corner region: no material.
        assert!(contact(&t,&square,&Isometry3::translation(0.,0.,0.),&b,None,0.).is_empty());
        assert!(contact(&t,&square,&Isometry3::translation(8.5,0.,8.5),&b,None,0.).is_empty());
    }
}
