//! Native curved cylinder/halfspace support, then annular tangent-cap union.
//! No polygonized cylinder, filled bore, post-hoc witness deletion or auto mass.
use super::*;
use crate::collision::ClipPlane;
use rapier3d::na::Matrix3;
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
    let asupport=a.as_ref().map(|s|s as &dyn SupportMap).or_else(||if first_clips.is_empty(){first.as_support_map()}else{None});
    let bsupport=b.as_ref().map(|s|s as &dyn SupportMap).or_else(||if second_clips.is_empty(){second.as_support_map()}else{None});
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

/// Vertices and edges of a cuboid or convex-hull leaf, in its own frame.
fn partner_polytope(other:&SharedShape)->Option<(Vec<Point3<f32>>,Vec<(usize,usize)>)> {
    if let Some(c)=other.as_cuboid() {
        let h=c.half_extents;
        let v:Vec<Point3<f32>>=(0..8).map(|k|Point3::new(if k&1==0{-h.x}else{h.x},if k&2==0{-h.y}else{h.y},if k&4==0{-h.z}else{h.z})).collect();
        let mut e=Vec::new();
        for a in 0..8usize {for bit in [1usize,2,4] {if a&bit==0 {e.push((a,a|bit));}}}
        Some((v,e))
    } else if let Some(h)=other.as_convex_polyhedron() {
        Some((h.points().to_vec(),h.edges().iter().map(|e|(e.vertices[0] as usize,e.vertices[1] as usize)).collect()))
    } else {None}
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
    let (pv,pe)=partner_polytope(other)?;
    let pfaces=crate::face_normal::faces(other.as_ref())?;
    let to1=|q:&Point3<f32>|(*pose*q).coords.cast::<f64>();
    let gap_of=|x:&D|f.dot(x)-face.offset_mm;
    let tol=1e-7*(1.+s.r);
    let inside_cap=|p:&D|p.x*p.x+p.z*p.z<=(s.r+tol)*(s.r+tol) && s.planes.iter().all(|pl|n(pl).dot(p)<=pl.offset_mm+tol);
    // Entry of the line p + t f into the partner polytope (frame 2 clipping).
    let inv=pose.inverse();
    let entry=|p:&D|->Option<f64>{
        let o=inv*Point3::from(p.cast::<f32>());let d=inv.rotation*f.cast::<f32>();
        let (mut lo,mut hi)=(f64::NEG_INFINITY,f64::INFINITY);
        for (nn,dd,_) in &pfaces {
            let (a,b)=(nn.dot(&d) as f64,(*dd-nn.dot(&o.coords)) as f64);
            if a.abs()<1e-12 {if b<0. {return None;} continue;}
            let t=b/a; if a>0. {hi=hi.min(t);} else {lo=lo.max(t);}
        }
        (lo<=hi && lo.is_finite()).then_some(lo)
    };
    let mut pairs:Vec<(f64,D,D)>=Vec::new(); // (gap, point on cap, point on partner) frame 1
    // Partner side: vertices and edge points where the projection crosses the cap boundary.
    let xs:Vec<D>=pv.iter().map(to1).collect();
    let mut push_partner=|x:D,pairs:&mut Vec<(f64,D,D)>|{let g=gap_of(&x);let p=x-f*g;if g<=prediction as f64 && inside_cap(&p) {pairs.push((g,p,x));}};
    for x in &xs {push_partner(*x,&mut pairs);}
    for &(a,b) in &pe {
        let (x0,x1)=(xs[a],xs[b]);let dx=x1-x0;
        let (p0,dp)=(x0-f*gap_of(&x0),dx-f*f.dot(&dx));
        let mut ts=Vec::new();
        let (aa,bb,cc)=(dp.x*dp.x+dp.z*dp.z,2.*(p0.x*dp.x+p0.z*dp.z),p0.x*p0.x+p0.z*p0.z-s.r*s.r);
        let disc=bb*bb-4.*aa*cc;
        if aa>0. && disc>=0. {ts.push((-bb-disc.sqrt())/(2.*aa));ts.push((-bb+disc.sqrt())/(2.*aa));}
        for pl in &s.planes {let den=n(pl).dot(&dp);if den.abs()>1e-12 {ts.push((pl.offset_mm-n(pl).dot(&p0))/den);}}
        let gd=f.dot(&dx);if gd.abs()>1e-12 {ts.push((prediction as f64-gap_of(&x0))/gd);}
        for t in ts {if (0.0..=1.0).contains(&t) {push_partner(x0+dx*t,&mut pairs);}}
    }
    // Cap side: the solid's vertices on this face and rim points, against the partner surface.
    let on_face=|p:&D|(f.dot(p)-face.offset_mm).abs()<=1e-9*(1.+face.offset_mm.abs()+p.norm());
    let mut caps:Vec<D>=s.points.iter().copied().filter(|p|on_face(p)).collect();
    if f.y.abs()>1e-12 {
        for k in 0..64 {let th=k as f64*std::f64::consts::TAU/64.;let (x,z)=(s.r*th.cos(),s.r*th.sin());caps.push(D::new(x,(face.offset_mm-f.x*x-f.z*z)/f.y,z));}
    }
    for p in caps {
        if !inside_cap(&p) {continue;}
        if let Some(t)=entry(&p) {if t<=prediction as f64 {pairs.push((t,p,p+f*t));}}
    }
    let mut pts:Vec<(f64,D,D)>=pairs;
    if pts.is_empty() {return None;}
    pts.sort_by(|a,b|a.0.total_cmp(&b.0));
    let mut keep=vec![0usize];
    while keep.len()<4 {
        let best=(0..pts.len()).filter(|i|!keep.contains(i)).map(|i|(i,keep.iter().map(|&j|(pts[j].1-pts[i].1).norm()).fold(f64::MAX,f64::min)))
            .max_by(|a,b|a.1.total_cmp(&b.1));
        match best {Some((i,d)) if d>0.1 => keep.push(i), _=>break}
    }
    let n2=inv.rotation*(-f).cast::<f32>();
    Some(keep.into_iter().map(|i|{
        let (gap,p,x)=pts[i];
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
    let first_angles=angles(t,clips,pose.translation.vector);
    let second_angles=other_tube.map(|(b,c)|angles(b,c,pose.inverse().translation.vector)).unwrap_or_else(||vec![0.]);
    let mut best:Option<Contact>=None;let mut selected=(0f32,0f32);
    // #282 (B): clipped tubes keep the seed contacts too, so a flat clipped
    // end face resting on a surface gets a face manifold (clip4 wall cell on
    // the table had ONE witness at a clip corner and pivoted/sank 3.5 mm).
    let mut seeds:Vec<Contact>=Vec::new();
    let mut consider=|a:f32,b:f32,margin:f32| {
        let Some(first)=CapShape::new(t,clips,Vector3::new(a.cos(),0.,a.sin())) else {return;};
        let found=if let Some((tube,planes))=other_tube {
            let Some(second)=CapShape::new(tube,planes,Vector3::new(b.cos(),0.,b.sin())) else {return;};
            contact_support_map_support_map(pose,&first,&second,margin)
        }else{contact_support_map_support_map(pose,&first,other,margin)};
        if let Some(c)=found {
            if !clips.is_empty() {seeds.push(c);}
            if best.as_ref().is_none_or(|old|c.dist<old.dist) {best=Some(c);selected=(a,b);}
        }
    };
    let initial_margin=prediction+(t.bore as f32+other_tube.map_or(0.,|(t,_)|t.bore as f32))*(1.-(std::f32::consts::TAU/24.).cos());
    for &a in &first_angles {for &b in &second_angles {consider(a,b,initial_margin);}}
    drop(consider);
    let mut step=std::f32::consts::TAU/12.;
    for _ in 0..8 {
        let origin=selected;step*=0.5;
        for i in -1..=1 {for j in if other_tube.is_some(){-1..=1}else{0..=0} {
            if i==0 && j==0 {continue;}
            let a=origin.0+i as f32*step;let b=origin.1+j as f32*step;
            let Some(first)=CapShape::new(t,clips,Vector3::new(a.cos(),0.,a.sin())) else {continue;};
            let margin=prediction+(t.bore as f32+other_tube.map_or(0.,|(t,_)|t.bore as f32))*(1.-(step*0.5).cos());
            let found=if let Some((tube,planes))=other_tube {
                let Some(second)=CapShape::new(tube,planes,Vector3::new(b.cos(),0.,b.sin())) else {continue;};
                contact_support_map_support_map(pose,&first,&second,margin)
            }else{contact_support_map_support_map(pose,&first,other,margin)};
            if let Some(c)=found {if best.as_ref().is_none_or(|old|c.dist<old.dist) {best=Some(c);selected=(a,b);}}
        }}
    }
    let best=best.filter(|c|c.dist<=prediction);
    let Some(best)=best else {return Vec::new();};
    let mut out=vec![best];
    if !clips.is_empty() && best.normal1.y.abs()>0.999 && std::env::var_os("LEGOPHYS_NO_CLIP_FACE_WITNESSES").is_none() {
        // End-face contacts only (normal along the tube axis, local y): same
        // normal family, within the prediction band, at least 1 mm from every
        // kept point; deepest first, at most 8.
        seeds.retain(|c|c.dist<=prediction && c.normal1.dot(&best.normal1)>0.999);
        seeds.sort_by(|x,y|x.dist.total_cmp(&y.dist));
        for c in seeds {
            if out.len()>=8 {break;}
            if out.iter().all(|k|(k.point1-c.point1).norm()>=1.) {out.push(c);}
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
            for c in &rows {assert!((c.dist+0.2).abs()<2e-3,"tilt {tilt}: depth {}",c.dist);}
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
