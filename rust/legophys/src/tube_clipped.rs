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
    match (asupport,bsupport) {(Some(a),Some(b))=>contact_support_map_support_map(pose,a,b,prediction).into_iter().collect(),_=>Vec::new()}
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
    let mut consider=|a:f32,b:f32,margin:f32| {
        let Some(first)=CapShape::new(t,clips,Vector3::new(a.cos(),0.,a.sin())) else {return;};
        let found=if let Some((tube,planes))=other_tube {
            let Some(second)=CapShape::new(tube,planes,Vector3::new(b.cos(),0.,b.sin())) else {return;};
            contact_support_map_support_map(pose,&first,&second,margin)
        }else{contact_support_map_support_map(pose,&first,other,margin)};
        if let Some(c)=found {if best.as_ref().is_none_or(|old|c.dist<old.dist) {best=Some(c);selected=(a,b);}}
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
    best.filter(|c|c.dist<=prediction).into_iter().collect()
}

/// A clipped annulus lying with one of its flat faces (an end face or a cut
/// plane) on a box face. The general producer returns only the deepest
/// witness, a pivot on which a plate rocks and sinks. Emit every material
/// vertex of that face, with exact depth from the snapped box-face plane.
pub(crate) fn flat_face(t:&Tube,clips:&[ClipPlane],pose:&Isometry3<f32>,half:Vector3<f32>,
    found:&[Contact],margin:f32)->Option<Vec<Contact>> {
    let first=found.first()?;
    let n1=first.normal1.cast::<f64>();
    let (r,h)=(t.outer.radius as f64,t.outer.half_height as f64);
    let solid=ConvexCylinder::new(r,h,clips)?;
    let face=solid.planes.iter().find(|p|n(p).dot(&n1)>0.999)?.clone();
    let rot=pose.rotation.cast::<f64>();
    let (i,d)=(0..3).map(|i|(i,(rot*D::ith(i,1.)).dot(&n1)))
        .max_by(|a,b|a.1.abs().total_cmp(&b.1.abs()))?;
    if d.abs()<0.999 {return None;}
    // The producer's own box-side witness must lie on that box face (not a
    // distant parallel face of the slab, cf. F3).
    let w2=first.point2.cast::<f64>();
    if (w2[i]*-d.signum()-half[i] as f64).abs()>1e-3*(half[i] as f64).max(1.) {return None;}
    let nb=rot*D::ith(i,d.signum());
    let plane=nb.dot(&pose.translation.vector.cast::<f64>())-half[i] as f64;
    let scale=r.max(h).max(face.offset_mm.abs()).max(1.);
    let mut out=Vec::new();
    for p in &solid.points {
        if (n(&face).dot(p)-face.offset_mm).abs()>1e-9*scale {continue;}
        if p.x.hypot(p.z)<t.bore-1e-9*scale {continue;} // bore: no material
        let dist=plane-nb.dot(p);
        if dist>margin as f64 {continue;}
        let q=pose.cast::<f64>().inverse_transform_point(&(Point3::from(*p)+nb*dist));
        if (0..3).any(|j|j!=i && q[j].abs()>half[j] as f64+1e-4) {continue;}
        if out.iter().any(|c:&Contact|(c.point1.coords.cast::<f64>()-p).norm()<1e-6*scale) {continue;}
        let n32=nb.cast::<f32>();
        out.push(Contact::new(Point3::from(p.cast::<f32>()),q.cast::<f32>(),
            rapier3d::na::Unit::new_normalize(n32),rapier3d::na::Unit::new_normalize(pose.rotation.inverse()*-n32),dist as f32));
    }
    (out.len()>=2).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn pure_clipped_arch_plate_face_down_has_full_face_support() {
        // 15254-like arch plate: 48x19.2 mm rectangle minus an r=16 bore,
        // 1.6 mm thick; lying on a table on its end face.
        let t=Tube{outer:Cylinder::new(0.8,30.74),bore:16.};
        let clips=[plane(D::x(),24.),plane(D::z(),0.),plane(-D::x(),24.),plane(-D::z(),19.2)];
        well_formed(&t.outer,16.,&clips).unwrap();
        let table=rapier3d::parry::shape::Cuboid::new(Vector3::new(400.,10.,400.));
        for pen in [0.002f32,0.05] {
            let pose=Isometry3::translation(0.,-(0.8-pen)-10.,0.);
            let found=contact(&t,&clips,&pose,&table,None,0.02);
            assert!(!found.is_empty());
            let face=flat_face(&t,&clips,&pose,table.half_extents,&found,0.02).expect("face");
            assert_eq!(face.len(),4,"{face:?}");
            for c in &face {
                assert!((c.dist+pen).abs()<1e-4 && c.normal1.y < -0.9999,"{c:?}");
                assert!((c.point1.x.abs()-24.).abs()<1e-3,"corner {c:?}");
            }
        }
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
