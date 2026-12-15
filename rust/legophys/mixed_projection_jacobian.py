"""Analytic generalized Jacobian of the unchanged frozen native row map.

Derivatives accelerate a numerical root ORACLE only. They do not change cones,
normal law, response matrices, finite-iteration dynamics or native tolerances.
"""
import numpy as np


def cap_derivative(vector,radius):
    length=np.linalg.norm(vector)
    if radius==0 and length==0:
        return np.zeros((3,3)),np.zeros(3)
    if length<=radius:
        return np.eye(3),np.zeros(3)
    unit=vector/length
    return radius/length*(np.eye(3)-np.outer(unit,unit)),unit


def jacobian(p,rows,offsets,response,free_velocity,inertia):
    dim=len(p)
    velocity=free_velocity+response@p
    identity=np.eye(dim)
    result=np.zeros((dim,dim))
    for row,offset in zip(rows,offsets):
        n=row['normal'];kn=n@row['k']@n
        if row['approach_speed'][0]>0:
            trial=p[offset]-(velocity[offset]+row['approach_speed'][0])/kn
            result[offset]=(identity[offset]-response[offset]/kn if trial>0 else np.zeros(dim))-identity[offset]
            continue
        e=identity[offset:offset+3];t=identity[offset+3:offset+6]
        v=velocity[offset:offset+3]
        load=n@p[offset:offset+3]
        dload=n@e
        next_load=max(0.,load-(n@v)/kn)
        dnext=dload-(n@response[offset:offset+3])/kn if next_load>0 else np.zeros(dim)
        if next_load==0:
            # Inactive normal branch: both original friction cones collapse to
            # zero, so next impulse/torque are constant zero, not interior maps.
            result[offset:offset+3]=-e
            result[offset+3:offset+6]=-t
            continue
        denominator=np.trace(row['k'])-kn
        trial=p[offset:offset+3]-(v+row['k']@n*(next_load-load))/denominator
        dtrial=e-(response[offset:offset+3]+np.outer(row['k']@n,dnext-dload))/denominator
        projection=np.eye(3)-np.outer(n,n)
        tangent=trial-n*(n@trial)
        cx,cr=cap_derivative(tangent,next_load)
        next_impulse=n*next_load+(tangent if np.linalg.norm(tangent)<=next_load else tangent*next_load/np.linalg.norm(tangent))
        dp=next_impulse-p[offset:offset+3]
        ddp=np.outer(n,dnext)+cx@projection@dtrial+np.outer(cr,dnext)-e
        result[offset:offset+3]=ddp
        x,y,z=row['arm']
        cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        angular_linear=inertia@cross+row['angular']@row['response'].T
        angular_k=inertia+row['angular']@row['spin_response'].T
        spin=velocity[offset+3:offset+6]+angular_linear@dp
        dspin=response[offset+3:offset+6]+angular_linear@ddp
        trial=p[offset+3:offset+6]-spin/np.trace(angular_k)
        dtrial=t-dspin/np.trace(angular_k)
        axial=n@trial
        if axial < -5*next_load:
            daxial=-5*dnext
        elif axial > 5*next_load:
            daxial=5*dnext
        else:
            daxial=n@dtrial
        tangent=trial-n*axial
        cx,cr=cap_derivative(tangent,.5*next_load)
        result[offset+3:offset+6]=np.outer(n,daxial)+cx@projection@dtrial+np.outer(cr,.5*dnext)-t
    return result


def original_map(p,rows,offsets,response,free_velocity,inertia):
    """Independent value implementation; final acceptance still uses native sweep."""
    v=free_velocity+response@p
    delta=np.zeros_like(p)
    for row,offset in zip(rows,offsets):
        n=row['normal'];kn=n@row['k']@n
        if row['approach_speed'][0]>0:
            delta[offset]=max(0.,p[offset]-(v[offset]+row['approach_speed'][0])/kn)-p[offset]
            continue
        impulse=p[offset:offset+3];torque=p[offset+3:offset+6]
        load=n@impulse
        next_load=max(0.,load-(n@v[offset:offset+3])/kn)
        trial=impulse-(v[offset:offset+3]+row['k']@n*(next_load-load))/(np.trace(row['k'])-kn)
        tangent=trial-n*(n@trial);length=np.linalg.norm(tangent)
        if length>next_load:tangent*=next_load/length
        dp=n*next_load+tangent-impulse
        x,y,z=row['arm'];cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        linear=inertia@cross+row['angular']@row['response'].T
        angular=inertia+row['angular']@row['spin_response'].T
        spin=v[offset+3:offset+6]+linear@dp
        trial=torque-spin/np.trace(angular);axial=n@trial
        rolling=trial-n*axial;length=np.linalg.norm(rolling)
        if length>.5*next_load:rolling*=.5*next_load/length
        delta[offset:offset+3]=dp
        delta[offset+3:offset+6]=n*np.clip(axial,-5*next_load,5*next_load)+rolling-torque
    return delta
