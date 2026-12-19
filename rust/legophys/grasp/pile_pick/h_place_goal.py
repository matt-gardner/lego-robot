"""Bind route predictions to the requested PLACE goal. Predictions never revise a supplied command."""
import numpy as np


def xy(value):
    arr=np.asarray(value.split(',') if isinstance(value,str) else value,dtype=float)
    if arr.shape!=(2,) or not np.isfinite(arr).all():raise ValueError('invalid PLACE goal XY')
    return arr.copy()


def face(value):
    if value not in ('+X','-X','+Y','-Y','+Z','-Z'):raise ValueError('invalid signed object-local face')
    return 'XYZ'.index(value[1]),1 if value[0]=='+' else -1


def source_request(frozen):
    # Old receipts do not distinguish generated placeholders. Protect any recorded destination by default.
    origin=frozen.get('place_goal_origin','explicit' if 'goal_xy' in frozen else 'unspecified')
    if origin not in ('explicit','unspecified'):raise ValueError('unknown PLACE goal origin')
    goal=xy(frozen['goal_xy']) if origin=='explicit' else None
    signed=frozen.get('signed_face');return goal,face(signed) if signed is not None else None


def bind_route(predicted_xy, predicted_object_up, requested_xy, requested_face):
    predicted_xy=xy(predicted_xy); goal=predicted_xy if requested_xy is None else xy(requested_xy)
    err=float(np.linalg.norm(predicted_xy-goal)*1000);tilt=None
    if requested_face is not None:
        axis,sign=requested_face;up=np.asarray(predicted_object_up,dtype=float)
        if up.shape!=(3,) or not np.isfinite(up).all():raise ValueError('invalid predicted orientation')
        tilt=float(np.degrees(np.arccos(np.clip(sign*up[axis],-1,1))))
    ok=err<=10 and (tilt is None or tilt<=5)
    return dict(eligible=ok,goal_xy_m=goal.tolist(),predicted_xy_m=predicted_xy.tolist(),predicted_error_mm=err,predicted_face_tilt_deg=tilt)
