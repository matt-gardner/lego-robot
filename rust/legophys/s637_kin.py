"""s637 sink kinematics: u9386 velocity/spin vs its single 3497 row. usage: s637_kin.py WHEELDIR FRAME TICKS"""
import os, sys
sys.argv += []
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s637_replay.py")).read().split("w = scene(f).build()")[0])
def R(q):
    w_, x, y, z_ = q
    return np.array([[1-2*(y*y+z_*z_), 2*(x*y-w_*z_), 2*(x*z_+w_*y)], [2*(x*y+w_*z_), 1-2*(x*x+z_*z_), 2*(y*z_-w_*x)],
                     [2*(x*z_-w_*y), 2*(y*z_+w_*x), 1-2*(x*x+y*y)]])
w = scene(f).build()
for t in range(T):
    w.step(1)
    P_ = np.array(w.poses()); V_ = np.array(w.velocities())
    pa, pb = P_[28], P_[33]
    va, vb = V_[28], V_[33]
    ra, rb = R(pa[3:]), R(pb[3:])
    for r in w.cached_pile_contact_geometry():
        if set(r["pair"]) == {29, 34} and r["solver_eligible"] and r["signed_gap_m"] < 0:
            nl = np.array(r["normal_body1"]); nw = ra @ nl
            pt = pa[:3] + ra @ np.array(r["point_body1_m"])
            print("t%d nloc %s nworld %s gap %.3f imp %.1e" % (t + 1, np.round(nl, 3), np.round(nw, 3), r["signed_gap_m"] * 1e3,
                  np.linalg.norm(r["solver_impulse_world_ns"])))
    print("   v9386 %s w %s axis %s  vn(com) %.1f mm/s  z %.3f  len(P) %d" % (np.round(vb[:3] * 1e3, 1), np.round(vb[3:], 2),
          np.round(rb[:, 2], 3), (vb[:3] @ np.array([0, 0, 1])) * 1e3, pb[2] * 1e3, len(P_)))
