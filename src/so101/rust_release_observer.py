"""Read-only per-native-tick conservative geometry release evidence.

MuJoCo is used ONLY for FK, never dynamics. World AABB distances of the actual
compiled collision cells bound separation from below. Overlapping bounds cannot
prove contact or release. No private poses/distances go to the action chooser.
"""
from __future__ import annotations

import numpy as np

from so101.rust_demonstrations import catalog_cell_vertices
from so101.rust_wrist_labels import apply_state


class ReleaseObserver:
    def __init__(self, model, data, mapping, target_name):
        import mujoco as mj

        self.model, self.data, self.mapping = model, data, mapping
        target = model.body(target_name).id
        active = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        weld = model.body_weldid[model.geom_bodyid]
        self.target_geoms = [int(g) for g in active if weld[g] == model.body_weldid[target]]
        self.jaw_geoms = []
        for joint_index in (4, 5):
            link = int(model.jnt_bodyid[joint_index])
            self.jaw_geoms.append([int(g) for g in active if weld[g] == model.body_weldid[link]])
        if not self.target_geoms or not all(self.jaw_geoms):
            raise ValueError('release requires both actual physical jaw geom populations')
        self.vertices = {}
        for geom in self.target_geoms:
            if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]].copy()
            elif model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
                local = catalog_cell_vertices(dict(kind='box', half_extents_m=model.geom_size[geom].tolist()))
            else:
                raise ValueError('unsupported explicit target cell in release observer')
            self.vertices[geom] = np.asarray(local)
        self.table = model.geom('table').id
        if model.geom_type[self.table] != mj.mjtGeom.mjGEOM_PLANE:
            raise ValueError('release observer requires actual table plane')

    def bounds(self, geom):
        """Conservative world bounds for compiled mesh/box and analytic primitives."""
        import mujoco as mj

        model, data = self.model, self.data
        rotation, center = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
        kind, size = model.geom_type[geom], model.geom_size[geom]
        if kind == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            points = model.mesh_vert[start:start+model.mesh_vertnum[mesh]] @ rotation.T+center
            return points.min(0), points.max(0)
        if kind == mj.mjtGeom.mjGEOM_BOX:
            extent = np.abs(rotation) @ size
        elif kind == mj.mjtGeom.mjGEOM_SPHERE:
            extent = np.full(3, size[0])
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            extent = np.abs(rotation[:, 2])*size[1]+size[0]
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            axis = rotation[:, 2]
            extent = np.sqrt(np.maximum(0., 1.-axis*axis))*size[0]+np.abs(axis)*size[1]
        else:
            # Compiled rbound sphere encloses unsupported finite primitives.
            extent = np.full(3, model.geom_rbound[geom])
        return center-extent, center+extent

    def measure(self, state):
        import mujoco as mj

        model, data = self.model, self.data
        apply_state(model, data, state, self.mapping)
        bounds = {g: self.bounds(g) for g in self.target_geoms+sum(self.jaw_geoms, [])}
        def lower_bound(a, b):
            alo, ahi = bounds[a]
            blo, bhi = bounds[b]
            return float(np.linalg.norm(np.maximum(np.maximum(alo-bhi, blo-ahi), 0.)))
        distances = [min(lower_bound(target, jaw) for target in self.target_geoms for jaw in jaws)
                     for jaws in self.jaw_geoms]
        normal = data.geom_xmat[self.table].reshape(3, 3)[:, 2]
        plane_origin = data.geom_xpos[self.table]
        gap = min(float(((local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]-plane_origin) @ normal).min())
                  for g, local in self.vertices.items())
        return dict(target_jaw_separation_lower_bounds_m=distances,
                    target_table_plane_gap_m=gap,
                    scope='fresh compiled collision-cell world AABB separation lower bounds at this native tick; overlapping bounds are inconclusive, NOT contact/force')
