"""Live/pile-scene FrameRenderer variant. pathtrace_recordings.py stays byte-identical.

PrefilledFrameRenderer behaves exactly like production FrameRenderer, except that
whenever the base class (re)builds its reusable scene, the material values just
loaded into that scene are recorded in ``previous_materials``. Without this the
first incremental frame re-pushes every geom's BSDF (one Mitsuba shape update per
geom), which takes tens of seconds in many-part pile scenes. Later appearance
changes are still detected and pushed by the unchanged base update path.
"""
from __future__ import annotations

from so101.pathtrace_recordings import FrameRenderer


class PrefilledFrameRenderer(FrameRenderer):
    def render(self, data, frame: int):
        before = self.scene
        image = super().render(data, frame)
        if self.reuse_meshes and self.scene is not None and self.scene is not before:
            model, profile = self.model, self.profile
            for geom in self.visible:
                material = int(model.geom_matid[geom])
                rgb = model.mat_rgba[material, :3] if material >= 0 else model.geom_rgba[geom, :3]
                table = model.geom(geom).name == "table"
                self.previous_materials[geom] = (
                    tuple(profile["table_linear_rgb"] if table else rgb),
                    profile["table_roughness"] if table else profile["plastic_roughness"],
                    profile["plastic_ior"])
        return image
