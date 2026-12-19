"""Opt-in per-scene replay of the stock wrist render only.

The caller still updates all poses and the acceleration structure via _frame,
OUTSIDE of the recording. The native scene and current seed are explicit JIT
inputs. There is no pixel cache, cross-scene compiled callable, or fallback.
"""
import drjit as dr
import mitsuba as mi
import numpy as np

from so101.control_model.dense_wrist import DenseWristScene


def _stock_trace(scene, seed):
    return mi.render(scene, sensor=0, spp=1024, seed=seed)


class ReplayWristScene(DenseWristScene):
    def __init__(self, path, *, variant='metal_ad_rgb'):
        if variant != 'metal_ad_rgb':
            raise ValueError('Experimental graph replay is Metal-only')
        super().__init__(path, variant=variant)
        if self._profile['samples'] != 1024:
            raise ValueError('This experiment is pinned to 1024 spp')
        self.trace_graph = dr.freeze(_stock_trace, limit=2)

    def _render(self, sensor, seed):
        if sensor != 0:
            raise ValueError('This experiment supports wrist RGB only')
        # A Python int would make each new frame seed a new specialization.
        # New seed is a width-one JIT input, never a captured literal.
        pix = self.trace_graph(self._sc, dr.opaque(mi.UInt32, seed))
        # Identical conversion/readback to RecordedPhotoRenderer._render.
        return np.array(mi.Bitmap(pix*self._profile['exposure_gain']).convert(
            mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True), copy=True)


class SharedMaterialReplayWristScene(ReplayWristScene):
    """Same live trace and seed; intern complete solid BSDF specs during open only."""
    scene_local_materials = True
