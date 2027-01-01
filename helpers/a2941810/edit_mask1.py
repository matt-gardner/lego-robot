"""One-off edits: the render workers send the mask of the told piece beside the picture, if the dataset asks for it."""
import runpy

change = runpy.run_path(str(__import__('pathlib').Path(__file__).with_name('edit_common.py')))['change']
change('src/so101/control_model/dense_wrist.py', [('    def wrist_label_window(self, frames):', '''    def target_mask(self, frame):
        """Which pixels of this frame's picture show the told piece itself, ``[240, 320]``: nothing stands in front of it there. Empty if it is not in view."""
        self._show()
        return self.renderer.visible(self._bodies[[frame]], self._links[[frame]], self.target_index)[0][0, 0]

    def wrist_label_window(self, frames):''', 1)])
change('src/so101/control_model/dense_render_owner.py', [
    ("        accounting = p.finish_update(1)\n", "        accounting = p.finish_update(1)\n        mask = np.packbits(p.scene.target_mask(rows[0]['source_frame'])).tobytes() if request.get('target_mask') else None  # Of the very pose that was shown, shifted or not.\n", 1),
    ("        return dict(rgb=rgb, labels=rows,", "        return dict(rgb=rgb, **({'target_mask': mask} if mask is not None else {}), labels=rows,", 1)])
change('src/so101/control_model/rolling_native_loader.py', [
    ("catalog=self.catalog, off_path_seed=off_path_seed)\n", "catalog=self.catalog, off_path_seed=off_path_seed, **({'target_mask': True} if getattr(self.ds, 'target_mask', False) else {}))\n", 1),
    ("            assert payload.reads == 1\n", "            assert payload.reads == 1\n            if 'target_mask' in req:\n                sample['target_mask'] = torch.from_numpy(np.unpackbits(np.frombuffer(data['target_mask'], np.uint8)).reshape(240, 320).astype(bool))\n", 1)])
print('changed')
