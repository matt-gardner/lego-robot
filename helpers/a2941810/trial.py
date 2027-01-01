"""The real trainer, small enough to run beside the Gallery: 2 ordinary and 2 corrections per step, 3 steps, nothing kept. Finds crashes and wrong tensors, not speed.

usage: trial.py PREPARED.json       a run staged by stage_rolling_continuation.py into a scratch folder
Differences from the real run: full batches are rendered, but the model gets their first two rows; the corrections are rendered first and their
renderer is closed; the scoring sets are cut down; one render worker. It ends itself above LIMIT GB, own render processes included.
"""
import json, os, sys, threading, time
from pathlib import Path
MAIN = __name__ != '__mp_main__'  # A render process imports this file too and needs none of it.
if MAIN: prepared = json.loads(Path(sys.argv[1]).read_text()); os.environ.update(prepared['env']); sys.path[:0] = [prepared['env']['PYTHONPATH']]
import psutil
LIMIT = float(os.environ.get('LIMIT', 11)); peak = 0.


def watch():
    global peak
    from so101.control_model.dense_render_memory import footprint
    me = psutil.Process()
    while True:
        total = 0
        for p in (me, *me.children(recursive=True)):
            try: total += footprint(p.pid)
            except Exception: pass
        peak = max(peak, total / 1e9)
        if total / 1e9 > LIMIT:
            print(f'TRIAL STOPPED: {total / 1e9:.1f} GB', flush=True)
            for p in me.children(recursive=True): p.kill()
            os._exit(3)
        time.sleep(1)


def main():
    threading.Thread(target=watch, daemon=True).start()
    import numpy as np, torch
    from so101 import corrections as C, same_state as S, train_entity_sim as T
    from so101.control_model import dense_validation as V, rolling_native_loader as L

    Real = L.NativeRolling

    class Lazy(Real):
        """Starts its render worker only when the first batch is wanted."""
        def __init__(self, *args, **kw): self.__dict__['_wait'] = args, kw
        def begin(self):
            if '_wait' in self.__dict__:
                args, kw = self.__dict__.pop('_wait'); print('main loader starts', flush=True); Real.__init__(self, *args, **dict(kw, workers=1))
        def get_batch(self, n): self.begin(); return Real.get_batch(self, n)
        def close(self):
            if '_wait' not in self.__dict__: Real.close(self)

    class Before:
        """All batches of corrections, rendered one after the other; then the renderer closes."""
        def __init__(self, batches, count, state=None):
            self.kept = []
            for _ in range(4): self.kept.append((batches.batch(count), batches.windows.state(), dict(batches.drawn)))
            batches.close(); self.state, self.moments = self.kept[0][1], {}
            first = self.kept[0][0]; print('corrections ready', {k: tuple(v.shape) for k, v in first.items() if hasattr(v, 'shape')}, 'noise shared by', first['noise_of'].tolist(), self.kept[0][2], flush=True)
        def next(self): batch, self.state, self.moments = self.kept.pop(0); return batch
        def close(self): pass
    C.Prefetched = Before
    own = S.SameState.__init__
    S.SameState.__init__ = lambda self, *a, **k: own(self, *a, **dict(k, most=2, draws=1))
    samples = V.DenseValidationPanel.build
    def few(self):
        report = self.ds.view.report; keep, seen = [], set()
        for index, (episode, offset) in enumerate(self.ds.samples):
            name = self.ds.episodes[episode][1]['recording_id']; command = report['recordings'][name]['command']
            if command not in seen or any(n == name for n, _ in keep): seen.add(command); keep.append((name, index))
        inside = self.ds.samples; self.ds.samples = [inside[i] for _, i in keep]
        V.WINDOWS = 1; V.spread.__defaults__ = (None, 1, V.HORIZON)
        samples(self)
    V.DenseValidationPanel.build = few

    losses, calls = T.supervised_batch_losses, []
    def small(policy, batch, config, device, mode, matched, *rest, **kw):
        rows = len(batch['actions'])
        plain = not kw.get('sample_actions') and kw.get('window_seeds') is None  # Scoring keeps its batches.
        if plain and torch.is_grad_enabled() and rows > 2:
            batch = {k: v[:2] if hasattr(v, '__len__') and not isinstance(v, str) and len(v) == rows else v for k, v in batch.items()}; kw['micro_batch_size'] = 2
            if isinstance(batch['roles'], list): batch['roles'] = [r[:2] for r in batch['roles']]
        out = losses(policy, batch, config, device, mode, matched, *rest, **kw)
        if plain and torch.is_grad_enabled():
            named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]; head = lambda n: 'tracking_head' in n or 'entity_to_expert' in n
            share, policy_model = policy.model.box_to_base, policy.model
            grads = torch.autograd.grad(out[0]['box_loss'], [p for _, p in named], retain_graph=True, allow_unused=True)
            size = lambda pick: float(sum((g.float() ** 2).sum() for (n, _), g in zip(named, grads) if g is not None and pick(n))) ** .5
            act = torch.autograd.grad(out[0]['action_loss'], [p for _, p in named], retain_graph=True, allow_unused=True)
            print(json.dumps(dict(call=len(calls), rows=len(batch['actions']), box_share=round(share, 4), box_gradient_in_base=size(lambda n: not head(n)), box_gradient_in_predictor=size(head),
                                  action_gradient_in_base=float(sum((g.float() ** 2).sum() for (n, _), g in zip(named, act) if g is not None and not head(n))) ** .5, losses={k: round(float(v), 4) for k, v in out[0].items()})), flush=True)
            calls.append(1)
        return out
    T.supervised_batch_losses = small
    T.BOX_RAMP = 2  # So that the box loss already counts in these few steps.

    # The predictor must not see the box: its answer may not change when only the box given to it does.
    import so101.control_model.modeling_entity_smolvla as M
    told = M.EntityVLAFlowMatching._tracking_predictions
    seen = []
    def check(self, suffix, entity, **kw):
        if self.entity_config.role_only_tracking and torch.is_grad_enabled() and len(seen) < 6:
            rows = entity.detach().float().cpu().reshape(-1, entity.shape[-1]); seen.append(1)
            print(f'predictor is given {len(torch.unique(rows, dim=0))} different embeddings for {len(rows)} pieces and goals with different boxes', flush=True)
        return told(self, suffix, entity, **kw)
    M.EntityVLAFlowMatching._tracking_predictions = check
    L.NativeRolling = Lazy
    sys.argv = ['train_entity_sim', *prepared['argv'][3:]]; began = time.time()
    T.main(); print(f'TRIAL DONE in {time.time() - began:.0f} s, peak {peak:.1f} GB', flush=True)


if __name__ == '__main__': main()
