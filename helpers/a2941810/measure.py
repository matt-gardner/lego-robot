"""How much weight the box loss needs in the base model, measured with the real batches of the coming run. Changes no saved weights.

usage: measure.py PREPARED.json [small]      PREPARED belongs to a scratch copy staged like the real run; ``small``: two rows per batch, one render worker, at most LIMIT GB
The predictor alone first learns to do without the box, on fixed features. Then, batch by batch, the gradient of the box loss in the base model is compared
with that of the action loss. Printed: the share at which the box part is .4 of the action part, over the batches.
"""
import json, os, sys, threading, time
from pathlib import Path
if __name__ != '__mp_main__': prepared = json.loads(Path(sys.argv[1]).read_text()); os.environ.update(prepared['env']); sys.path[:0] = [prepared['env']['PYTHONPATH']]
SMALL = sys.argv[2:] == ['small']; os.environ.setdefault('LIMIT', '11' if SMALL else '90')
MAIN, EXTRA, WANTED = (4, 2, .4) if SMALL else (10, 4, .4)


def drop(argv, flag, values=1):
    if flag in argv: i = argv.index(flag); del argv[i:i + 1 + values]


def main():
    import trial
    threading.Thread(target=trial.watch, daemon=True).start(); began = time.time(); note = lambda *a: print(f'{time.time() - began:5.0f} s', *a, flush=True)
    import numpy as np, torch
    from so101 import corrections as C, train_entity_sim as T
    from so101.control_model import rolling_native_loader as L
    import so101.control_model.modeling_entity_smolvla as M
    Real, held = L.NativeRolling, {}
    restore, prefetched = T.restore_training_state, C.Prefetched
    def keep_policy(state, policy, *a, **k): held['policy'] = policy; return restore(state, policy, *a, **k)
    T.restore_training_state = keep_policy

    class Kept(prefetched):
        def __init__(self, batches, count, state=None):
            note('everything is open')
            while not (Path(__file__).parent / 'gpu_free').exists(): time.sleep(1)  # Written when the Gallery has said so.
            if SMALL:  # One renderer at a time.
                self.ready = [batches.batch(count) for _ in range(EXTRA)]; batches.close()
            else: prefetched.__init__(self, batches, count, state); self.ready = None
            held['extra'] = self
        def next(self): return self.ready.pop(0) if SMALL else prefetched.next(self)
        def close(self): SMALL or prefetched.close(self)
    C.Prefetched = Kept

    class Loader(Real):
        def __init__(self, *a, **k): self.__dict__['wait'] = a, dict(k, **({'workers': 1} if SMALL else {}))
        def close(self): 'wait' in self.__dict__ or Real.close(self)
        def get_batch(self, n):
            a, k = self.__dict__.pop('wait'); Real.__init__(self, *a, **k); main_batches = []
            for _ in range(MAIN): main_batches.append(Real.get_batch(self, 32)[0]); self.committed(32)
            extra = [held['extra'].next() for _ in range(EXTRA)]; note(MAIN, 'ordinary batches and', EXTRA, 'of corrections are rendered'); self.close(); held['extra'].close()
            measure(held['policy'], main_batches, extra); raise SystemExit(0)
    L.NativeRolling = Loader

    def cut(batch, rows=2):
        n = len(batch['actions']); found = {k: v[:rows] if isinstance(v, torch.Tensor) and len(v) == n or isinstance(v, list) and len(v) == n else v for k, v in batch.items()}
        if isinstance(batch['roles'], list) and len(batch['roles']) != n: found['roles'] = [r[:rows] for r in batch['roles']]
        return found

    def measure(policy, ordinary, extra):
        config, model = policy.model.entity_config, policy.model
        if SMALL: ordinary, extra = [cut(b) for b in ordinary], [cut(b) for b in extra]
        in_head = lambda n: 'tracking_head' in n or 'entity_to_expert' in n
        base = [p for n, p in policy.named_parameters() if p.requires_grad and not in_head(n)]; head = [p for n, p in policy.named_parameters() if in_head(n)]
        def losses(batch, seed):
            torch.manual_seed(seed); torch.mps.manual_seed(seed)
            return T.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=len(batch['actions']))
        own, kept = M.EntityVLAFlowMatching._tracking_predictions, []
        def remember(self, s, e, *, detach_features=False): kept.append((s.detach(), e.detach())); return own(self, s, e, detach_features=detach_features)
        M.EntityVLAFlowMatching._tracking_predictions = remember; model.box_to_base = 0.; places = []
        with torch.no_grad():
            for draw in range(2):
                for b in [*ordinary[:MAIN // 2], *extra[:EXTRA // 2]]: losses(b, draw); places.append(b)
        M.EntityVLAFlowMatching._tracking_predictions = own; note('features kept,', sum(len(s) for s, _ in kept), 'examples')
        rows = torch.unique(torch.cat([e.float().cpu().reshape(-1, e.shape[-1]) for _, e in kept]), dim=0); note('the predictor is given', len(rows), 'different embeddings: roles only, no box')
        optimizer, order, track = torch.optim.AdamW(head, lr=1e-4, weight_decay=0), np.random.default_rng(0), []
        width = model.config.max_action_dim
        for step in range(60 if SMALL else 400):
            k = int(order.integers(len(places))); b = places[k]; n = len(b['actions']); zero = torch.zeros(n, 50, width, device='mps')
            loss = T.supervised_loss_terms((zero, *own(model, *kept[k], detach_features=True), zero), b, b['entity_mask'].bool().to('mps'), 'mps', 1., 1., .1)['box_loss']
            optimizer.zero_grad(); loss.backward(); optimizer.step(); track.append(loss.detach())
        track = torch.stack(track).cpu().numpy(); part = max(1, len(track) // 8); note('predictor alone, box loss', [round(float(track[i:i + part].mean()), 3) for i in range(0, len(track), part)])
        kept.clear(); model.box_to_base = 1.; found = {'ordinary': [], 'corrections': []}; torch.mps.empty_cache()
        for kind, batches in (('ordinary', ordinary[MAIN // 2:]), ('corrections', extra[EXTRA // 2:])):  # Not those it learned on.
            for i, b in enumerate(batches):
                out = losses(b, 100 + i)[0]
                act = torch.autograd.grad(out['action_loss'], base, retain_graph=True, allow_unused=True); box = torch.autograd.grad(out['box_loss'], base, allow_unused=True)
                pairs = [(a.float() if a is not None else torch.zeros_like(x).float(), x.float() if x is not None else torch.zeros_like(a).float()) for a, x in zip(act, box) if a is not None or x is not None]
                size = lambda j: float(torch.stack([p[j].square().sum() for p in pairs]).sum()) ** .5; one, two = size(0), size(1); dot = float(torch.stack([(a * x).sum() for a, x in pairs]).sum())
                found[kind].append(WANTED * one / two); note(kind, i, f"action loss {float(out['action_loss']):.4f} gradient {one:.3f} | box loss {float(out['box_loss']):.4f} gradient in the base {two:.3f} | cosine {dot / one / two:+.3f} | share for {WANTED}: {WANTED * one / two:.4f}")
                del act, box, pairs, out
        shares = np.array(found['ordinary']); note('SHARE ordinary: low', round(float(shares.min()), 4), 'median', round(float(np.median(shares)), 4), 'high', round(float(shares.max()), 4), '| corrections', [round(x, 4) for x in found['corrections']])
        print(f'MEASURED in {time.time() - began:.0f} s, peak {trial.peak:.1f} GB, MPS {torch.mps.driver_allocated_memory() / 1e9:.1f} GB', flush=True)

    argv = list(prepared['argv'][3:]); [drop(argv, f) for f in ('--validation-from', '--same-state')]; sys.argv = ['train_entity_sim', *argv]; T.main()


if __name__ == '__main__': main()
