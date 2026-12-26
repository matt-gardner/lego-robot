"""Renderer-only IPC. Single controller, one outstanding request per spawn slot.

Submit per-slot increasing schedule ordinals (bounded lookahead may dispatch
across slots out of order); result addresses a token, never first completed. No trainer/model in this module.
"""
import multiprocessing as mp
import time
import traceback

from .dense_render_memory import MemoryWatch, footprint


def _worker(conn, catalog, renderer):
    owner = None
    try:
        while True:
            msg = conn.recv()
            if msg is None: break
            ordinal, request = msg
            try:
                if owner is None:
                    from .dense_render_owner import Owner
                    owner = Owner(catalog, renderer)
                result = owner(request)
                conn.send((ordinal, True, result))
                del result
            except Exception:
                details=traceback.format_exc();print('render_worker_failure',ordinal,request.get('episode',{}).get('recording_id'),request.get('offset'),details,flush=True)
                conn.send((ordinal, False, details))
                break  # never reuse partially rebound state
    except (EOFError,BrokenPipeError):
        pass
    finally:
        conn.close()
        if owner is not None: owner.close()


class DenseRenderPool:
    def __init__(self,nslots=4,*,catalog,renderer=None,limit_bytes=52*2**30,reserve_bytes=12*2**30,restart_bytes=None):
        """``restart_bytes``: a worker that has grown above this is replaced by a new one before its next request. Its pictures are the same, only its memory begins anew."""
        if type(nslots) is not int or not 1 <= nslots <= 8:
            raise ValueError('1..8 execution lanes required')
        self.start, self.restart_bytes, self.restarts = (str(catalog),renderer), restart_bytes, 0
        ctx = self.ctx = mp.get_context('spawn')
        self.procs, self.pipes = [], []
        self.pending = [None]*nslots
        self.highest = [-1]*nslots
        self.closed = False
        self.watch = None
        try:
            for i in range(nslots):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker,args=(child,str(catalog),renderer),name=f'dense-render-{i}',daemon=True)
                try:
                    proc.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.procs.append(proc)
                self.pipes.append(parent)
            self.watch = MemoryWatch(self.procs,limit_bytes,reserve_bytes)
        except BaseException:
            self.close()
            raise

    def _check(self, slot):
        if self.closed: raise RuntimeError(getattr(self,'failure','pool closed'))
        if self.watch.error: raise RuntimeError(self.watch.error)
        if type(slot) is not int or not 0 <= slot < len(self.pipes): raise ValueError('unknown slot')

    def _renew(self, slot):
        """Replace an idle worker."""
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(target=_worker,args=(child,*self.start),name=f'dense-render-{slot}',daemon=True)
        try:
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        old, pipe = self.procs[slot], self.pipes[slot]
        # The watch follows the new one before the old one ends: a process that is gone counts as an error there.
        self.procs[slot], self.pipes[slot] = proc, parent
        self.watch.replace(old, proc)
        pipe.send(None)
        pipe.close()
        old.join(10)
        if old.is_alive(): old.kill(); old.join(3)
        self.restarts += 1
        print('render_worker_restarted', slot, 'to give its memory back; restarts so far', self.restarts, flush=True)

    def submit(self,slot,ordinal,request):
        self._check(slot)
        if self.pending[slot] is not None: raise RuntimeError('slot already has outstanding request')
        if type(ordinal) is not int or ordinal <= self.highest[slot] or ordinal in self.pending: raise ValueError('expected unique active ordinal increasing within slot')
        if self.restart_bytes is not None and footprint(self.procs[slot].pid) > self.restart_bytes: self._renew(slot)
        self.pipes[slot].send((ordinal,request))
        self.pending[slot], self.highest[slot] = ordinal, ordinal

    def poll_ready(self,slot):
        self._check(slot)
        return self.pending[slot] is not None and self.pipes[slot].poll(0.)

    def result(self,slot,ordinal,timeout=600.):
        self._check(slot)
        if ordinal is None or self.pending[slot] != ordinal: raise ValueError('no such outstanding token')
        conn = self.pipes[slot]
        if not conn.poll(timeout): raise TimeoutError((slot,ordinal))  # still pending
        try:
            token, ok, value = conn.recv()
            if token != ordinal or not ok: raise RuntimeError(f'render error at {(slot, ordinal)}: {value}')
            value['telemetry'].update(slot=slot,ordinal=token,memory=self.watch.data.copy())
        except BaseException as err:
            self.failure=f'render failure slot={slot} ordinal={ordinal}: {err!r}';print(self.failure,flush=True)
            self.close()
            raise
        self.pending[slot] = None
        return value

    def close(self):
        if self.closed: return
        self.closed = True
        if self.watch is not None: self.watch.close()
        for i,(p,c) in enumerate(zip(self.procs,self.pipes)):
            try:
                if self.pending[i] is None: c.send(None)
                elif p.is_alive(): p.terminate()
            except (OSError, EOFError): pass
            c.close()
        deadline = time.monotonic()+3
        for p in self.procs:
            p.join(max(0.,deadline-time.monotonic()))
            if p.is_alive(): p.kill(); p.join(3)
            if not p.is_alive(): p.close()

    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
