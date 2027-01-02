"""Simultaneous sampled process memory, not sum of individual high-water marks."""
import ctypes as C
import os
import sys
import threading
import time

import psutil


class _Usage(C.Structure):  # Darwin rusage_info_v0
    _fields_ = [('uuid', C.c_uint8*16)] + [(s,C.c_uint64) for s in
        ('user','sys','pkg','intr','pageins','wired','resident','footprint','start','exit')]


def footprint(pid):
    """Bytes a process takes up, with what is compressed or swapped; on other systems than the Mac what is resident."""
    if sys.platform != 'darwin':
        return psutil.Process(pid).memory_info().rss
    info, usage = _Usage(), C.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
    usage.argtypes, usage.restype = [C.c_int, C.c_int, C.c_void_p], C.c_int
    if usage(pid, 0, C.byref(info)) != 0:
        raise RuntimeError(f'footprint unavailable for {pid}')
    return info.footprint


class MemoryWatch:
    def __init__(self, workers, limit, reserve):
        self.workers = workers
        self.procs = [psutil.Process(pid) for pid in [os.getpid(), *(w.pid for w in workers)]]
        self.limit, self.reserve = limit, reserve
        self.error = None
        self.stop = threading.Event()
        self.usage = None
        if sys.platform == 'darwin':
            self.usage = C.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
            self.usage.argtypes = [C.c_int,C.c_int,C.c_void_p]
            self.usage.restype = C.c_int
        self.data = dict(samples=0, peak_workers_bytes=0,peak_with_parent_bytes=0,min_available_bytes=None,
                         max_sample_gap_s=0., metric='physical_footprint' if self.usage else 'rss')
        self.last = time.monotonic()
        self.lock = threading.Lock()  # A worker is not replaced in the middle of a sample.
        self.sample()
        self.thread = threading.Thread(target=self.monitor,daemon=True)
        self.thread.start()

    def replace(self, old, new):
        """Watch the process ``new`` in place of ``old``. ``self.workers`` is the pool's own list and has it already."""
        with self.lock:
            self.procs = [psutil.Process(new.pid) if p.pid == old.pid else p for p in self.procs]

    def sample(self):
        with self.lock:
            self._sample()

    def _sample(self):
        values = []
        for p in self.procs:
            if self.usage:
                info = _Usage()
                if self.usage(p.pid,0,C.byref(info)) != 0:
                    raise RuntimeError(f'footprint unavailable for {p.pid}')
                values.append(info.footprint)
            else:
                values.append(p.memory_info().rss)
        avail = psutil.virtual_memory().available
        total = sum(values)
        now = time.monotonic()
        d = self.data.copy()
        if total >= d['peak_with_parent_bytes']:
            d['peak_with_parent_bytes'] = total
            d['bytes_at_peak'] = dict(zip([p.pid for p in self.procs],values))
        d.update(samples=d['samples']+1,peak_workers_bytes=max(d['peak_workers_bytes'],sum(values[1:])),
                 min_available_bytes=min(d['min_available_bytes'] or avail,avail),
                 max_sample_gap_s=max(d['max_sample_gap_s'],now-self.last))
        self.last, self.data = now, d
        if total > self.limit or avail < self.reserve:
            raise MemoryError(f'combined process memory or system headroom limit reached: {d}')

    def monitor(self):
        try:
            while not self.stop.wait(.2):
                self.sample()
        except Exception as exc:
            self.error = str(exc)
            for w in self.workers:
                if w.is_alive(): w.terminate()

    def close(self):
        self.stop.set()
        self.thread.join()
