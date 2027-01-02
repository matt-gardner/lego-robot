"""Runs INSIDE the trainer (by lldb, at a safe point of the interpreter): replaces a render worker that hangs in the GPU driver, hands over what was queued for it, and withdraws the one try whose picture was lost with it."""
import traceback

LOG = open('/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/rescue-worker.log', 'a')


def rescue(pid):
    import gc
    import multiprocessing
    import queue

    import so101.rollout_policy as rp

    steps = next(o for o in gc.get_objects() if type(o).__name__ == 'generator' and o.gi_code.co_name == 'play_steps' and o.gi_frame is not None)
    own = steps.gi_frame.f_locals
    renders, running, slots, policy = own['renders'], own['running'], own['slots'], own['policy']
    k = next(i for i, p in enumerate(renders.processes) if p.pid == pid)
    renders.processes[k].kill()
    renders.processes[k].join(5)
    left = []
    try:
        while True:
            left.append(renders.jobs[k].get(timeout=.5))
    except queue.Empty:
        pass
    queued, shown = {job[0] for job in left}, {slots.index(place) for place, _ in own['rendered']}
    lost = [slots.index(place) for place in running if place[1] not in place[0].waiting and slots.index(place) not in queued | shown and renders.home[renders.shows[slots.index(place)]] == k]
    print('worker', k, 'queued', sorted(queued), 'lost', lost, 'running', len(running), 'pending', renders.pending, file=LOG, flush=True)
    assert len(lost) <= 2, 'more lost than one picture: nothing done'
    context = multiprocessing.get_context('spawn')
    renders.jobs[k] = context.Queue()
    renders.processes[k] = context.Process(target=rp._render, args=(k, renders.jobs[k], renders.done, policy.config, policy.normalization, dict(keep_piles=6), 6, renders.errors), daemon=True)
    renders.processes[k].start()
    for job in left:
        renders.jobs[k].put(job)
    for key in lost:
        client, slot = slots[key]
        renders.pending -= 1
        client.abandon(slot, running[slots[key]].name)
        print('withdrawn', running[slots[key]].name, file=LOG, flush=True)
    print('new worker', renders.processes[k].pid, file=LOG, flush=True)


try:
    rescue(RESCUE_PID)
except BaseException:
    print(traceback.format_exc(), file=LOG, flush=True)
