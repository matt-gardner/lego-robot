"""What does Dr.Jit compile for the first renders of two piles? Prints every kernel miss."""
from pathlib import Path
import sys
import time

import drjit as dr
import mitsuba as mi

from so101.control_model.dense_render_owner import Owner
from so101.sft_view import SftView, current
sys.path.insert(0, str(Path(__file__).parent))
from owner_bench import fixed_windows, request

data = Path(sys.argv[1])
root = data / 'sft/revisions' / current(data / 'sft')
view = SftView(root)
owner = Owner(root)
mi.set_variant('metal_ad_rgb')
dr.set_flag(dr.JitFlag.KernelHistory, True)
print({f.name: dr.flag(f) for f in dr.JitFlag.__members__.values()})
for w in fixed_windows(view, 2, 2):
    r = request(view, *w)
    began = time.monotonic()
    out = owner(r)
    t = out['telemetry']
    print(w[0][:6], r['episode']['task'], t['binding'], round(time.monotonic() - began, 2), flush=True)
    history = dr.kernel_history()
    print('  kernels', len(history), 'misses', sum(not k.get('cache_hit', True) for k in history),
          'build seconds', round(sum(k.get('backend_time', 0) for k in history) / 1e3, 2),
          'codegen', round(sum(k.get('codegen_time', 0) for k in history) / 1e3, 2),
          'execution', round(sum(k.get('execution_time', 0) for k in history) / 1e3, 2))
    for k in history:
        if k.get('backend_time', 0) > 200:
            ir = k['ir'].getvalue() if hasattr(k.get('ir'), 'getvalue') else str(k.get('ir'))
            print('   ', {a: b for a, b in k.items() if a != 'ir'}, 'ir bytes', len(ir), flush=True)
            Path(f"/tmp/rs/kernel_{k.get('hash')}.txt").write_text(ir)
owner.close()
