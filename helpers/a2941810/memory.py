"""Every 20 s until the trainer ends: memory by process, read only. One JSON line each in memory.jsonl."""
import json, re, subprocess, sys, time
from pathlib import Path
O = Path('/Volumes/App Storage/lego-robot-data/outputs') / (sys.argv[1] if len(sys.argv) > 1 else 'entity-sft-corrections-1'); F = Path(__file__).parent / ('memory2.jsonl' if len(sys.argv) > 1 else 'memory.jsonl'); pid = json.loads((O / 'local_process.json').read_text())['pid']
run = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
while run('ps', '-o', 'pid=', '-p', str(pid)).strip():
    kids = run('pgrep', '-P', str(pid)).split(); size = {}
    for p in [str(pid), *kids]:
        m = re.search(r'phys_footprint: ([\d.]+) (KB|MB|GB)', run('footprint', p)); size[p] = round(float(m[1]) * {'KB': 1e-6, 'MB': 1e-3, 'GB': 1}[m[2]], 2) if m else None
    vm = dict(re.findall(r'"?([^":\n]+)"?:\s+(\d+)\.', run('vm_stat'))); page = 16384 / 1e9
    s = {}
    try:
        t = (O / 'sync_status.json').read_text(); log = (O / 'training/sft_training.json').read_text()[-4000:]; m = re.findall(r'"mps_driver_allocated_bytes": (\d+)', log); s['mps_gb'] = round(int(m[-1]) / 1e9, 1) if m else None; n = re.findall(r'"step": (\d+)', log); s['step'] = int(n[-1]) if n else None
    except Exception: pass
    F.open('a').write(json.dumps(dict(at=time.strftime('%T'), processes=size, swap=run('sysctl', '-n', 'vm.swapusage').split('used = ')[1].split()[0], **s, **{k.strip().replace('Pages ', ''): round(int(v) * page, 1) for k, v in vm.items() if k.strip() in ('Pages free', 'Pages wired down', 'Pages active', 'Pages inactive', 'Pages occupied by compressor', 'File-backed pages', 'Anonymous pages')})) + '\n'); time.sleep(20)
