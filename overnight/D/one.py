"""One-off stage for validation or explicit, non-overlapping worker partition."""
from post import *
kind=sys.argv[1];d=Path(sys.argv[2]);m=json.loads((d/'manifest.json').read_text());out=d/f'{kind}.json';assert not out.exists() and m['status']=='recorded'
# Queue sentinel while this explicitly routed worker owns the stage. No pass/check flag until result.
save(out,{'stage_running':True,'pid':os.getpid(),'started':now()})
try:ret=(export if kind=='images' else verify)(m,d)
except Exception:ret={'error':traceback.format_exc()}
save(out,ret|{'finished':now()})
if 'error' in ret:raise RuntimeError(ret['error'])
