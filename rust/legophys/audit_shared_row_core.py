"""Read-only mechanical arithmetic/order audit of the single shared original core."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
repo=Path(__file__).resolve().parents[2]
# __file__ is repo/rust/legophys/file: parents[2] is repo.
base='d6c24481c5ae314560eaba1e0e4e96e828f0fb01'
old=subprocess.check_output(['git','-C',str(repo),'show',base+':rust/legophys/src/arm/coupled.rs'],text=True)
new=(repo/'rust/legophys/src/arm/coupled/row_sweep.rs').read_text()
wrapper=(repo/'rust/legophys/src/arm/coupled.rs').read_text()
def body(text,needle):
    start=text.index('{',text.index(needle));depth=1;end=start+1
    while depth:
        depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[start+1:end-1]
def compact(text):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',text))
squeeze=body(old,'fn squeeze(').replace('self.rows','rows').replace('&self.dq','dq').replace('self.dq','*dq')
sweep=body(old,'pub fn sweep(')
sweep=re.sub(r'\s*#\[cfg\(all\(test, feature="python"\)\)\]\s*self\.passive_stage\(stage::Event::ArmSweep(?:Begin|End\{max_update_squared:residual\}),None,bodies,&\(\)\);','',sweep)
sweep=sweep.replace('for r in &mut self.rows','for r in rows.iter_mut()').replace('&mut self.dq','dq').replace('self.rows','rows').replace('self.dq','*dq').replace('self.paired','paired').replace('self.legacy','legacy').replace('self.squeeze()','squeeze(rows,dq)')
checks={}
for name,expected in [('squeeze',squeeze),('sweep',sweep)]:
    actual=body(new,('fn '+name+'('))
    assert compact(expected)==compact(actual),name+' arithmetic/order mismatch'
    checks[name]={'mechanical_parameter_substitution_only':True,'normalized_token_sha256':hashlib.sha256(compact(actual).encode()).hexdigest()}
assert 'fn squeeze(' not in wrapper
assert 'row_sweep::sweep(&mut self.rows,&mut self.dq,bodies,self.paired,self.legacy)' in wrapper
report={'schema':'single-shared-original-row-core-source-audit-v1','base':base,'checks':checks,'Robot_wrapper_calls_same_core':True,
        'old_detached_algorithm_copy_removed':True,'native_calls':0}
path=Path(sys.argv[1])
with path.open('x') as out:json.dump(report,out,indent=2);out.write('\n')
print(json.dumps(report,indent=2))
