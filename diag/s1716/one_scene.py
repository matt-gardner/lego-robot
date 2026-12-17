import sys
sys.path.insert(0, "/workspace/lp-mwm/rust/legophys/fasttests")
import scenes
fn, _ = scenes.SCENES[sys.argv[1]]
print(fn())
