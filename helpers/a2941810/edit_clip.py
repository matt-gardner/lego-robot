"""lessons.py: the gradient of the new weights (told distance) is cut by itself, so that it cannot shrink the steps of all others, and is logged apart. Run once."""
from pathlib import Path

file = Path(__file__).parent / 'lessons.py'
text = file.read_text()
for old, new in [
    ("            size = float(torch.nn.utils.clip_grad_norm_(list(learns.values()), 10.))\n            if not np.isfinite(size):\n",
     "            size = float(torch.nn.utils.clip_grad_norm_([p for p in learns.values() if id(p) not in new], 10.))\n            new_size = float(torch.nn.utils.clip_grad_norm_([p for p in learns.values() if id(p) in new], 10.)) if new else 0.\n            if not np.isfinite(size + new_size):\n"),
    ("            found.append(dict(sft.last, gradient=size))\n",
     "            found.append(dict(sft.last, gradient=size, **({'gradient of new weights': new_size, 'new weights, spread': float(next(p for p in learns.values() if id(p) in new).detach().std())} if new else {})))\n"),
]:
    assert text.count(old) == 1, old
    text = text.replace(old, new)
compile(text, 'lessons.py', 'exec')
part = file.with_suffix('.part')
part.write_text(text)
part.replace(file)
print('changed')
