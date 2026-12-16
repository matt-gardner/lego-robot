"""Version identity: native (Cargo.toml) == package __version__ == wheel metadata.
usage: python check_version.py [expected]   (installed, non-editable wheel)"""
import sys
from importlib.metadata import version

import legophys
import legophys._native as native

meta = version("legophys")
found = {"native": native.__version__, "package": legophys.__version__, "metadata": meta}
assert len(set(found.values())) == 1, f"version mismatch: {found}"
if len(sys.argv) > 1:
    assert meta == sys.argv[1], f"expected {sys.argv[1]}, got {found}"
print("version OK", meta)
