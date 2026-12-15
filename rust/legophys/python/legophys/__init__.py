"""Rust dynamics. MuJoCo is used only by the optional scene compiler module."""
from ._native import World
from ._native import EngineError

__version__ = "0.6.9+prims1"
__all__ = ["World"]
