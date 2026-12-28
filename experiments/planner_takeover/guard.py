"""Piles of the short play that guards every new model (``other-commands/short-winner/piles.txt``, since 28 December 2026): never corrected, never trained on."""
from pathlib import Path


def guard_piles(data):
    """Their names; an error where the list is missing, so that no one trains on them unnoticed."""
    return set((Path(data).resolve().parent / 'other-commands/short-winner/piles.txt').read_text().split())
