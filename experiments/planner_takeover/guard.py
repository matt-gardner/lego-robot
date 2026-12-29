"""Piles of the short play that guards every new model (``other-commands/short-winner/piles.txt``, since 28 December 2026): never corrected, never trained on."""
from pathlib import Path


def guard_piles(data):
    """Their names; an error where the list is missing, so that no one trains on them unnoticed. ``data`` may also be a round's own data folder further down (``other-commands/dagger-8/data``)."""
    name, data = 'other-commands/short-winner/piles.txt', Path(data).resolve()
    path = next((folder / name for folder in data.parents if (folder / name).exists()), data.parent / name)
    if not (names := set(path.read_text().split())):
        raise ValueError(f'{path} names no piles')
    return names
