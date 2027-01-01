from pathlib import Path

R = Path('/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask')


def change(name, pairs):
    """Each old text must be there exactly as often as given; nothing is written otherwise."""
    path = R / name
    text = path.read_text()
    for old, new, count in pairs:
        assert text.count(old) == count, (name, text.count(old), old[:80])
        text = text.replace(old, new)
    path.write_text(text)
