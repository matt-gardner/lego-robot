"""Without the look-first grasps whose way is over 1.4 times the straight one (coordinator, Dec 27): their old versions stay."""


def without(remake, use, about, replaced):
    named = [line.split()[1] for line in (remake / 'detours.txt').read_text().splitlines() if line.strip()]
    out = [[rid for rid in use if name in (about[rid]['trajectory'], about[rid].get('old')) or str(about[rid].get('old')).endswith('/' + name)] for name in named]
    assert all(len(found) == 1 for found in out) and len({found[0] for found in out}) == len(named), 'a detour names no used grasp, or two'
    gone = {found[0] for found in out}
    print(len(gone), 'detours left out; their old versions stay')
    return [rid for rid in use if rid not in gone], replaced - {about[rid]['old_id'] for rid in gone}
