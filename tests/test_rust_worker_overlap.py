"""CPU-only framing and portability contracts; real-native parity is run evidence."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile

import pytest

SPEC = importlib.util.spec_from_file_location('overlap', Path(__file__).parents[1]/'scripts/assess_rust_worker_overlap.py')
overlap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(overlap)


def test_framing_roundtrip_and_short_writes():
    class ShortWriter:
        def __init__(self):
            self.output = bytearray()

        def write(self, data):
            self.output.extend(data[:3])
            return min(3, len(data))

        def flush(self):
            pass

    writer = ShortWriter()
    value = {'state': [1, 2.5], 'history': ['fresh'], 'command': None}
    metrics = overlap.send(writer, value)
    with tempfile.TemporaryFile() as stream:
        stream.write(writer.output)
        stream.seek(0)
        decoded, read_metrics = overlap.receive(stream)
    assert decoded == value
    assert metrics['bytes'] == read_metrics['bytes'] == len(overlap.encoded(value))


def test_oversized_and_truncated_frames_fail():
    with tempfile.TemporaryFile() as stream:
        stream.write(struct.pack('!Q', 17*1024*1024))
        stream.seek(0)
        with pytest.raises(ValueError, match='oversize'):
            overlap.receive(stream)
    with tempfile.TemporaryFile() as stream:
        stream.write(struct.pack('!Q', 5)+b'{}')
        stream.seek(0)
        with pytest.raises(EOFError):
            overlap.receive(stream)


def test_portability_and_exact_hashes():
    assert overlap.portable('/old/lego-canonical/piles/trace.json', Path('/data')) == Path('/data/lego-canonical/piles/trace.json')
    with pytest.raises(ValueError):
        overlap.portable('/arbitrary/trace.json', Path('/data'))
    assert overlap.sha({'a': 1, 'b': [2]}) == overlap.sha({'b': [2], 'a': 1})
    assert overlap.sha({'a': 1.0001}) != overlap.sha({'a': 1.0})
    with pytest.raises(ValueError):
        overlap.encoded({'state': float('nan')})
