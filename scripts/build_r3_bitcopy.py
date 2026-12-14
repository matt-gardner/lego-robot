"""Build the one authorized helper only into an explicit NEW owned directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def build(output):
    output=Path(output)
    if sys.implementation.name!='cpython':raise RuntimeError('Actual CPython full API required')
    include=Path(sysconfig.get_path('include'))
    headers=[include/'Python.h',include/'cpython/floatobject.h']
    if not all(p.is_file() for p in headers):raise RuntimeError('Required legitimate Python headers unavailable; stop')
    source=ROOT/'src/so101/_r3_bitcopy.c'
    output.mkdir(parents=True,exist_ok=False)
    library=output/('_r3_bitcopy'+sysconfig.get_config_var('EXT_SUFFIX'))
    # Use this interpreter's legitimate extension-linker/ABI settings, never
    # edit/install anything in the interpreter, site-packages or CLI config.
    linker=shlex.split(sysconfig.get_config_var('LDSHARED') or '')
    if not linker:raise RuntimeError('No legitimate extension linker configured')
    command=linker+['-O0','-std=c11','-fPIC','-I'+str(include),str(source),'-o',str(library)]
    result=subprocess.run(command,check=True,capture_output=True,text=True)
    receipt=dict(schema='owned-CPython-R3-bitcopy-build-v1',api='CPython full C API; not Stable ABI',
        Python=sys.version,SOABI=sysconfig.get_config_var('SOABI'),EXT_SUFFIX=sysconfig.get_config_var('EXT_SUFFIX'),
        source_path=str(source),source_sha256=digest(source),library_path=str(library),library_sha256=digest(library),
        actual_header_sha256={str(p):digest(p) for p in headers},compiler_command=command,
        compiler_stdout=result.stdout,compiler_stderr=result.stderr,
        installed_or_shared_files_changed=False,guessed_offsets_or_private_symbols=False)
    receipt_path=output/'build_receipt.json'
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    return library,receipt_path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not args.output.resolve().is_relative_to(ROOT/'outputs'):raise ValueError('CLI build must use own outputs')
    print(*(str(v) for v in build(args.output)),sep='\n')
