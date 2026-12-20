"""Build the packaged source and check a short native learning/restart path.

Run on Linux with Python 3.10+, CMake, Open MPI, Boost and a C++ compiler.
This checks execution, not recovery of the published performance estimates.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('--resource', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
resource = args.resource.resolve()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
snap = resource / 'reproducibility_snapshot'
report = {'purpose': 'native build and four-example execution check; not a paper experiment',
          'source_files': {}, 'commands': [], 'runs': {}, 'status': 'RUNNING'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save():
    (out / 'native_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

def run(command, name, cwd=out, timeout=1200, accepted=(0,)):
    print(name, flush=True)
    started = time.monotonic()
    with (out / (name + '.log')).open('w') as log:
        result = subprocess.run([str(x) for x in command], cwd=cwd, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout)
    report['commands'].append({'name': name, 'argv': [str(x) for x in command],
                               'exit_code': result.returncode,
                               'seconds': round(time.monotonic() - started, 3)})
    save()
    if result.returncode not in accepted:
        raise RuntimeError(f'{name} exited {result.returncode}; see its log')

try:
    for p in snap.rglob('*'):
        if p.is_file():
            report['source_files'][p.relative_to(snap).as_posix()] = sha(p)
    save()
    for name, cmd in [('compiler', ['g++', '--version']), ('cmake_version', ['cmake', '--version']),
                      ('mpi_version', ['mpirun', '--version']),
                      ('packages', ['dpkg-query', '-W'])]:
        run(cmd, name)
    work = out / 'work'
    work.mkdir()
    auryn = work / 'auryn'
    burst = work / 'burstprop'
    shutil.copytree(snap / 'upstream/auryn', auryn)
    shutil.copytree(snap / 'upstream/spikingburstprop', burst)
    overlay = snap / 'observed_worktree/auryn'
    if overlay.exists():
        shutil.copytree(overlay, auryn, dirs_exist_ok=True)
    shutil.copytree(snap / 'patched_burstprop', burst, dirs_exist_ok=True)
    run(['cmake', '-S', auryn, '-B', auryn / 'build/release',
         '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_FLAGS=-DBOOST_TIMER_ENABLE_DEPRECATED'], 'configure')
    run(['cmake', '--build', auryn / 'build/release', '--target', 'auryn', '-j2'], 'build_auryn')
    flags = ('-O3 -DNDEBUG -DBOOST_TIMER_ENABLE_DEPRECATED -std=c++11 -ffast-math '
             '-funsafe-math-optimizations -march=native -mtune=native '
             f'-I../src -I{auryn}/src/auryn -I{auryn}/src')
    ldflags = (f'{auryn}/build/release/src/libauryn.a -lboost_program_options '
               '-lboost_serialization -lboost_mpi -lboost_system -lboost_filesystem '
               '-lboost_timer -lboost_chrono')
    run(['make', '-C', burst / 'sim', 'sim_xor', 'CC=mpicxx', f'AURYNDIR={auryn}',
         f'CFLAGS={flags}', f'LDFLAGS={ldflags}'], 'build_simulator')
    binary = burst / 'sim/sim_xor'
    report['binary_sha256'] = sha(binary)
    run(['ldd', binary], 'linked_libraries')
    # The first block retains the published balanced input order and all quadrants.
    for src, dst in [('train.txt', 'train4.txt'), ('grid.txt', 'eval4.txt')]:
        (out / dst).write_text('\n'.join((resource / 'inputs' / src).read_text().splitlines()[:4]) + '\n')
    for label, mode, restore, train in [('reference', 0, None, True),
                                        ('centered', 4, None, True),
                                        ('restart', 4, 'centered', True),
                                        ('frozen', 4, 'restart', False)]:
        directory = out / label
        directory.mkdir()
        cmd = [binary, '--dir', directory, '--seed', '65301', '--numex', '4' if train else '0',
               '--N', '500', '--durex', '8', '--alpha', '2', '--tonic-mode', str(mode),
               '--tonic-delta', '0.01982292762365659', '--continuous-eval', out / 'eval4.txt']
        if train:
            cmd += ['--continuous-train', out / 'train4.txt']
        if restore:
            cmd += ['--restore-weights', out / restore]
            if train:
                cmd += ['--resume-learning', '1', '--freeze-hidden', '0']
        run(cmd, 'run_' + label, timeout=1200)
        with (directory / 'continuous_eval.tsv').open() as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        assert len(rows) == 4
        for i, row in enumerate(rows):
            assert int(row['index']) == i
            assert all(math.isfinite(float(row[k])) for k in ('event_rate', 'probability', 'ce'))
            p, y = float(row['probability']), int(row['target'])
            assert .009999 <= p <= .990001
            assert abs(float(row['ce']) - (-y*math.log(p)-(1-y)*math.log(1-p))) < 1e-10
        weights = {}
        for k in range(6):
            before, after = (directory / f'eval_weights_{phase}_{k}.bin' for phase in ('before', 'after'))
            assert before.read_bytes() == after.read_bytes()
            buf = before.read_bytes()
            assert len(buf) > 0 and len(buf) % 4 == 0
            values = struct.unpack('<' + 'f' * (len(buf)//4), buf)
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
            weights[str(k)] = {'sha256': sha(before), 'count': len(values)}
        costs = (directory / 'cost2.dat').read_text().strip().splitlines()
        assert len(costs) == (4 if train else 0)
        assert all(all(math.isfinite(float(v)) for v in row.split()) for row in costs)
        report['runs'][label] = {'mode': mode, 'training_examples': 4 if train else 0,
                                  'evaluation_examples': 4, 'finite_outputs': True,
                                  'evaluation_weights_unchanged': True, 'weights': weights}
        if label == 'frozen':
            assert weights == report['runs']['restart']['weights']
            report['frozen_restored_weights_match'] = True
        if label == 'restart':
            for k in range(6):
                assert sha(directory / f'resume_weights_before_{k}.bin') == report['runs']['centered']['weights'][str(k)]['sha256']
            report['restart_restored_weights_match'] = True
        save()
    assert any(report['runs']['centered']['weights'][str(k)]['sha256'] !=
               report['runs']['reference']['weights'][str(k)]['sha256'] for k in range(4))
    assert any(report['runs']['restart']['weights'][str(k)]['sha256'] !=
               report['runs']['centered']['weights'][str(k)]['sha256'] for k in range(6))
    report['centered_changes_hidden_weights'] = True
    report['restart_changes_weights'] = True
    assert all(sha(snap / name) == digest for name, digest in report['source_files'].items())
    report['source_unchanged'] = True
    report['status'] = 'PASS'
except Exception as exc:
    report['status'] = 'FAIL'
    report['error'] = str(exc)
    save()
    raise
save()
print('PASS: native build, short training, restart and frozen evaluation', flush=True)
