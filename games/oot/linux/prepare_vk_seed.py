#!/usr/bin/env python3
"""Ocarina of Time's Vulkan shader seed for the Linux runtime: every shader of the game's corpus
(scripts/ns2_shader_corpus.py) translated to SPIR-V through totk_xlate --service --target vulkan, for the default bind
state and every state the shared shader list (assets/shader_list.tsv) names for it, as games/totk/linux/prepare_vk_seed.py
prepares BotW's. The Mac build translates the same corpus through the runtime's seed-shaders mode (nvn_mtl.m
runtime_shader_seed); on Linux the requests are the ones runtime/linux/vk/vk_shader.c vk_shader_get sends for an NVN2
shader, so a variant here is what the runtime would translate itself.

A variant is <variant>.spv and <variant>.vk.txt; <key>.variants names a shader's variants, one a line. The runtime
takes the first variant whose deps (vk.txt) the bound state answers and translates only a state none serves. A listed
state an earlier variant of the shader already serves is not translated, and a translation with the deps of an earlier
variant is dropped. The output is game-derived data: it never goes into the repository.

usage: prepare_vk_seed.py --corpus <corpus.bin> --translator <totk_xlate> --output <seed folder> [--shader-list <list>]
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from ns2_shader_corpus import CORPUS_MAGIC, shader_key   # noqa: E402
from prepare_shader_seed import answers_for              # noqa: E402
from shader_list import ShaderList                       # noqa: E402

CHAIN = 'oot'   # runtime/linux/vk/vk_shader.c CHAIN (GAME_OOT)
VK_TEX = ('1d', '1darray', 'buffer', '2darray', '2dms', '2dmsarray', '3d', 'cube', 'cubearray')
STAGE = {0: 'vs', 1: 'ps', 3: 'ts', 4: 'ms', 5: 'cs'}
DEFAULT = {'tex': {}, 'img': {}, 'attr': {}, 'fout': {}}


def corpus(path):
    """key -> (stage, control, code) of every shader in the corpus (ns2_shader_corpus.py write_corpus)."""
    d = Path(path).read_bytes()
    if d[:8] != CORPUS_MAGIC:
        raise SystemExit(f'{path} is not a shader corpus')
    n, at, out = struct.unpack_from('<I', d, 8)[0], 12, {}
    for _ in range(n):
        st, cn, kn, ln = struct.unpack_from('<IIIH', d, at)
        at += 14 + ln
        ctl, code = d[at:at+cn], d[at+cn:at+cn+kn]
        at += cn + kn
        if st in STAGE:
            out[shader_key(ctl, code)] = (st, ctl, code)
    return out


def request(variant, stage, ctl, code, answers, code_path):
    """vk_shader_get's request for an NVN2 shader: the code up to the instructions' end (control +0x38), c1 between
    control +0x40 and +0x44, the near = -w depth mode Ocarina of Time sets, early fragment tests from control +0x5b unless
    the header writes depth, the thread group and c[0] layout of compute, the control section of task / mesh."""
    ninst, c1o, c1t = struct.unpack_from('<III', ctl, 0x38)[0], *struct.unpack_from('<II', ctl, 0x40)
    code_path.write_bytes(code[:ninst])
    r = dict(variant=variant, stage=STAGE[stage], code=str(code_path), c1=code[c1o:c1t].hex(), depth_minus_w=True,
             arch='sm86', **answers)
    if stage == 1 and ctl[0x5b] and ninst >= 0x50 and not struct.unpack_from('<I', code, 0x4c)[0] & 2:
        r['early_fragment_tests'] = True
    if stage == 5:
        r['local'] = list(struct.unpack_from('<III', ctl, 0x58))
        shared = struct.unpack_from('<I', ctl, 0x64)[0]
        r['nvn2_cs'] = [ctl[0xb1], ctl[0xb2], ctl[0xb3], struct.unpack_from('<H', ctl, 0xba)[0], ctl[0xa9] * 4]
        if shared:
            r['shared'] = (shared + 15) // 16 * 16
    if stage in (3, 4):
        r['mesh_ctl'] = ctl[:0xe0].hex()
    return r


def vk_deps(path):
    """A variant's deps from its vk.txt: {tex, img, attr, fout: {slot: answer}, dmw: 0 / 1 (vertex)}."""
    deps = dict(tex={}, img={}, attr={}, fout={})
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f[:2] == ['dep', 'dmw']:
            deps['dmw'] = int(f[2])
        elif f[:1] == ['dep']:
            deps[f[1]][f[2]] = f[3]
    return deps


def vk_serves(deps, answers):
    """Whether a variant serves a bind state, as games/totk/linux/prepare_vk_seed.py vk_serves (vk_shader.c serves)."""
    tex, img = answers.get('tex', {}), answers.get('img', {})

    def tex_type(slot):
        t = tex.get(slot) or (img.get(slot) or {}).get('type') or '2d'
        t = t.removesuffix('_depth')
        return t if t in VK_TEX else '2d'

    got = dict(tex=tex_type, img=lambda slot: (img.get(slot) or {}).get('fmt') or 'R8G8B8A8Unorm')
    return deps.get('dmw', 1) == 1 and all(got[kind](slot) == want for kind in ('tex', 'img')
                                           for slot, want in deps[kind].items())


def prepare(corpus_path, translator, output, shader_list):
    shaders = corpus(corpus_path)
    listed = {}
    for key, deps in ShaderList.load(shader_list).variants:
        if key in shaders:
            listed.setdefault(key, []).append(answers_for(json.loads(deps)))
    jobs = {key: [DEFAULT] + [a for a in listed.get(key, []) if a != DEFAULT] for key in shaders}
    total = sum(len(v) for v in jobs.values())
    print(f'{len(shaders)} shaders in the corpus, {sum(len(v) for v in listed.values())} listed bind states; {total} jobs',
          flush=True)
    output.mkdir(parents=True)
    pending = iter(sorted(jobs.items()))
    lock = threading.Lock()
    produced, failed = {}, []
    done = [0, 0]   # variants kept, jobs a variant already served
    started = time.monotonic()

    def worker():
        process = subprocess.Popen([str(translator), '--service', '--target', 'vulkan', '--out', str(output),
                                    '--chain', CHAIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            while True:
                with lock:
                    item = next(pending, None)
                if item is None:
                    return
                key, todo = item
                stage, ctl, code = shaders[key]
                mine = {}   # canonical deps -> variant
                for answers in todo:
                    if answers is not DEFAULT and any(vk_serves(json.loads(d), answers) for d in mine):
                        with lock:
                            done[1] += 1
                        continue
                    text = json.dumps(answers, sort_keys=True, separators=(',', ':'))
                    variant = key + '-' + hashlib.sha256(text.encode()).hexdigest()[:12]
                    code_path = output/(variant+'.code')
                    process.stdin.write(json.dumps(request(variant, stage, ctl, code, answers, code_path))+'\n')
                    process.stdin.flush()
                    reply = json.loads(process.stdout.readline())
                    code_path.unlink()
                    (output/(variant+'.res.json')).unlink(missing_ok=True)   # the runtime reads vk.txt
                    if not reply.get('ok'):
                        with lock:
                            failed.append(dict(key=key, variant=variant, stage=stage, error=reply.get('error')))
                        continue
                    deps = json.dumps(vk_deps(output/(variant+'.vk.txt')), sort_keys=True, separators=(',', ':'))
                    if deps in mine:
                        for end in ('.spv', '.vk.txt'):
                            (output/(variant+end)).unlink()
                        continue
                    mine[deps] = variant
                    with lock:
                        done[0] += 1
                        if done[0] % 1000 == 0:
                            print(f'prepared {done[0]} variants of {total} jobs; {time.monotonic()-started:.0f}s', flush=True)
                if mine:
                    (output/(key+'.variants')).write_text(''.join(v+'\n' for v in mine.values()))
                    with lock:
                        produced[key] = list(mine.values())
        finally:
            process.stdin.close(); process.wait()

    workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(worker) for _ in range(workers)]:
            future.result()
    report = dict(chain=CHAIN, shaders=len(shaders), translated=len(produced), variants=done[0],
                  served_by_earlier_variant=done[1], listed_states=sum(len(v) for v in listed.values()),
                  failed=failed, seconds=round(time.monotonic()-started, 1))
    (output/'seed-manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Vulkan seed ready: {done[0]} variants of {len(produced)} shaders ({done[1]} listed states served by an '
          f'earlier variant), {len(failed)} failed, {report["seconds"]}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ['corpus', 'translator', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--shader-list', type=Path, default=Path(__file__).resolve().parents[1]/'assets/shader_list.tsv')
    a = p.parse_args()
    prepare(a.corpus.resolve(), a.translator.resolve(), a.output.resolve(), a.shader_list.resolve())


if __name__ == '__main__':
    main()
