"""Builds a small test GGUF from a model in Ollama's registry, downloading
only what it needs (HTTP range requests): the original header with
block_count=N and vocab_size=V, the tensors of layers < N, and the first V
rows of the token embedding and output matrices.

The result produces meaningless text, but the GPU and the CPU reference
(crates/engine/src/reference.rs) must agree on it, which checks a new
architecture on real weights without downloading or fitting the whole model:

    python3 tools/truncate_gguf.py gpt-oss:20b /tmp/tiny-gpt-oss.gguf --layers 2 --vocab 32000
    python3 tools/truncate_gguf.py gemma4:31b /tmp/tiny-gemma4.gguf --pick 4,5 --vocab 32000
    VKLLM_TEST_MODELS=/tmp/tiny-gpt-oss.gguf cargo test --release -p engine --test moe -- --nocapture

Llama 3.2 Vision (`mllama`): pick one self-attention and one cross-attention
layer, keep the whole vocabulary (the image token is the last row) and cut
the image encoder to a few layers:

    python3 tools/truncate_gguf.py llama3.2-vision:11b /tmp/tiny-mllama.gguf --pick 2,3 --vocab 0 --vision 2,1
"""
import argparse, json, struct, sys, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('model', help='library model, e.g. gpt-oss:20b or user/model:tag')
ap.add_argument('out')
ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--pick', help='comma-separated source layers to keep instead of the first --layers '
                '(renumbered from 0; per-layer metadata arrays are sliced to match), e.g. 4,5 for one '
                'sliding-window and one global Gemma 4 layer')
ap.add_argument('--vocab', type=int, default=32000, help='rows of the token embedding and output to keep (0: all)')
ap.add_argument('--vision', help='mllama: local,global image encoder layers to keep (the first ones); '
                'intermediate_layers_indices become 0,1,..,0,1 over them')
ap.add_argument('--header-mb', type=int, default=32, help='bytes to fetch for the header')
ap.add_argument('--digest', help='use this model blob (sha256:...) instead of the tag\'s current one')
a = ap.parse_args()
name, _, tag = a.model.partition(':')
repo = name if '/' in name else 'library/' + name
base_url = f'https://registry.ollama.ai/v2/{repo}'
req = urllib.request.Request(f'{base_url}/manifests/{tag or "latest"}', headers={'Accept': 'application/vnd.docker.distribution.manifest.v2+json'})
manifest = json.load(urllib.request.urlopen(req))
digest = a.digest or [l['digest'] for l in manifest['layers'] if l['mediaType'].endswith('.model')][0]
url = f'{base_url}/blobs/{digest}'
out_path, vocab = a.out, a.vocab or (1 << 62)
v_local, v_global = (int(x) for x in a.vision.split(',')) if a.vision else (None, None)
picked = [int(x) for x in a.pick.split(',')] if a.pick else list(range(a.layers))
n_layers = len(picked)
req = urllib.request.Request(url, headers={'Range': f'bytes=0-{a.header_mb * 1048576 - 1}'})
buf = urllib.request.urlopen(req).read()
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
         11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2), 39: (32, 17)}
pos = 0
def take(n):
    global pos
    b = buf[pos:pos + n]; pos += n; return b
u32 = lambda: struct.unpack('<I', take(4))[0]
u64 = lambda: struct.unpack('<Q', take(8))[0]
def skip_val(t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes: take(sizes[t]); return
    if t == 8: take(u64()); return
    if t == 9:
        et = u32(); n = u64()
        if et in sizes: take(sizes[et] * n)
        else:
            for _ in range(n): skip_val(et)
        return
    raise ValueError(t)

assert take(4) == b'GGUF'
version = u32(); n_tensors = u64(); n_kv = u64()
kv_start = pos
arch = None; alignment = 32; entries = []; n_layer_src = None
for _ in range(n_kv):
    kstart = pos
    klen = u64(); key = take(klen).decode(); t = u32(); vstart = pos
    if key == 'general.architecture':
        n = u64(); arch = take(n).decode()
    else:
        if key == 'general.alignment':
            alignment = struct.unpack('<I', buf[vstart:vstart + 4])[0]
        # The text model's layer count ({arch}.block_count), not an encoder's.
        if key == f'{arch}.block_count':
            n_layer_src = struct.unpack('<I', buf[vstart:vstart + 4])[0]
        skip_val(t)
    entries.append((key, t, kstart, vstart, pos))
kv_end = pos
tensors = []
for _ in range(n_tensors):
    n = take(u64()).decode(); nd = u32(); dims = [u64() for _ in range(nd)]; ty = u32(); off = u64()
    tensors.append((n, dims, ty, off))
data_start = (pos + alignment - 1) // alignment * alignment

def nbytes(dims, ty):
    bs, bb = BLOCK[ty]
    n = 1
    for d in dims: n *= d
    return n // bs * bb

keep = []
for name, dims, ty, off in tensors:
    if name.startswith('blk.'):
        src_layer = int(name.split('.')[1])
        if src_layer not in picked:
            continue
        name = f'blk.{picked.index(src_layer)}.' + name.split('.', 2)[2]
    if v_local is not None and (name.startswith('v.blk.') or name.startswith('v.global.blk.')):
        glob = name.startswith('v.global.')
        if int(name.split('.')[3 if glob else 2]) >= (v_global if glob else v_local):
            continue
    if name in ('token_embd.weight', 'output.weight'):
        dims = [dims[0], min(vocab, dims[1])]
    keep.append((name, dims, ty, data_start + off, nbytes(dims, ty)))

ELEM = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
kv = bytearray()
def int_array(et, values):
    # An array of int32 (5) or uint32 (4), the type the source used.
    return struct.pack('<IQ', et, len(values)) + b''.join(struct.pack('<i' if et == 5 else '<I', v) for v in values)
for key, t, kstart, vstart, vend in entries:
    if key == f'{arch}.block_count':
        assert t == 4
        kv += buf[kstart:vstart] + struct.pack('<I', n_layers)
        continue
    if v_local is not None and key in (f'{arch}.vision.block_count', f'{arch}.vision.global.block_count'):
        assert t == 4
        kv += buf[kstart:vstart] + struct.pack('<I', v_global if '.global.' in key else v_local)
        continue
    if key == f'{arch}.attention.cross_attention_layers':
        # Renumbered like the layers.
        et = struct.unpack('<I', buf[vstart:vstart + 4])[0]; n = struct.unpack('<Q', buf[vstart + 4:vstart + 12])[0]
        assert et in (4, 5), et
        src = struct.unpack(f'<{n}i' if et == 5 else f'<{n}I', buf[vstart + 12:vend])
        kv += buf[kstart:vstart] + int_array(et, [picked.index(l) for l in src if l in picked])
        continue
    if v_local is not None and key == f'{arch}.vision.intermediate_layers_indices':
        et = struct.unpack('<I', buf[vstart:vstart + 4])[0]; n = struct.unpack('<Q', buf[vstart + 4:vstart + 12])[0]
        assert et in (4, 5), et
        kv += buf[kstart:vstart] + int_array(et, [i % v_local for i in range(n)])
        continue
    if t == 9:
        et = struct.unpack('<I', buf[vstart:vstart + 4])[0]; n = struct.unpack('<Q', buf[vstart + 4:vstart + 12])[0]
        if n == n_layer_src and et in ELEM:
            # Per-layer array (e.g. gemma4 head_count_kv): keep the picked layers' entries.
            sz = ELEM[et]; items = buf[vstart + 12:vend]
            kv += buf[kstart:vstart] + struct.pack('<IQ', et, n_layers) + b''.join(items[i * sz:(i + 1) * sz] for i in picked)
            continue
    kv += buf[kstart:vend]
def gstr(s):
    b = s.encode(); return struct.pack('<Q', len(b)) + b
n_kv_out = n_kv
if a.vocab:
    kv += gstr(f'{arch}.vocab_size') + struct.pack('<I', 4) + struct.pack('<I', vocab)
    n_kv_out += 1

infos = bytearray(); off = 0; layout = []
for name, dims, ty, src, size in keep:
    infos += gstr(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<I', ty) + struct.pack('<Q', off)
    layout.append((src, size, off))
    off = (off + size + alignment - 1) // alignment * alignment
header = b'GGUF' + struct.pack('<I', version) + struct.pack('<Q', len(keep)) + struct.pack('<Q', n_kv_out) + bytes(kv) + bytes(infos)
pad = (-len(header)) % alignment
total = sum(s for _, s, _ in layout)
end = layout[-1][2] + layout[-1][1]
import os
existing = os.path.getsize(out_path) if os.path.exists(out_path) else 0
print(f'{arch}: keeping {len(keep)} tensors, {total / 1e6:.0f} MB of data', flush=True)
with open(out_path, 'r+b' if existing else 'wb') as f:
    f.seek(0)
    f.write(header + b'\0' * pad)
    base = f.tell()
    done = 0
    import time
    def cdn():
        with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'})) as r:
            return r.geturl()
    final = cdn()
    for src, size, off in layout:
        if base + off + size <= existing:
            done += size
            continue
        for attempt in range(8):
            try:
                f.seek(base + off)
                req = urllib.request.Request(final, headers={'Range': f'bytes={src}-{src + size - 1}'})
                with urllib.request.urlopen(req, timeout=120) as r:
                    got = 0
                    while True:
                        chunk = r.read(1 << 22)
                        if not chunk: break
                        f.write(chunk); got += len(chunk)
                assert got == size, (got, size)
                break
            except Exception as e:
                print(f'  retry after {e}', flush=True)
                time.sleep(2 ** attempt)
                try: final = cdn()
                except Exception: pass
        else:
            raise SystemExit('download failed')
        done += size
        print(f'\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB', end='', flush=True)
    f.truncate(base + end)
print()
