#!/usr/bin/env python3
"""Benchmark vkllm against Ollama on the same machine, same models, same prompt.

Both engines are driven through the Ollama HTTP API with identical requests
(prompt, num_ctx, num_predict, seed, sampling options), and the speeds come
from each server's own prompt_eval_count/prompt_eval_duration and
eval_count/eval_duration fields. Each engine picks its own GPUs, as it would
for a user. Ollama must already be running; vkllm is started as
`vkllm serve` on a second port for each model and stopped afterwards, so only
one engine holds GPU memory at a time.

  python3 tools/bench_vs_ollama.py                       # every Ollama model except embedding models
  python3 tools/bench_vs_ollama.py --models qwen2.5:7b,gemma4:31b --greedy gemma4:31b
  python3 tools/bench_vs_ollama.py --table bench-out/results.jsonl   # Markdown table of a run
  python3 tools/bench_vs_ollama.py --engines vkllm --retry-failed    # re-run vkllm where it failed

Per model: load (timed), a short warm-up request, then --runs requests of a
~550-token prompt that asks for a long essay, with num_predict tokens to
generate; the median of the runs is reported. Each run's prompt starts
differently so no engine can reuse a cached prompt. Image models (Ollama
capability "image") are timed at 1024x1024 with their default steps: the
first image includes loading and is not counted. Results are appended to
<out>/results.jsonl, one line per model and engine; models already there are
skipped, so an interrupted run can be restarted (a job that was running when
the machine went down is recorded as failed rather than run straight into
the same crash; --retry-failed runs failed jobs again). Needs only the Python
standard library (nvidia-smi, if present, records which GPUs each engine used).
"""
import argparse
import base64
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

PASSAGE = (
    "Long before satellites and radio beacons, sailors relied on lighthouses to find their way along "
    "dangerous coasts. The earliest towers burned wood or coal in open braziers, which produced a weak, "
    "smoky light that was easily hidden by rain or fog. In the eighteenth century, oil lamps with "
    "polished metal reflectors made the beam brighter and more consistent, but most of the light still "
    "escaped in useless directions. The real breakthrough came in 1822, when the French physicist "
    "Augustin Fresnel designed a lens made of concentric rings of glass prisms. Each ring bent the light "
    "from a single lamp into a narrow horizontal beam, so a flame no bigger than a candle could be seen "
    "more than twenty miles out to sea. Fresnel lenses were graded into orders by their focal distance, "
    "from the enormous first-order lenses used on major headlands to the small sixth-order lenses that "
    "marked harbor entrances and rivers.\n\n"
    "Keeping the light burning was a demanding job. Keepers trimmed wicks every few hours, polished the "
    "lens to remove soot, wound the clockwork that rotated the apparatus, and recorded the weather in a "
    "logbook. Many stations stood on isolated rocks, and supply boats could be delayed for weeks by "
    "storms. Families sometimes lived at the station, and children rowed to school on calm days. Fog was "
    "the keeper's greatest enemy, because even the brightest beam could not penetrate it, so stations "
    "added bells, steam whistles, and later compressed-air horns with distinctive patterns that told "
    "ships which headland they were approaching.\n\n"
    "Each lighthouse also had a unique character, a pattern of flashes, occultations, and colors that "
    "identified it on nautical charts. A navigator who saw two white flashes every ten seconds could look "
    "up the pattern and fix the ship's position. Engineers achieved these patterns with rotating panels, "
    "shutters, and colored glass sectors that warned ships away from shoals in particular directions.\n\n"
    "In the twentieth century, electric lamps replaced oil, and automatic timers and light sensors made "
    "resident keepers unnecessary. Most lighthouses were automated by the 1990s, and many historic lenses "
    "were moved to museums and replaced by compact plastic optics or LED beacons. Satellite navigation "
    "has since made the beam itself less important, yet lighthouses remain official aids to navigation, "
    "and their towers still serve as daytime landmarks that sailors recognize from far offshore."
)
INSTRUCTION = (
    "\n\nUsing the text above, write a long, detailed essay about the history and technology of "
    "lighthouses. Cover every topic mentioned, explain how each invention worked, and add a section on "
    "what life was like for the keepers."
)
IMG_PROMPT = "a lighthouse on a rocky cliff at sunset, waves crashing below, oil painting"


class Bench:
    def __init__(self, a):
        self.a = a
        self.vk_url = f'http://127.0.0.1:{a.port}'
        os.makedirs(a.out, exist_ok=True)
        self.results = os.path.join(a.out, 'results.jsonl')
        self.engines = a.engines.split(',')
        self.running = os.path.join(a.out, 'running.json')
        self.baseline = {}

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(os.path.join(self.a.out, 'progress.txt'), 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    @staticmethod
    def http(url, path, body=None, timeout=60):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url + path, data=data, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f'HTTP {e.code}: {e.read().decode(errors="replace")[:600]}') from None

    # -- GPU memory (nvidia-smi only; other vendors just skip it) --
    @staticmethod
    def gpu_mem():
        if not shutil.which('nvidia-smi'):
            return {}
        out = subprocess.run(['nvidia-smi', '--query-gpu=pci.bus_id,memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        res = {}
        for line in out.strip().splitlines():
            bus, used = [x.strip() for x in line.split(',')]
            res[bus.split(':', 1)[-1][:2]] = int(used)
        return res

    def used_gpus(self):
        m = self.gpu_mem()
        return {b: m[b] - self.baseline.get(b, 0) for b in m if m[b] - self.baseline.get(b, 0) > 300}

    def wait_gpu_free(self, limit=180):
        t = time.time()
        while time.time() - t < limit:
            if not self.used_gpus():
                return
            time.sleep(2)

    def touch_lock(self):
        if self.a.lock:
            try:
                os.utime(self.a.lock)
            except OSError:
                pass

    def ollama_unload_all(self):
        try:
            for m in self.http(self.a.ollama, '/api/ps').get('models', []):
                self.http(self.a.ollama, '/api/generate', {'model': m['name'], 'keep_alive': 0}, timeout=120)
            t = time.time()
            while self.http(self.a.ollama, '/api/ps').get('models') and time.time() - t < 120:
                time.sleep(1)
        except Exception as e:  # noqa: BLE001
            self.log(f'ollama unload: {e}')

    def start_vk(self, tag):
        f = open(os.path.join(self.a.out, f'vkserve-{tag}.log'), 'ab')
        cmd = [self.a.vkllm, 'serve', '--host', f'127.0.0.1:{self.a.port}']
        if self.a.vk_gpu:
            cmd += ['--gpu', self.a.vk_gpu]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, creationflags=flags)
        t = time.time()
        while time.time() - t < 60:
            try:
                self.http(self.vk_url, '/api/version', timeout=5)
                return p, f
            except Exception:  # noqa: BLE001
                if p.poll() is not None:
                    break
                time.sleep(0.5)
        p.kill()
        f.close()
        raise RuntimeError('vkllm serve did not start')

    @staticmethod
    def stop_vk(p, f):
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
        f.close()

    # -- one model on one engine --
    def bench_llm(self, url, model, extra):
        a = self.a
        opts = {'num_ctx': a.ctx, **extra}
        rec = {}
        t = time.time()
        self.http(url, '/api/generate', {'model': model, 'prompt': '', 'keep_alive': '30m', 'options': opts},
                  timeout=1800)
        rec['load_s'] = round(time.time() - t, 1)
        rec['ps'] = [{k: m.get(k) for k in ('name', 'size', 'size_vram', 'context_length')}
                     for m in self.http(url, '/api/ps').get('models', [])]
        rec['gpu_mem_mib'] = self.used_gpus()
        self.http(url, '/api/generate', {'model': model, 'prompt': 'Say hello in one sentence.', 'stream': False,
                                         'keep_alive': '30m', 'options': {**opts, 'num_predict': 16}}, timeout=1800)
        runs = []
        for i in range(a.runs):
            self.touch_lock()
            prompt = f'Request {i + 1}. ' + PASSAGE + INSTRUCTION
            t = time.time()
            r = self.http(url, '/api/generate',
                          {'model': model, 'prompt': prompt, 'stream': False, 'keep_alive': '30m',
                           'options': {**opts, 'num_predict': a.predict, 'seed': 42 + i}}, timeout=1800)
            pe, pd = r.get('prompt_eval_count', 0), r.get('prompt_eval_duration', 0)
            ec, ed = r.get('eval_count', 0), r.get('eval_duration', 0)
            runs.append({'prompt_tokens': pe, 'prompt_s': pd / 1e9, 'pp': pe / (pd / 1e9) if pd else None,
                         'gen_tokens': ec, 'gen_s': ed / 1e9, 'tg': ec / (ed / 1e9) if ed else None,
                         'wall_s': round(time.time() - t, 2),
                         'thinking': (r.get('thinking') or '')[:500], 'response': (r.get('response') or '')[:800]})
            self.log(f'  run {i + 1}: pp {pe} tok {runs[-1]["pp"] or 0:.1f} tok/s, '
                     f'tg {ec} tok {runs[-1]["tg"] or 0:.2f} tok/s')
        rec['gpu_mem_after_mib'] = self.used_gpus()
        rec['runs'] = runs
        rec['pp'] = statistics.median([r['pp'] for r in runs if r['pp']])
        rec['tg'] = statistics.median([r['tg'] for r in runs if r['tg']])
        return rec

    def bench_image(self, url, model, engine):
        runs = []
        for i in range(3):
            self.touch_lock()
            body = {'model': model, 'prompt': IMG_PROMPT, 'width': 1024, 'height': 1024, 'seed': 42 + i,
                    'keep_alive': '30m', 'stream': True}
            req = urllib.request.Request(url + '/api/generate', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            t0 = time.time()
            prog, final = [], None
            try:
                with urllib.request.urlopen(req, timeout=1800 if engine == 'vkllm' else 600) as r:
                    for line in r:
                        if not line.strip():
                            continue
                        v = json.loads(line)
                        if 'error' in v:
                            raise RuntimeError(v['error'])
                        if v.get('done'):
                            final = v
                            break
                        if v.get('completed') is not None:
                            prog.append((time.time() - t0, v.get('completed'), v.get('total')))
            except urllib.error.HTTPError as e:
                raise RuntimeError(f'HTTP {e.code}: {e.read().decode(errors="replace")[:600]}') from None
            if final is None:
                raise RuntimeError('stream ended without a result')
            img = final.get('image') or (final.get('images') or [None])[0]
            if img and i == 1:
                name = f'{engine}-{model.replace("/", "_").replace(":", "_")}.png'
                with open(os.path.join(self.a.out, name), 'wb') as f:
                    f.write(base64.b64decode(img))
            step = (prog[-1][0] - prog[0][0]) / (len(prog) - 1) if len(prog) > 1 else None
            runs.append({'wall_s': round(time.time() - t0, 2), 'total_s': final.get('total_duration', 0) / 1e9,
                         'load_s': final.get('load_duration', 0) / 1e9, 'steps': prog[-1][2] if prog else None,
                         'step_s': step, 'gpu_mem_mib': self.used_gpus()})
            self.log(f'  image {i + 1}: {runs[-1]["wall_s"]:.1f} s, load {runs[-1]["load_s"]:.1f} s, '
                     f'step {step or 0:.2f} s')
        timed = runs[1:]
        return {'runs': runs, 'gen_s': statistics.median([r['total_s'] - r['load_s'] for r in timed]),
                'step_s': statistics.median([r['step_s'] for r in timed if r['step_s']] or [0]),
                'load_s': runs[0]['load_s']}

    def run_one(self, model, variant, kind, extra, engine):
        rec = {'model': model, 'variant': variant, 'engine': engine, 'kind': kind,
               'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'num_ctx': self.a.ctx, 'num_predict': self.a.predict}
        self.log(f'{model} [{variant}] on {engine}')
        with open(self.running, 'w', encoding='utf-8') as f:
            json.dump(rec, f)
        self.ollama_unload_all()
        self.wait_gpu_free()
        url = self.vk_url if engine == 'vkllm' else self.a.ollama
        vk = None
        try:
            if engine == 'vkllm':
                vk = self.start_vk(f'{model.replace("/", "_").replace(":", "_")}-{variant}')
            rec.update(self.bench_llm(url, model, extra) if kind == 'llm' else self.bench_image(url, model, engine))
            rec['status'] = 'ok'
        except Exception as e:  # noqa: BLE001
            rec['status'] = 'fail'
            rec['error'] = str(e)[:1000]
            self.log(f'  FAIL: {rec["error"][:300]}')
        finally:
            try:
                self.http(url, '/api/generate', {'model': model, 'keep_alive': 0}, timeout=120)
            except Exception:  # noqa: BLE001
                pass
            if vk:
                self.stop_vk(*vk)
            if engine == 'ollama':
                self.ollama_unload_all()
        rec['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        with open(self.results, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        os.remove(self.running)
        self.wait_gpu_free()
        time.sleep(self.a.cooldown)

    def record_interrupted(self):
        """A job that was running when the last run died (e.g. the machine crashed) is recorded as
        failed, so a restart doesn't run it straight into the same crash."""
        if os.path.exists(self.running):
            with open(self.running, encoding='utf-8') as f:
                rec = json.load(f)
            rec.update(status='fail', error='the benchmark stopped during this job (the machine crashed or '
                                            'rebooted?); --retry-failed runs it again')
            with open(self.results, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
            os.remove(self.running)
            self.log(f'{rec["model"]} [{rec["variant"]}] on {rec["engine"]} was interrupted: recorded as failed')

    def done_keys(self):
        """(model, variant, engine) already in results.jsonl; with --retry-failed, failed ones are dropped
        from the file so they run again (and their new line replaces the old one)."""
        if not os.path.exists(self.results):
            return set()
        with open(self.results, encoding='utf-8') as f:
            recs = [json.loads(line) for line in f if line.strip()]
        if self.a.retry_failed:
            retry = {(r['model'], r['variant'], r['engine']) for r in recs if r['status'] != 'ok'
                     and r['engine'] in self.engines and (not self.a.models or r['model'] in self.a.models.split(','))}
            recs = [r for r in recs if (r['model'], r['variant'], r['engine']) not in retry]
            with open(self.results, 'w', encoding='utf-8') as f:
                f.writelines(json.dumps(r) + '\n' for r in recs)
        return {(r['model'], r['variant'], r['engine']) for r in recs}

    def model_list(self):
        names = self.a.models.split(',') if self.a.models else \
            [m['name'] for m in self.http(self.a.ollama, '/api/tags')['models']]
        greedy = set(self.a.greedy.split(',')) if self.a.greedy else set()
        jobs = []
        for name in names:
            caps = self.http(self.a.ollama, '/api/show', {'model': name}).get('capabilities') or []
            if 'embedding' in caps:
                continue
            kind = 'image' if 'image' in caps else 'llm'
            jobs.append((name, 'default', kind, {}))
            if name in greedy:
                jobs.append((name, 'greedy', kind, {'temperature': 0}))
        return jobs

    def main(self):
        self.ollama_unload_all()
        self.baseline = self.gpu_mem()
        jobs = self.model_list()
        self.log(f'start: {len(jobs)} jobs, idle GPU memory {self.baseline}')
        self.record_interrupted()
        done = self.done_keys()
        for n, (model, variant, kind, extra) in enumerate(jobs):
            # Alternate which engine goes first, so neither always starts on warm GPUs.
            for engine in (['ollama', 'vkllm'] if n % 2 == 0 else ['vkllm', 'ollama']):
                if engine in self.engines and (model, variant, engine) not in done:
                    self.touch_lock()
                    self.run_one(model, variant, kind, extra, engine)
        self.log('finished')


def table(path):
    rows = {}
    for line in open(path, encoding='utf-8'):
        if line.strip():
            r = json.loads(line)
            rows.setdefault((r['model'], r['variant']), {})[r['engine']] = r

    def cell(r, key):
        if r is None:
            return 'not run'
        if r['status'] != 'ok':
            return 'FAIL'
        return f'{r[key]:.1f}' if r[key] < 100 else f'{r[key]:.0f}'

    print('| model | Ollama pp | vkllm pp | Ollama tg | vkllm tg |')
    print('|---|---|---|---|---|')
    for (model, variant), e in rows.items():
        o, v = e.get('ollama'), e.get('vkllm')
        if (o or v)['kind'] == 'image':
            def img(r):
                if r is None:
                    return 'not run'
                return 'FAIL' if r['status'] != 'ok' else f'{r["gen_s"]:.1f} s/image'
            print(f'| {model} (1024², image) | {img(o)} | {img(v)} | | |')
            continue
        name = model if variant == 'default' else f'{model} ({variant})'
        print(f'| {name} | {cell(o, "pp")} | {cell(v, "pp")} | {cell(o, "tg")} | {cell(v, "tg")} |')
    for (model, variant), e in rows.items():
        for eng, r in e.items():
            if r['status'] != 'ok':
                print(f'\n{model} [{variant}] on {eng}: {r.get("error")}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--vkllm', default=os.path.join('target', 'release', 'vkllm.exe' if os.name == 'nt' else 'vkllm'))
    ap.add_argument('--ollama', default='http://127.0.0.1:11434', help="Ollama's address")
    ap.add_argument('--port', type=int, default=11435, help='port for vkllm serve')
    ap.add_argument('--vk-gpu', help='--gpu for vkllm serve (default: its own choice)')
    ap.add_argument('--models', help='comma-separated (default: every Ollama model except embedding models)')
    ap.add_argument('--greedy', help='models to run a second time at temperature 0')
    ap.add_argument('--ctx', type=int, default=8192, help='num_ctx for both engines')
    ap.add_argument('--predict', type=int, default=256, help='tokens to generate per run')
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--cooldown', type=int, default=20, help='seconds between jobs')
    ap.add_argument('--engines', default='ollama,vkllm', help='which engines to run, e.g. vkllm to re-run only vkllm')
    ap.add_argument('--retry-failed', action='store_true', help='run failed model/engine pairs in --out again')
    ap.add_argument('--out', default='bench-out')
    ap.add_argument('--lock', help='file whose timestamp is refreshed while the run goes on')
    ap.add_argument('--table', metavar='RESULTS', help='print a Markdown table of a results.jsonl and exit')
    args = ap.parse_args()
    if args.table:
        table(args.table)
        sys.exit(0)
    Bench(args).main()
