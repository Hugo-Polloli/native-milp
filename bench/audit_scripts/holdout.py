"""Held-out MIPLIB 2017 instances (none in bench/instances.json): soundness vs official .solu, plus solved counts."""
import os, sys, json, subprocess, time, random, urllib.request, ssl, certifi, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(BENCH_DIR)
sys.path.insert(0, BENCH_DIR)
import verify, fetch_miplib as fm
import run_highs as rh
from pathlib import Path
_BIN_NAME = 'native-milp.exe' if os.name == 'nt' else 'native-milp'
BIN = os.environ.get('NATIVE_MILP_BIN', os.path.join(REPO_ROOT, 'target', 'release', _BIN_NAME))
D = Path(os.environ.get('NATIVE_MILP_HOLDOUT_DIR', os.path.join(BENCH_DIR, 'miplib')))
D.mkdir(parents=True, exist_ok=True)
TL, THR = 10.0, 4
used = {i['name'] for i in json.load(open(os.path.join(BENCH_DIR, 'instances.json')))['instances']}
CAND = """misc07 vpm2 pp08a pp08aCUTS qiu binkar10_1 neos5 neos17 ran13x13 ran12x21 ran14x18-disj-8 assign1-5-8 bell3a bell5
blend2 enigma fixnet6 fiber gesa2 gesa2-o gesa3 lseu misc03 mod008 mod011 p0033 p0282 p0548 p2756 rgn stein27 l152lav
aflow30a mas284 qnet1 rout markshare1 nw04 roll3000 icir97_tension graphdraw-domain h80x6320d rmatr100-p10 mcsched
neos-911970 50v-10 seymour1 exp-1-500-5-5 bienst1 bienst2 dfn-gwin-UUM danoint neos-1425699 neos-3610040-iskar
supportcase14 supportcase26 timtab1CUTS prod1 prod2 ns1952667 control30-3-2-3 cost266-UUE""".split()
ctx = ssl.create_default_context(cafile=certifi.where())
solu = fm.parse_solu(fm.http_get_bytes(fm.SOLU_URL, ctx=ctx).decode('utf-8', 'replace'))
names = [n for n in CAND if n in solu and n not in used and solu[n][0] in ('optimal', 'infeasible')]
random.Random(7).shuffle(names)
print(len(names), 'candidates in .solu', flush=True)
t0 = time.time()
tot = {'H': 0, 'N': 0}
bad = 0
n_run = 0
for n in names:
    if time.time() - t0 > 540:
        break
    p = D / f'{n}.mps.gz'
    try:
        if not p.exists():
            url = f'https://miplib.zib.de/WebData/instances/{n}.mps.gz'
            p.write_bytes(fm.http_get_bytes(url, ctx=ctx))
        if p.stat().st_size > 1_500_000:
            continue
    except Exception as e:
        print('dl fail', n, str(e)[:60], flush=True)
        continue
    st, ref = solu[n]
    n_run += 1
    s = os.path.join(tempfile.gettempdir(), 'native_milp_holdout_sol.json')
    if os.path.exists(s):
        os.remove(s)
    t = time.time()
    r = subprocess.run([BIN, str(p), '--threads', str(THR), '--time-limit', str(TL), '--sol-out', s, '--quiet'],
                       capture_output=True, text=True, timeout=90)
    nt = time.time() - t
    if not os.path.exists(s):
        print('CRASH', n, r.returncode, r.stderr[-200:], flush=True)
        bad += 1
        continue
    d = json.load(open(s))
    ns = d['status']
    flags = []
    M = verify.parse_mps(p)
    sg = 1 if M.sense == 'MIN' else -1
    if st == 'infeasible':
        if d.get('obj') is not None:
            flags.append('SOL_ON_INFEASIBLE')
    else:
        if ns.lower().startswith(('infeas', 'unbound')):
            flags.append('FALSE_' + ns)
        db = d.get('dual_bound')
        if db is not None and sg * (db - ref) > 1e-6 * max(1, abs(ref)):
            flags.append(f'DUAL_OVERSHOOT {db} > {ref}')
        if d.get('values') is not None and d.get('obj') is not None:
            v = verify.verify_solution(M, verify.parse_solution(s))
            if not v['pass']:
                flags.append('VERIFY ' + str(v['failures'])[:120])
        if ns == 'Optimal' and sg * (d['obj'] - ref) > 1.05e-4 * max(1, abs(ref)):
            flags.append(f"FALSE_OPT {d['obj']} vs {ref}")
    h = rh.solve_with_highs(p, threads=THR, time_limit=TL, extract_solution=False)
    S = ('Optimal', 'Infeasible')
    tot['H'] += h['status'] in S
    tot['N'] += ns in S
    bad += bool(flags)
    fmt = lambda x: 'none' if x is None else f'{x:.7g}'
    print(f"{n:20} ref={fmt(ref):>12} N {ns:10} {nt:5.1f}s obj={fmt(d.get('obj')):>12} db={fmt(d.get('dual_bound')):>12} | "
          f"H {h['status']:10} {h['wall_time_s']:5.1f}s obj={fmt(h['obj']):>12} db={fmt(h['dual_bound']):>12} {' '.join(flags)}", flush=True)
print('ran', n_run, 'solved', tot, 'native soundness flags', bad)
