import random, sys, os, json, subprocess, tempfile, math, time, collections
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(BENCH_DIR)
_BIN_NAME = 'native-milp.exe' if os.name == 'nt' else 'native-milp'
BIN = os.environ.get('NATIVE_MILP_BIN', os.path.join(REPO_ROOT, 'target', 'release', _BIN_NAME))
sys.path.insert(0, BENCH_DIR)
INF = math.inf
FAMS = ['int', 'bigm', 'scaled', 'eq', 'ranged', 'setpart', 'knap', 'mixed', 'lp', 'free', 'infeas', 'deg']


def gen(seed):
    R = random.Random(seed)
    fam = R.choice(FAMS)
    n, m = R.randint(1, 10), R.randint(1, 8)
    cols, rows = [], []
    for j in range(n):
        it = fam != 'lp' and R.random() < .75
        lo = 0
        up = R.choice([1, 1, 1, 3, 10, 50]) if it else R.choice([1, 5.5, 100, INF])
        if fam in ('int', 'free', 'mixed') and R.random() < .35:
            lo = -R.randint(1, 20)
        if fam == 'free' and R.random() < .4:
            lo = -INF
        if fam == 'free' and R.random() < .2:
            up = INF
        if (fam == 'bigm' and j % 2) or fam == 'setpart':
            it, lo, up = True, 0, 1
        if R.random() < .05 and lo > -INF:
            up = lo
        c = R.choice([0, R.randint(-20, 20), round(R.uniform(-10, 10), 3)])
        cols.append((it, lo, up, c))
    x0 = []
    for it, lo, up, c in cols:
        a = lo if lo > -INF else -10
        b = up if up < INF else a + 20
        v = R.uniform(a, b)
        x0.append(min(max(round(v), a), b) if it else v)
    for i in range(m):
        sc = 10.0 ** R.randint(-6, 8) if fam == 'scaled' else 1
        if fam == 'bigm' and n >= 2:
            j = 2 * R.randrange(n // 2)
            rows.append(({j: 1.0, j + 1: -R.choice([1e2, 1e4, 1e6, 1e7])}, -INF, 0.0))
            continue
        d = R.choice([.3, .6, 1])
        a = {}
        for j in range(n):
            if R.random() < d:
                v = R.randint(-9, 9) if fam != 'mixed' else round(R.uniform(-9, 9), R.choice([1, 4]))
                if fam == 'setpart':
                    v = 1
                if fam == 'knap':
                    v = R.randint(1, 60)
                if v:
                    a[j] = v * sc
        act = math.fsum(v * x0[j] for j, v in a.items())
        g = R.random()
        if fam == 'setpart':
            lo = up = 1.0
        elif (fam == 'eq' and g < .6) or g < .12:
            lo = up = act
        elif fam == 'ranged' or g < .25:
            lo = act - R.randint(0, 5) * sc
            up = lo + R.choice([5.5, 6, 7]) * sc
        elif g < .6:
            lo, up = -INF, act + R.choice([0, .5, 3]) * sc
        else:
            lo, up = act - R.choice([0, .5, 3]) * sc, INF
        if fam == 'infeas' and R.random() < .4:
            s = R.choice([.5, 1, 20])
            lo, up = lo + s, up + s
        if fam == 'infeas' and R.random() < .3:
            a = {j: 2 * v for j, v in a.items()}
            lo = up = float(2 * R.randint(0, 9) + 1)
        rows.append((a, lo, up))
    if fam == 'bigm':
        rows.append(({j: 1.0 for j in range(0, n, 2)}, float(R.randint(1, 20)), INF))
    if fam == 'deg':
        for _ in range(4):
            rows.append(rows[R.randrange(len(rows))])
    return fam, cols, rows, R.choice([0, 0, -1234.5, 1e6, 17]), R.random() < .3


def mps(cols, rows, off, mx):
    o = ['NAME T'] + (['OBJSENSE', '    MAX'] if mx else []) + ['ROWS', ' N obj']
    rh, rg = [], []
    for i, (a, lo, up) in enumerate(rows):
        if lo == up:
            s, r = 'E', lo
        elif lo > -INF and up < INF:
            s, r = 'G', lo
            rg.append((i, up - lo))
        elif up < INF:
            s, r = 'L', up
        else:
            s, r = 'G', lo
        o.append(f' {s} r{i}')
        rh.append((i, r))
    o.append('COLUMNS')
    for j, (it, lo, up, c) in enumerate(cols):
        if it:
            o.append(f" M{j} 'MARKER' 'INTORG'")
        o.append(f' x{j} obj {c!r}')
        for i, (a, _, _) in enumerate(rows):
            if j in a:
                o.append(f' x{j} r{i} {a[j]!r}')
        if it:
            o.append(f" N{j} 'MARKER' 'INTEND'")
    o.append('RHS')
    if off:
        o.append(f' R obj {-off!r}')
    o += [f' R r{i} {r!r}' for i, r in rh]
    if rg:
        o += ['RANGES'] + [f' G r{i} {r!r}' for i, r in rg]
    o.append('BOUNDS')
    for j, (it, lo, up, c) in enumerate(cols):
        o.append(f' MI B x{j}' if lo == -INF else f' LO B x{j} {float(lo)!r}')
        o.append(f' UP B x{j} {float(up)!r}' if up < INF else f' PL B x{j}')
    return '\n'.join(o + ['ENDATA', ''])


def highs(path):
    import highspy
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('threads', 1)
    h.setOptionValue('time_limit', 5.0)
    h.setOptionValue('mip_rel_gap', 1e-9)
    h.setOptionValue('mip_feasibility_tolerance', 1e-9)
    h.setOptionValue('primal_feasibility_tolerance', 1e-9)
    h.readModel(path)
    h.run()
    st = h.modelStatusToString(h.getModelStatus())
    i = h.getInfo()
    ok = int(i.primal_solution_status) == 2
    return st, (list(h.getSolution().col_value) if ok else None), i.objective_function_value


def native(path, td, args):
    sp = os.path.join(td, 's.json')
    if os.path.exists(sp):
        os.remove(sp)
    try:
        p = subprocess.run([BIN, path, '--time-limit', '5', '--sol-out', sp, '--quiet', *args],
                           capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        return 'HANG', {}, ''
    if p.returncode or not os.path.exists(sp):
        return f'CRASH{p.returncode}', {}, p.stderr[-300:]
    d = json.load(open(sp))
    return d.get('status'), d, p.stderr


def viol(M, x):
    """(bound, integrality, row) violation with integers rounded first, plus objective."""
    b = max([0] + [max(l - a, a - u) for a, l, u in zip(x, M.col_lower, M.col_upper)])
    q = max([0] + [abs(a - round(a)) for a, t in zip(x, M.col_is_int) if t])
    x = [round(a) if t else a for a, t in zip(x, M.col_is_int)]
    r = 0
    for e, l, u in zip(M.row_entries, M.row_lower, M.row_upper):
        ac = math.fsum(c * x[j] for j, c in e)
        r = max(r, l - ac, ac - u)
    return b, q, r, math.fsum([c * a for c, a in zip(M.col_cost, x)] + [M.obj_offset])


def one(seed):
    import verify
    fam, cols, rows, off, mx = gen(seed)
    out = []
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 't.mps')
        with open(p, 'w', newline='\n') as f:
            f.write(mps(cols, rows, off, mx))
        M = verify.parse_mps(p)
        hs, hx, ho = highs(p)
        sg = -1 if mx else 1
        hv = viol(M, hx) if hx else None
        hgood = bool(hv) and max(hv[:3]) <= 1e-9
        for args in (['--threads', '1'], ['--threads', '1', '--mip-rel-gap', '1e-9'],
                     ['--threads', '2', '--mip-rel-gap', '1e-9']):
            st, d, err = native(p, td, args)
            tight = '1e-9' in args

            def w(k, *z):
                out.append((k, seed, fam, args[1] + ('t' if tight else ''), st, d.get('obj'), d.get('dual_bound'),
                            'H', hs, ho, tuple('%.1e' % q for q in hv[:3]) if hv else None, *z))
            if st == 'HANG' or str(st).startswith('CRASH'):
                w('CRASH', err)
                continue
            s = str(st).lower().replace('_', '')
            nv = None
            if d.get('values') is not None and s in ('optimal', 'timelimit', 'feasible'):
                nv = viol(M, [d['values'].get(c, 0.) for c in M.col_names])
                if max(nv[:3]) > 1e-6:
                    w('INFEAS_SOL', nv)
                if abs(nv[3] - d['obj']) > 1e-6 * max(1, abs(nv[3])):
                    w('OBJ_LIE', nv[3])
            T = 1e-6 * max(1, abs(hv[3])) if hv else 0
            if s == 'infeasible' and hgood:
                w('FALSE_INFEAS')
            if hgood and d.get('dual_bound') is not None and sg * (d['dual_bound'] - hv[3]) > T:
                w('DUAL_OVERSHOOT', sg * (d['dual_bound'] - hv[3]))
            if s == 'optimal' and nv and hgood:
                g = sg * (nv[3] - hv[3])
                if g > max(T, (0 if tight else 1.01e-4) * abs(nv[3])):
                    w('FALSE_OPT', g)
            if s == 'optimal' and hs == 'Infeasible':
                w('OPT_VS_HINF', nv and nv[:3])
            if s == 'optimal' and 'nbounded' in hs:
                w('OPT_VS_HUNB')
            if s == 'unbounded' and hs in ('Optimal', 'Infeasible'):
                w('FALSE_UNB')
            if 'or' in s and 'unb' in s and hs == 'Optimal':
                w('INForUNB_VS_OPT')
            if s in ('timelimit', 'feasible', 'unknown', 'numericalerror'):
                w('NOTSOLVED')
    return fam, hs, out


if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2])
    t = time.time()
    C, H, ex, done = collections.Counter(), collections.Counter(), {}, 0
    with ProcessPoolExecutor(4) as P:
        for fam, hs, out in P.map(one, range(a, b), chunksize=5):
            done += 1
            H[hs] += 1
            for o in out:
                C[(o[0], o[2])] += 1
                ex.setdefault(o[0], []).append(o)
    print(done, 'inst x3 native configs', round(time.time() - t), 's', dict(H))
    print(dict(C))
    for k, v in ex.items():
        print(k, len(v))
        for z in v[:12]:
            print('   ', z)
