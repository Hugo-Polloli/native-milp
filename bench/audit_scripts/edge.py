"""Hand-written parser / corner cases: native vs HiGHS vs bench/verify.py."""
import os, sys, json, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(BENCH_DIR)
sys.path.insert(0, BENCH_DIR)
import verify, highspy
_BIN_NAME = 'native-milp.exe' if os.name == 'nt' else 'native-milp'
BIN = os.environ.get('NATIVE_MILP_BIN', os.path.join(REPO_ROOT, 'target', 'release', _BIN_NAME))


def M(rows, cols, rhs='', bounds='', extra='', ranges='', sense=''):
    return (f"NAME T\n{sense}ROWS\n N obj\n{rows}COLUMNS\n{cols}RHS\n{rhs}"
            + (f"RANGES\n{ranges}" if ranges else '') + (f"BOUNDS\n{bounds}" if bounds else '') + extra + "ENDATA\n")


I = " M1 'MARKER' 'INTORG'\n"
E = " M2 'MARKER' 'INTEND'\n"
C = {
    'zero_vars_zero_rows': M('', ''),
    'zero_vars_infeas_row': M(' G r1\n', '', ' R r1 1\n'),
    'no_rows_bounded': M('', ' x obj -1\n', '', ' UP B x 5\n'),
    'no_rows_unbounded': M('', ' x obj -1\n'),
    'int_unbounded': M(' L r1\n', I + ' x obj -1 r1 1\n y obj -1 r1 -1\n' + E, ' R r1 1\n', ' PL B x\n PL B y\n'),
    'int_free_infeasible_parity': M(' E r1\n', I + ' x obj 1 r1 2\n y obj 1 r1 -2\n' + E, ' R r1 1\n', ' FR B x\n FR B y\n'),
    'int_huge_bounds_parity': M(' E r1\n', I + ' x obj 1 r1 2\n y obj 1 r1 -2\n' + E, ' R r1 1\n', ' UP B x 1000000\n UP B y 1000000\n'),
    'neg_UP_no_LO': M(' G r1\n', ' x obj 1 r1 1\n', ' R r1 -10\n', ' UP B x -2\n'),
    'int_no_bounds': M(' L r1\n', I + ' x obj -1 r1 1\n' + E, ' R r1 7.5\n'),
    'obj_offset_neg': M(' G r1\n', ' x obj 1 r1 1\n', ' R obj 100\n R r1 3\n'),
    'range_E_neg': M(' E r1\n', ' x obj 1 r1 1\n', ' R r1 5\n', '', '', ' G r1 -2\n'),
    'range_E_pos_max': M(' E r1\n', ' x obj 1 r1 1\n', ' R r1 5\n', '', '', ' G r1 2\n', 'OBJSENSE\n    MAX\n'),
    'range_L_negval': M(' L r1\n', ' x obj 1 r1 1\n', ' R r1 5\n', '', '', ' G r1 -2\n'),
    'frac_int_bounds': M(' L r1\n', I + ' x obj -1 r1 1\n' + E, ' R r1 100\n', ' LO B x 0.5\n UP B x 3.7\n'),
    'empty_int_domain': M(' L r1\n', I + ' x obj -1 r1 1\n' + E, ' R r1 100\n', ' LO B x 2.2\n UP B x 2.8\n'),
    'crossed_bounds': M(' L r1\n', ' x obj -1 r1 1\n', ' R r1 100\n', ' LO B x 3\n UP B x 2\n'),
    'sos1': M(' L r1\n', ' x obj -1 r1 1\n y obj -2 r1 1\n', ' R r1 5\n', ' UP B x 3\n UP B y 3\n', 'SOS\n S1 s1\n    x 1\n    y 2\n'),
    'semicont': M(' G r1\n', ' x obj 1 r1 1\n', ' R r1 1\n', ' LO B x 2\n SC B x 10\n'),
    'indicators': M(' L r1\n', I + ' b obj -1\n' + E + ' x obj -1 r1 1\n', ' R r1 1\n', ' BV B b\n UP B x 5\n', 'INDICATORS\n IF r1 b 1\n'),
    'dup_entry': M(' L r1\n', ' x obj -1 r1 1\n x r1 1\n', ' R r1 4\n'),
    'bigM_trickle_1e9': M(' L r1\n G r2\n', ' x obj 0 r1 1\n x r2 1\n' + I + ' b obj 1 r1 -1e9\n' + E, ' R r2 1\n', ' BV B b\n'),
    'coef_1e-9_row': M(' G r1\n', ' x obj 1 r1 1e-9\n', ' R r1 1e-9\n', ' UP B x 10\n'),
    'tiny_infeas_1e-5': M(' G r1\n L r2\n', ' x obj 1 r1 1\n x r2 1\n', ' R r1 1.00001\n R r2 1\n'),
    'int_big_1e8': M(' G r1\n', I + ' x obj 1 r1 3\n y obj 1 r1 5\n' + E, ' R r1 100000001\n', ' UP B x 1e9\n UP B y 1e9\n'),
    'neg_range_G_infinite_obj0': M(' G r1\n', ' x r1 1\n', ' R r1 2\n'),
    'truncated_no_ENDATA': M(' G r1\n', ' x obj 1 r1 1\n', ' R r1 3\n').replace('ENDATA\n', ''),
    'garbage': 'hello world\n',
}
for name, text in C.items():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 't.mps')
        open(p, 'w', newline='\n').write(text)
        h = highspy.Highs()
        h.setOptionValue('output_flag', False)
        rs = h.readModel(p)
        if rs == highspy.HighsStatus.kError:
            hs = 'READ_ERROR'
        else:
            h.run()
            hs = f"{h.modelStatusToString(h.getModelStatus())} {h.getInfo().objective_function_value:g}"
        s = os.path.join(td, 's.json')
        r = subprocess.run([BIN, p, '--time-limit', '5', '--sol-out', s, '--quiet'], capture_output=True, text=True)
        if os.path.exists(s):
            d = json.load(open(s))
            ns = f"{d['status']} {d.get('obj')} db={d.get('dual_bound')}"
        else:
            ns = f"rc={r.returncode} {r.stderr.strip()[:110]}"
        try:
            v = verify.verify_files(p, s) if os.path.exists(s) else None
            vs = v['verdict'] + ' ' + '; '.join(v['failures'])[:110] if v else '-'
        except Exception as e:
            vs = 'ERR ' + str(e)[-80:]
        print(f"{name:28} H[{hs}]  N[{ns}]  V[{vs}]")
