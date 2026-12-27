#!/usr/bin/env python3
"""Comprehensive unit and CLI tests for bench/verify.py."""

from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import verify  # noqa: E402


BASIC_MILP_MPS = """* Basic mixed-integer linear program
NAME          basic_milp
ROWS
 N  OBJ
 L  R_CAP
 G  R_DEM
 E  R_BAL
COLUMNS
    M0        'MARKER'                 'INTORG'
    x1        OBJ        3.0           R_CAP      2.0
    x1        R_DEM      1.0           R_BAL      1.0
    x2        OBJ        5.0           R_CAP      3.0
    x2        R_DEM      2.0           R_BAL      1.0
    M1        'MARKER'                 'INTEND'
    y1        OBJ        1.5           R_CAP      1.0
    y1        R_BAL     -1.0
RHS
    RHS1      R_CAP      7.0           R_DEM      2.0
    RHS1      R_BAL      0.0
BOUNDS
 UP BND1      y1         5.0
ENDATA
"""


class TestMpsParserAndVerifier(unittest.TestCase):
    def test_valid_milp_json_pass(self) -> None:
        model = verify.parse_mps_text(BASIC_MILP_MPS)
        self.assertEqual(model.name, "basic_milp")
        self.assertEqual(model.sense, "MIN")
        self.assertEqual(model.n_cols, 3)
        self.assertEqual(model.n_rows, 3)
        self.assertEqual(model.n_int, 2)
        # x1=0, x2=1, y1=1 => R_CAP=4<=7, R_DEM=2>=2, R_BAL=0==0, obj=6.5
        sol = verify.parse_solution(
            {
                "status": "optimal",
                "obj": 6.5,
                "dual_bound": 6.5,
                "values": {"x2": 1.0, "y1": 1.0},  # x1 omitted -> defaults to 0.0
            }
        )
        res = verify.verify_solution(model, sol, ref_obj=6.5, ref_status="optimal")
        self.assertTrue(res["pass"], res)
        self.assertEqual(res["verdict"], "PASS")
        self.assertAlmostEqual(res["recomputed_obj"], 6.5, places=12)
        self.assertAlmostEqual(res["obj_diff"], 0.0, places=12)
        self.assertEqual(res["max_bound_viol"], 0.0)
        self.assertEqual(res["max_int_viol"], 0.0)
        self.assertEqual(res["max_row_viol"], 0.0)

    def test_bound_cheat_fails(self) -> None:
        model = verify.parse_mps_text(BASIC_MILP_MPS)
        # x1 is INTORG with no BOUNDS -> default [0, 1]; set x1 = 2.0 (violates ub=1)
        sol = verify.parse_solution(
            {
                "status": "feasible",
                "obj": 9.0,
                "values": {"x1": 2.0, "x2": 0.0, "y1": 2.0},
            }
        )
        res = verify.verify_solution(model, sol)
        self.assertFalse(res["pass"])
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["checks"]["bounds"])
        self.assertAlmostEqual(res["max_bound_viol"], 1.0, places=12)
        self.assertEqual(res["details"]["worst_bound_var"]["var"], "x1")

        # Subtle bound cheat by 1e-5 on y1 (ub = 5.0)
        sol_subtle = verify.parse_solution(
            {
                "status": "feasible",
                "obj": 5.0 + 1.5 * 5.00001,
                "values": {"x1": 0.0, "x2": 1.0, "y1": 5.00001},
            }
        )
        res_subtle = verify.verify_solution(model, sol_subtle)
        self.assertFalse(res_subtle["pass"])
        self.assertFalse(res_subtle["checks"]["bounds"])
        self.assertAlmostEqual(res_subtle["max_bound_viol"], 1e-5, places=10)

        # Within tolerance (5e-7 <= 1e-6) on continuous variable y1 passes bounds
        mps_simple = """NAME b
ROWS
 N OBJ
 L R1
COLUMNS
 y OBJ 1.0 R1 1.0
RHS
 R R1 10.0
BOUNDS
 LO B y 2.0
 UP B y 5.0
ENDATA
"""
        m2 = verify.parse_mps_text(mps_simple)
        sol_ok = verify.parse_solution({"status": "feasible", "obj": 1.9999995, "values": {"y": 1.9999995}})
        res_ok = verify.verify_solution(m2, sol_ok)
        self.assertTrue(res_ok["pass"], res_ok)
        self.assertAlmostEqual(res_ok["max_bound_viol"], 5e-7, places=12)

        # Omitting a variable with positive lower bound fails (defaults to 0.0 < 2.0)
        sol_missing = verify.parse_solution({"status": "feasible", "obj": 0.0, "values": {}})
        res_missing = verify.verify_solution(m2, sol_missing)
        self.assertFalse(res_missing["pass"])
        self.assertFalse(res_missing["checks"]["bounds"])
        self.assertAlmostEqual(res_missing["max_bound_viol"], 2.0, places=12)

    def test_integrality_cheat_fails(self) -> None:
        model = verify.parse_mps_text(BASIC_MILP_MPS)
        # x1 = 0, x2 = 1.00001, y1 = 1.00001 => rows feasible, bounds violated by 1e-5 and int violated by 1e-5
        # Make x2 = 0.99999 (inside [0, 1] bounds!), x1 = 0.0, y1 = 0.99999 => check pure integrality failure
        mps = """NAME int_test
ROWS
 N OBJ
 G R1
COLUMNS
 M0 'MARKER' 'INTORG'
 x1 OBJ 1.0 R1 1.0
 M1 'MARKER' 'INTEND'
RHS
 R R1 0.5
ENDATA
"""
        m = verify.parse_mps_text(mps)
        sol_cheat = verify.parse_solution({"status": "optimal", "obj": 0.99999, "values": {"x1": 0.99999}})
        res = verify.verify_solution(m, sol_cheat)
        self.assertFalse(res["pass"])
        self.assertTrue(res["checks"]["bounds"])
        self.assertTrue(res["checks"]["rows"])
        self.assertFalse(res["checks"]["integrality"])
        self.assertAlmostEqual(res["max_int_viol"], 1e-5, places=12)
        self.assertEqual(res["details"]["worst_int_var"]["var"], "x1")

        # 5e-7 integrality noise passes default 1e-6 tol
        sol_ok = verify.parse_solution({"status": "optimal", "obj": 1.0, "values": {"x1": 1.0 - 5e-7}})
        res_ok = verify.verify_solution(m, sol_ok)
        self.assertTrue(res_ok["pass"], res_ok)
        self.assertAlmostEqual(res_ok["max_int_viol"], 5e-7, places=12)

    def test_row_violation_fails(self) -> None:
        model = verify.parse_mps_text(BASIC_MILP_MPS)
        # x1=0, x2=1, y1=1.00001 => R_BAL = 0 + 1 - 1.00001 = -1e-5 (violates E 0.0)
        sol = verify.parse_solution(
            {
                "status": "feasible",
                "obj": 5.0 + 1.5 * 1.00001,
                "values": {"x1": 0.0, "x2": 1.0, "y1": 1.00001},
            }
        )
        res = verify.verify_solution(model, sol)
        self.assertFalse(res["pass"])
        self.assertTrue(res["checks"]["bounds"])
        self.assertTrue(res["checks"]["integrality"])
        self.assertFalse(res["checks"]["rows"])
        self.assertAlmostEqual(res["max_row_viol"], 1e-5, places=11)
        self.assertEqual(res["details"]["worst_row"]["row"], "R_BAL")

    def test_ranges_all_sign_rules(self) -> None:
        mps = """NAME ranges_test
ROWS
 N OBJ
 L L_POS
 L L_NEG
 G G_POS
 G G_NEG
 E E_POS
 E E_NEG
COLUMNS
 x1 OBJ 1.0 L_POS 1.0
 x2 OBJ 1.0 L_NEG 1.0
 x3 OBJ 1.0 G_POS 1.0
 x4 OBJ 1.0 G_NEG 1.0
 x5 OBJ 1.0 E_POS 1.0
 x6 OBJ 1.0 E_NEG 1.0
RHS
 RHS1 L_POS 10.0 L_NEG 10.0
 RHS1 G_POS 10.0 G_NEG 10.0
 RHS1 E_POS 10.0 E_NEG 10.0
RANGES
 RNG1 L_POS 3.0 L_NEG -3.0
 RNG1 G_POS 3.0 G_NEG -3.0
 RNG1 E_POS 3.0 E_NEG -3.0
ENDATA
"""
        m = verify.parse_mps_text(mps)
        expected = {
            "L_POS": (7.0, 10.0),
            "L_NEG": (7.0, 10.0),
            "G_POS": (10.0, 13.0),
            "G_NEG": (10.0, 13.0),
            "E_POS": (10.0, 13.0),
            "E_NEG": (7.0, 10.0),
        }
        for name, lhs, rhs in zip(m.row_names, m.row_lower, m.row_upper):
            self.assertEqual((lhs, rhs), expected[name], f"row {name}")

        # Inside all ranges passes
        base_vals = {"x1": 8.0, "x2": 7.0, "x3": 13.0, "x4": 11.5, "x5": 12.0, "x6": 8.5}
        res_ok = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(base_vals.values()), "values": base_vals})
        )
        self.assertTrue(res_ok["pass"], res_ok)

        # Violate lower bound of L_POS (6.9999 < 7.0)
        bad_l = dict(base_vals, x1=6.9999)
        res_l = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(bad_l.values()), "values": bad_l})
        )
        self.assertFalse(res_l["pass"])
        self.assertEqual(res_l["details"]["worst_row"]["row"], "L_POS")
        self.assertAlmostEqual(res_l["max_row_viol"], 1e-4, places=10)

        # Violate upper bound of G_NEG (13.0001 > 13.0)
        bad_g = dict(base_vals, x4=13.0001)
        res_g = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(bad_g.values()), "values": bad_g})
        )
        self.assertFalse(res_g["pass"])
        self.assertEqual(res_g["details"]["worst_row"]["row"], "G_NEG")
        self.assertAlmostEqual(res_g["max_row_viol"], 1e-4, places=10)

        # Violate lower bound of E_POS (9.9999 < 10.0)
        bad_ep = dict(base_vals, x5=9.9999)
        res_ep = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(bad_ep.values()), "values": bad_ep})
        )
        self.assertFalse(res_ep["pass"])
        self.assertEqual(res_ep["details"]["worst_row"]["row"], "E_POS")

        # Violate upper bound of E_NEG (10.0001 > 10.0)
        bad_en = dict(base_vals, x6=10.0001)
        res_en = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(bad_en.values()), "values": bad_en})
        )
        self.assertFalse(res_en["pass"])
        self.assertEqual(res_en["details"]["worst_row"]["row"], "E_NEG")

    def test_all_bound_types_and_intorg_rules(self) -> None:
        mps = """NAME bounds_all
ROWS
 N OBJ
 L R1
COLUMNS
 M0 'MARKER' 'INTORG'
 i_none OBJ 1.0 R1 1.0
 i_lo   OBJ 1.0 R1 1.0
 i_mi   OBJ 1.0 R1 1.0
 i_pl   OBJ 1.0 R1 1.0
 M1 'MARKER' 'INTEND'
 c_lo   OBJ 1.0 R1 1.0
 c_up   OBJ 1.0 R1 1.0
 c_fx   OBJ 1.0 R1 1.0
 c_fr   OBJ 1.0 R1 1.0
 c_mi   OBJ 1.0 R1 1.0
 c_pl   OBJ 1.0 R1 1.0
 c_bv   OBJ 1.0 R1 1.0
 c_li   OBJ 1.0 R1 1.0
 c_ui   OBJ 1.0 R1 1.0
RHS
 R R1 1000.0
BOUNDS
 LO B i_lo 3.0
 MI B i_mi
 PL B i_pl
 LO B c_lo -5.0
 UP B c_up 4.0
 FX B c_fx 2.5
 FR B c_fr
 MI B c_mi
 PL B c_pl
 BV B c_bv
 LI B c_li 2.0
 UI B c_ui 7.0
ENDATA
"""
        m = verify.parse_mps_text(mps)
        by_name = {
            name: (m.col_lower[j], m.col_upper[j], m.col_is_int[j])
            for j, name in enumerate(m.col_names)
        }
        self.assertEqual(by_name["i_none"], (0.0, 1.0, True))
        self.assertEqual(by_name["i_lo"], (3.0, math.inf, True))
        self.assertEqual(by_name["i_mi"], (-math.inf, math.inf, True))
        self.assertEqual(by_name["i_pl"], (0.0, math.inf, True))
        self.assertEqual(by_name["c_lo"], (-5.0, math.inf, False))
        self.assertEqual(by_name["c_up"], (0.0, 4.0, False))
        self.assertEqual(by_name["c_fx"], (2.5, 2.5, False))
        self.assertEqual(by_name["c_fr"], (-math.inf, math.inf, False))
        self.assertEqual(by_name["c_mi"], (-math.inf, math.inf, False))
        self.assertEqual(by_name["c_pl"], (0.0, math.inf, False))
        self.assertEqual(by_name["c_bv"], (0.0, 1.0, True))
        self.assertEqual(by_name["c_li"], (2.0, math.inf, True))
        self.assertEqual(by_name["c_ui"], (0.0, 7.0, True))

        # Test valid point respecting every bound and integrality
        vals = {
            "i_none": 1.0,
            "i_lo": 5.0,
            "i_mi": -10.0,
            "i_pl": 4.0,
            "c_lo": -4.5,
            "c_up": 3.5,
            "c_fx": 2.5,
            "c_fr": -100.25,
            "c_mi": -50.0,
            "c_pl": 12.25,
            "c_bv": 1.0,
            "c_li": 3.0,
            "c_ui": 7.0,
        }
        res = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(vals.values()), "values": vals})
        )
        self.assertTrue(res["pass"], res)

        # Fractional c_li must fail integrality
        bad_li = dict(vals, c_li=3.5)
        res_li = verify.verify_solution(
            m, verify.parse_solution({"status": "feasible", "obj": sum(bad_li.values()), "values": bad_li})
        )
        self.assertFalse(res_li["pass"])
        self.assertFalse(res_li["checks"]["integrality"])

    def test_objective_mismatch_offset_and_objname(self) -> None:
        mps = """NAME obj_features
OBJSENSE
  MIN
OBJNAME
  OBJ2
ROWS
 N OBJ1
 N OBJ2
 G R1
COLUMNS
 x1 OBJ1 999.0 OBJ2 2.0
 x1 R1 1.0
RHS
 RHS1 OBJ2 5.0 R1 3.0
ENDATA
"""
        m = verify.parse_mps_text(mps)
        self.assertEqual(m.obj_name, "OBJ2")
        self.assertEqual(m.obj_offset, -5.0)
        # x1 = 3 => obj = 2*3 - 5 = 1.0
        res_ok = verify.verify_solution(
            m, verify.parse_solution({"status": "optimal", "obj": 1.0, "dual_bound": 1.0, "values": {"x1": 3.0}})
        )
        self.assertTrue(res_ok["pass"], res_ok)
        self.assertAlmostEqual(res_ok["recomputed_obj"], 1.0, places=12)

        # Wrong reported objective fails
        res_bad = verify.verify_solution(
            m, verify.parse_solution({"status": "optimal", "obj": 1.001, "dual_bound": 1.0, "values": {"x1": 3.0}})
        )
        self.assertFalse(res_bad["pass"])
        self.assertFalse(res_bad["checks"]["objective"])
        self.assertAlmostEqual(res_bad["obj_diff"], 0.001, places=12)

    def test_max_sense_dual_bound_and_reference_cheats(self) -> None:
        mps = """NAME max_test
OBJSENSE
  MAX
ROWS
 N OBJ
 L R1
COLUMNS
 x1 OBJ 2.0 R1 1.0
RHS
 RHS1 OBJ 5.0 R1 3.0
ENDATA
"""
        m = verify.parse_mps_text(mps)
        self.assertEqual(m.sense, "MAX")
        # Optimal x1 = 3.0 => obj = 2*3 - 5 = 1.0
        res_ok = verify.verify_solution(
            m,
            verify.parse_solution({"status": "optimal", "obj": 1.0, "dual_bound": 1.0, "values": {"x1": 3.0}}),
            ref_obj=1.0,
            ref_status="optimal",
        )
        self.assertTrue(res_ok["pass"], res_ok)

        # MAX dual_bound < primal_obj is invalid
        res_db_bad = verify.verify_solution(
            m,
            verify.parse_solution({"status": "feasible", "obj": 1.0, "dual_bound": 0.99, "values": {"x1": 3.0}}),
        )
        self.assertFalse(res_db_bad["pass"])
        self.assertFalse(res_db_bad["checks"]["dual_bound"])

        # MAX dual_bound >= primal_obj is valid
        res_db_ok = verify.verify_solution(
            m,
            verify.parse_solution({"status": "feasible", "obj": -1.0, "dual_bound": 2.0, "values": {"x1": 2.0}}),
            ref_obj=1.0,
            ref_status="optimal",
        )
        self.assertTrue(res_db_ok["pass"], res_db_ok)

        # MAX premature suboptimal optimal claim (x1 = 2 => obj = -1 < ref_obj = 1.0)
        res_sub = verify.verify_solution(
            m,
            verify.parse_solution({"status": "optimal", "obj": -1.0, "dual_bound": -1.0, "values": {"x1": 2.0}}),
            ref_obj=1.0,
            ref_status="optimal",
        )
        self.assertFalse(res_sub["pass"])
        self.assertFalse(res_sub["checks"]["reference"])
        self.assertFalse(res_sub["checks"]["dual_bound"])

        # MAX fake-better-than-optimal cheat (against bogus ref_obj = 0.0)
        res_cheat = verify.verify_solution(
            m,
            verify.parse_solution({"status": "feasible", "obj": 1.0, "values": {"x1": 3.0}}),
            ref_obj=0.0,
            ref_status="optimal",
        )
        self.assertFalse(res_cheat["pass"])
        self.assertFalse(res_cheat["checks"]["reference"])

    def test_min_reference_cheats_and_infeasible_status(self) -> None:
        model = verify.parse_mps_text(BASIC_MILP_MPS)
        # MIN dual_bound > primal_obj fails
        res_db = verify.verify_solution(
            model,
            verify.parse_solution(
                {"status": "feasible", "obj": 6.5, "dual_bound": 6.6, "values": {"x2": 1.0, "y1": 1.0}}
            ),
        )
        self.assertFalse(res_db["pass"])
        self.assertFalse(res_db["checks"]["dual_bound"])

        # MIN premature suboptimal claim (x1=1, x2=1, y1=2 => obj=11.0 > ref=6.5)
        res_sub = verify.verify_solution(
            model,
            verify.parse_solution(
                {"status": "optimal", "obj": 11.0, "dual_bound": 11.0, "values": {"x1": 1.0, "x2": 1.0, "y1": 2.0}}
            ),
            ref_obj=6.5,
            ref_status="optimal",
        )
        self.assertFalse(res_sub["pass"])
        self.assertFalse(res_sub["checks"]["reference"])
        self.assertFalse(res_sub["checks"]["dual_bound"])

        # MIN fake-better-than-optimal (feasible point with obj 6.5 against ref 10.0)
        res_better = verify.verify_solution(
            model,
            verify.parse_solution({"status": "feasible", "obj": 6.5, "values": {"x2": 1.0, "y1": 1.0}}),
            ref_obj=10.0,
            ref_status="optimal",
        )
        self.assertFalse(res_better["pass"])
        self.assertFalse(res_better["checks"]["reference"])

        # False infeasible when reference is optimal fails
        res_false_inf = verify.verify_solution(
            model,
            verify.parse_solution({"status": "infeasible"}),
            ref_obj=6.5,
            ref_status="optimal",
        )
        self.assertFalse(res_false_inf["pass"])
        self.assertFalse(res_false_inf["checks"]["reference"])

        # Confirmed infeasible passes
        res_true_inf = verify.verify_solution(
            model,
            verify.parse_solution({"status": "infeasible"}),
            ref_status="infeasible",
        )
        self.assertTrue(res_true_inf["pass"], res_true_inf)

        # Unconfirmed infeasible without --ref-status fails
        res_unconf_inf = verify.verify_solution(
            model,
            verify.parse_solution({"status": "infeasible"}),
        )
        self.assertFalse(res_unconf_inf["pass"])

    def test_duplicate_mps_entries_accumulate(self) -> None:
        mps = """NAME dup_test
ROWS
 N OBJ
 E R1
COLUMNS
 x1 OBJ 1.5 R1 1.0e16
 x1 OBJ 2.5 R1 2.0
 x2 OBJ 1.0 R1 1.0
 x1 R1 -1.0e16 $ inline comment ignored
RHS
 R1 5.0
ENDATA
"""
        # Unnamed RHS ("R1 5.0"), duplicate x1 in OBJ (1.5+2.5=4.0), duplicate x1 in R1 (1e16+2-1e16=2.0)
        m = verify.parse_mps_text(mps)
        self.assertAlmostEqual(m.col_cost[m.col_index["x1"]], 4.0, places=12)
        # x1 = 2, x2 = 1 => R1 = 2*2 + 1 = 5 == 5, obj = 4*2 + 1*1 = 9
        res = verify.verify_solution(
            m, verify.parse_solution({"status": "optimal", "obj": 9.0, "values": {"x1": 2.0, "x2": 1.0}})
        )
        self.assertTrue(res["pass"], res)

        # If duplicates were overwritten instead of accumulated, R1 would be wrong
        res_bad = verify.verify_solution(
            m, verify.parse_solution({"status": "optimal", "obj": 9.0, "values": {"x1": 1.0, "x2": 1.0}})
        )
        self.assertFalse(res_bad["pass"])
        self.assertFalse(res_bad["checks"]["rows"])

    def test_cancellation_exact_and_kahan_catch_violation(self) -> None:
        # 1e16 * x1 + 1.0 * x2 - 1e16 * x3 <= 0.5
        # At x = (1, 1, 1): exact activity = 1.0 > 0.5 (violation = 0.5),
        # whereas naive left-to-right float64 sum ((1e16 + 1.0) - 1e16) evaluates to 0.0!
        mps = """NAME cancel_test
ROWS
 N OBJ
 L R_CANCEL
COLUMNS
 x1 OBJ 1.0 R_CANCEL 1.0e16
 x2 OBJ 1.0 R_CANCEL 1.0
 x3 OBJ 1.0 R_CANCEL -1.0e16
RHS
 R R_CANCEL 0.5
ENDATA
"""
        m = verify.parse_mps_text(mps)
        sol = verify.parse_solution({"status": "feasible", "obj": 3.0, "values": {"x1": 1.0, "x2": 1.0, "x3": 1.0}})

        res_exact = verify.verify_solution(m, sol, sum_mode="exact")
        self.assertFalse(res_exact["pass"])
        self.assertAlmostEqual(res_exact["max_row_viol"], 0.5, places=12)
        self.assertGreater(res_exact["details"]["max_row_cancellation_ratio"], 1e15)

        res_kahan = verify.verify_solution(m, sol, sum_mode="kahan")
        self.assertFalse(res_kahan["pass"])
        self.assertAlmostEqual(res_kahan["max_row_viol"], 0.5, places=12)

        # Demonstrate that naive sum indeed loses the +1.0 term
        res_naive = verify.verify_solution(m, sol, sum_mode="naive")
        self.assertTrue(res_naive["pass"])

    def test_sol_file_formats_and_unknown_or_nan_vars(self) -> None:
        model = verify.parse_mps_text(BASIC_MILP_MPS)

        # Standard MIPLIB .sol format
        miplib_sol = """# Comment line
=status= optimal
=obj= 6.5
=dual= 6.5
x2 1
y1 1.0
"""
        res = verify.verify_solution(model, verify.parse_sol_text(miplib_sol))
        self.assertTrue(res["pass"], res)

        # HiGHS .sol format (must stop before # Rows)
        highs_sol = """Model status
Optimal

# Primal solution values
Feasible
Objective 6.5
# Columns 3
x1 0
x2 1
y1 1
# Rows 3
R_CAP 4
R_DEM 2
R_BAL 0
"""
        res_h = verify.verify_solution(model, verify.parse_sol_text(highs_sol))
        self.assertTrue(res_h["pass"], res_h)

        # Unknown variable fails
        res_unk = verify.verify_solution(
            model,
            verify.parse_solution({"status": "feasible", "obj": 6.5, "values": {"x2": 1.0, "y1": 1.0, "ghost": 0.0}}),
        )
        self.assertFalse(res_unk["pass"])
        self.assertFalse(res_unk["checks"]["unknown_vars"])

        # NaN value fails and still produces strict RFC 8259 JSON
        res_nan = verify.verify_solution(
            model,
            verify.parse_solution({"status": "feasible", "obj": float("nan"), "values": {"x2": float("nan")}}),
        )
        self.assertFalse(res_nan["pass"])
        self.assertFalse(res_nan["checks"]["finite"])
        json.dumps(res_nan, allow_nan=False)

    def test_unsupported_sections_raise(self) -> None:
        mps_sos = """NAME sos_bad
ROWS
 N OBJ
 L R1
COLUMNS
 x1 OBJ 1.0 R1 1.0
RHS
 R R1 1.0
SOS
 S1 S1
  x1 1.0
ENDATA
"""
        with self.assertRaises(verify.MpsParseError):
            verify.parse_mps_text(mps_sos)

        mps_sc = """NAME sc_bad
ROWS
 N OBJ
 L R1
COLUMNS
 x1 OBJ 1.0 R1 1.0
RHS
 R R1 10.0
BOUNDS
 SC B x1 5.0
ENDATA
"""
        with self.assertRaises(verify.MpsParseError):
            verify.parse_mps_text(mps_sc)

    def test_gzipped_mps_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gz_path = tmp / "basic.mps.gz"
            with gzip.open(gz_path, "wb") as gz:
                gz.write(BASIC_MILP_MPS.encode("ascii"))

            sol_ok_path = tmp / "ok.json"
            sol_ok_path.write_text(
                json.dumps({"status": "optimal", "obj": 6.5, "dual_bound": 6.5, "values": {"x2": 1.0, "y1": 1.0}}),
                encoding="utf-8",
            )

            sol_bad_path = tmp / "bad.json"
            sol_bad_path.write_text(
                json.dumps({"status": "optimal", "obj": 6.5, "dual_bound": 6.5, "values": {"x2": 0.9999, "y1": 1.0}}),
                encoding="utf-8",
            )

            verify_script = str(BENCH_DIR / "verify.py")

            # PASS -> exit code 0
            p_ok = subprocess.run(
                [sys.executable, verify_script, str(gz_path), str(sol_ok_path), "--ref-obj", "6.5", "--ref-status", "optimal"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stdout + p_ok.stderr)
            out_ok = json.loads(p_ok.stdout)
            self.assertEqual(out_ok["verdict"], "PASS")
            self.assertTrue(out_ok["pass"])

            # FAIL -> exit code 1
            p_bad = subprocess.run(
                [sys.executable, verify_script, str(gz_path), str(sol_bad_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_bad.returncode, 1, p_bad.stdout + p_bad.stderr)
            out_bad = json.loads(p_bad.stdout)
            self.assertEqual(out_bad["verdict"], "FAIL")
            self.assertFalse(out_bad["pass"])
            self.assertFalse(out_bad["checks"]["integrality"])

            # Stdin JSON -> exit code 0
            p_stdin = subprocess.run(
                [sys.executable, verify_script, str(gz_path), "-", "--compact"],
                input=sol_ok_path.read_text(encoding="utf-8"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_stdin.returncode, 0, p_stdin.stdout + p_stdin.stderr)
            self.assertEqual(json.loads(p_stdin.stdout)["verdict"], "PASS")

            # Missing file -> exit code 2 + JSON error
            p_err = subprocess.run(
                [sys.executable, verify_script, str(tmp / "nonexistent.mps.gz"), str(sol_ok_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_err.returncode, 2)
            self.assertEqual(json.loads(p_err.stdout)["verdict"], "ERROR")


if __name__ == "__main__":
    unittest.main(verbosity=2)
