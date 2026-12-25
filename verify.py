#!/usr/bin/env python3
"""Pure Python 3 stdlib verifier for PC-002932 (coherent TFIM quantum annealing)."""
import cmath
import gzip
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

SUB = Path(__file__).resolve().parent / "submission"
EPS_LIST = [0.1, 0.01, 0.001, 0.0001]
RANKS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
PROD_GRID = [
    (16, [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0], 4, 0.012),
    (18, [1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0], 3, 0.01),
    (20, [1.0, 2.0, 4.0, 8.0, 12.0, 16.0], 2, 0.01),
]
DENSE_SNAPS = [0.10, 0.25, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.85, 0.92, 1.00]
ORIG_SNAPS = [0.25, 0.50, 0.65, 0.75, 0.85, 1.00]


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def finite_tree(x):
    if isinstance(x, bool):
        return True
    if isinstance(x, float):
        return math.isfinite(x)
    if isinstance(x, dict):
        return all(finite_tree(v) for v in x.values())
    if isinstance(x, list):
        return all(finite_tree(v) for v in x)
    return True


def load_gz(sub_dir, name):
    with gzip.open(sub_dir / name, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def min_chi_first(curve, eps, key, fallback):
    for row in curve:
        if row[key] <= eps:
            return row["chi"]
    return fallback


def min_chi_tail(curve, eps, key, fallback):
    for i in range(len(curve)):
        if all(row[key] <= eps for row in curve[i:]):
            return curve[i]["chi"]
    return fallback


def check_runs(runs, norm_guard, snaps, require_z2_zero=False, require_z2_broken=False):
    bounds = {
        "max_norm_err": norm_guard,
        "max_hermitian_err": 1e-11,
        "max_trace_err": 1e-10,
        "max_purity_err": 1e-10,
        "schmidt_trace_err": 1e-10,
        "eig_residual": 1e-10,
        "orthogonality_err": 1e-9,
        "max_projection_err": 1e-10,
    }
    first_map = {
        "infid": "chi_fid",
        "mz_err": "chi_mz",
        "mx_err": "chi_mx",
        "czz_err": "chi_czz",
        "edge_czz_err": "chi_edge_czz",
        "e_err": "chi_eng",
    }
    tail_map = {
        "mz_err": "chi_mz_tail",
        "mx_err": "chi_mx_tail",
        "czz_err": "chi_czz_tail",
        "edge_czz_err": "chi_edge_czz_tail",
        "e_err": "chi_eng_tail",
    }
    all_fields = list(first_map.keys())

    for r in runs:
        key = (r["tag"], r["n"], r["topology"], r["seed"], r["h_z"], r["t_a"])
        n = r["n"]
        m_cut = 1 << (n // 2)
        s_max = (n // 2) * math.log(2.0)

        require(abs(r["dt"] * r["nsteps"] - r["t_a"]) < 1e-11, f"dt*nsteps mismatch {key}")
        require(r["components"] == 1, f"disconnected graph {key}")
        require(r["neg_edges"] + r["pos_edges"] == r["num_edges"], f"edge sign sum {key}")
        if not r["frustrated"]:
            require(r["pos_edges"] == 0, f"FM graph has +1 edge {key}")
        if r["category"].startswith("rrg"):
            deg = int(r["category"][3:])
            require(r["deg_min"] == deg and r["deg_max"] == deg, f"non-regular RRG {key}")
            require(r["num_edges"] * 2 == n * deg, f"RRG edge count {key}")
        if r["h_z"] == 0.0:
            exp_ffr = (r["num_edges"] + r["E0"]) / (2.0 * r["num_edges"])
            require(abs(r["frustration_frac"] - exp_ffr) < 1e-12, f"frustration_frac {key}")
            if (not r["frustrated"]) or r["category"] == "1d":
                require(abs(r["frustration_frac"]) < 1e-12, f"unfrustrated has ffr>0 {key}")
                require(r["ground_degeneracy"] == 2, f"unfrustrated deg0!=2 {key}")

        require(r["min_raw_eval"] >= -1e-11, f"negative eval {key}")
        for bk, lim in bounds.items():
            require(0.0 <= r[bk] < lim, f"{bk}={r[bk]} >= {lim} at {key}")
        require(r["final_norm_err"] <= r["max_norm_err"] + 1e-15, f"final_norm_err {key}")

        if require_z2_zero:
            require(r["final_max_abs_mz"] < 1e-10, f"Z2 broken in symmetric run {key}")
            require(r["chi_mz"] == [1, 1, 1, 1], f"chi_mz not trivial in Z2 run {key}")
        if require_z2_broken:
            require(r["final_max_abs_mz"] > 5e-3, f"expected nonzero mz {key}")
            require(r["chi_mz_tail"][-1] >= 2, f"expected nontrivial chi_mz_tail {key}")

        ec = r["entropy_curve"]
        require(len(ec) == len(snaps), f"entropy_curve len {key}")
        for pt, sf in zip(ec, snaps):
            require(abs(pt["s"] - sf) <= 0.50001 / r["nsteps"], f"snapshot s {key}")
            require(-1e-10 <= pt["S2"] <= pt["S1"] + 1e-10, f"S2<=S1 {key}")
            require(pt["S1"] <= s_max + 1e-10, f"S1<=Smax {key}")
        require(abs(ec[-1]["S1"] - r["final_S1"]) < 1e-12, f"final_S1 {key}")
        require(abs(ec[-1]["S2"] - r["final_S2"]) < 1e-12, f"final_S2 {key}")
        require(abs(ec[-1]["Ex"] - r["final_Ex"]) < 1e-12, f"final_Ex {key}")
        require(abs(ec[-1]["e_res"] - r["res_energy_density"]) < 1e-12, f"res_energy_density {key}")
        require(abs(max(pt["S1"] for pt in ec) - r["peak_S1"]) < 1e-12, f"peak_S1 {key}")
        best_pt = max(ec, key=lambda pt: pt["S1"])
        require(abs(best_pt["s"] - r["peak_s"]) < 1e-12, f"peak_s {key}")

        tc = r["trunc_curve"]
        exp_chis = [c for c in RANKS if c <= m_cut]
        require([row["chi"] for row in tc] == exp_chis, f"rank grid {key}")
        for a, b in zip(tc, tc[1:]):
            require(b["infid"] <= a["infid"] + 1e-12, f"non-monotone infid {key}")
        for row in tc:
            for fk in all_fields:
                require(row[fk] >= 0.0, f"negative {fk} {key}")
            require(row["edge_czz_err"] <= row["czz_err"] + 1e-12, f"edge_czz > czz {key}")
        for fk in all_fields:
            require(tc[-1][fk] < 1e-9, f"full-rank error {fk} {key}")
        for fk, ck in first_map.items():
            exp = [min_chi_first(tc, eps, fk, m_cut) for eps in EPS_LIST]
            require(r[ck] == exp, f"{ck} mismatch {r[ck]} != {exp} at {key}")
        for fk, ck in tail_map.items():
            exp = [min_chi_tail(tc, eps, fk, m_cut) for eps in EPS_LIST]
            require(r[ck] == exp, f"{ck} mismatch {r[ck]} != {exp} at {key}")


def exact_2q_midpoint(ta, steps=4000):
    v0 = 1.0 / math.sqrt(2.0) + 0j
    v1 = 1.0 / math.sqrt(2.0) + 0j
    h = ta / steps
    for k in range(steps):
        s = (k + 0.5) * h / ta
        a = -s
        b = -2.0 * (1.0 - s)
        om = math.hypot(a, b)
        # exp(-i h (a Z + b X)) = cos(h*om) I - i sin(h*om)/om * (a Z + b X)
        co = math.cos(h * om)
        si = -1j * math.sin(h * om) / om
        nv0 = (co + si * a) * v0 + (si * b) * v1
        nv1 = (si * b) * v0 + (co - si * a) * v1
        v0, v1 = nv0, nv1
    # Full 2-qubit density matrix rho_A = Psi Psi^dagger, Psi = [[v0, v1], [v1, v0]] / sqrt(2)
    r00 = 0.5 * (abs(v0) ** 2 + abs(v1) ** 2)
    r01 = 0.5 * (v0 * v1.conjugate() + v1 * v0.conjugate())
    disc = abs(r01)
    l1 = max(0.0, r00 + disc)
    l2 = max(0.0, r00 - disc)
    s1 = -sum(l * math.log(l) for l in (l1, l2) if l > 0.0)
    s2 = -math.log(l1 * l1 + l2 * l2)
    ez = -(abs(v0) ** 2 - abs(v1) ** 2)
    ex = -4.0 * (v0.conjugate() * v1).real
    return s1, s2, ez, ex


def exact_8q_trotter2(ta, hz_field=0.0, steps=400):
    n = 8
    dim = 1 << n
    hz = []
    for st in range(dim):
        zs = [-1.0 if ((st >> i) & 1) else 1.0 for i in range(n)]
        e = -sum(zs[i] * zs[i + 1] for i in range(n - 1))
        if hz_field != 0.0:
            e -= hz_field * sum(zs)
        hz.append(e)
    inv_sq = 1.0 / math.sqrt(dim)
    psi = [inv_sq + 0j] * dim
    h = ta / steps
    for k in range(steps):
        s = (k + 0.5) * h / ta
        ph = -0.5 * h * s
        for st in range(dim):
            psi[st] *= cmath.rect(1.0, ph * hz[st])
        th = h * (1.0 - s)
        co = math.cos(th)
        si = 1j * math.sin(th)
        for q in range(n):
            bit = 1 << q
            step = bit << 1
            for base in range(0, dim, step):
                for off in range(bit):
                    i0 = base + off
                    i1 = i0 + bit
                    a = psi[i0]
                    b = psi[i1]
                    psi[i0] = co * a + si * b
                    psi[i1] = si * a + co * b
        for st in range(dim):
            psi[st] *= cmath.rect(1.0, ph * hz[st])
    probs = [abs(z) ** 2 for z in psi]
    ez = sum(p * e for p, e in zip(probs, hz))
    max_mz = 0.0
    ex = 0.0
    for q in range(n):
        bit = 1 << q
        step = bit << 1
        mz_q = sum(probs[st] * (-1.0 if (st & bit) else 1.0) for st in range(dim))
        max_mz = max(max_mz, abs(mz_q))
        acc = 0.0
        for base in range(0, dim, step):
            for off in range(bit):
                a = psi[base + off]
                b = psi[base + off + bit]
                acc += a.real * b.real + a.imag * b.imag
        ex -= 2.0 * acc
    return ez, ex, max_mz


def run_verify(sub_dir, quiet=False):
    prod = load_gz(sub_dir, "results_v2.json.gz")
    dtc = load_gz(sub_dir, "dt_check.json.gz")
    abl = load_gz(sub_dir, "ablation.json.gz")
    eref = load_gz(sub_dir, "exact_ref.json.gz")
    smoke = load_gz(sub_dir, "smoke_v2.json.gz")
    pilot = load_gz(sub_dir, "pilot_v2.json.gz")

    for name, obj in [
        ("results_v2", prod), ("dt_check", dtc), ("ablation", abl),
        ("exact_ref", eref), ("smoke_v2", smoke), ("pilot_v2", pilot),
    ]:
        require(obj["problem_id"] == "PC-002932", f"problem_id {name}")
        require(finite_tree(obj), f"nonfinite {name}")
        require(len(obj["runs"]) == obj["total_runs"], f"total_runs mismatch {name}")

    # 1. Exact production grid identity (411 runs, dt_mult=4)
    require(prod["mode"] == "production" and prod["dt_mult"] == 4, "prod metadata")
    expected_prod = []
    for n, tas, seeds, dt in PROD_GRID:
        graphs = [(x + "_fm", 0) for x in ("1d_chain", "2d_grid", "3d_cubic")]
        graphs += [(x + "_sg", s) for s in range(seeds) for x in ("1d_chain", "2d_grid", "3d_cubic", "rrg3", "rrg4")]
        for topo, seed in graphs:
            for ta in tas:
                expected_prod.append((n, topo, seed, ta, int(ta / dt + 0.5) * 4))
    require(len(prod["runs"]) == len(expected_prod) == 411, "prod count != 411")
    for r, key in zip(prod["runs"], expected_prod):
        got = (r["n"], r["topology"], r["seed"], r["t_a"], r["nsteps"])
        require(got == key, f"prod key mismatch {got} != {key}")
    check_runs(prod["runs"], 1e-4, DENSE_SNAPS, require_z2_zero=True)

    # 2. Check dt_check (28 runs, exact O(dt^5) RK4 norm scaling and O(dt^4) convergence)
    require(dtc["mode"] == "dt_check" and len(dtc["runs"]) == 28, "dt_check count")
    check_runs(dtc["runs"], 1e-2, DENSE_SNAPS, require_z2_zero=True)
    by_case = {}
    for r in dtc["runs"]:
        m = int(r["tag"].split("=")[1])
        by_case.setdefault((r["n"], r["topology"], r["seed"], r["t_a"]), {})[m] = r
    require(len(by_case) == 7, "dt_check case count")
    max_s1_48 = 0.0
    max_ez_48 = 0.0
    min_r14 = 1e9
    max_r14 = 0.0
    for ck, mp in sorted(by_case.items()):
        require(sorted(mp.keys()) == [1, 2, 4, 8], f"dt_check mults {ck}")
        r14 = mp[1]["max_norm_err"] / mp[4]["max_norm_err"]
        r48 = mp[4]["max_norm_err"] / mp[8]["max_norm_err"]
        require(950.0 <= r14 <= 1100.0, f"RK4 O(dt^5) ratio 1->4 out of band {r14:.2f} at {ck}")
        require(29.0 <= r48 <= 35.0, f"RK4 O(dt^5) ratio 4->8 out of band {r48:.2f} at {ck}")
        ds1_48 = abs(mp[4]["final_S1"] - mp[8]["final_S1"])
        dez_48 = abs(mp[4]["final_Ez"] - mp[8]["final_Ez"]) / ck[0]
        require(ds1_48 < 1e-5 and dez_48 < 1e-5, f"dt_mult=4 unconverged at {ck}: {ds1_48}, {dez_48}")
        max_s1_48 = max(max_s1_48, ds1_48)
        max_ez_48 = max(max_ez_48, dez_48)
        min_r14 = min(min_r14, r14)
        max_r14 = max(max_r14, r14)

    # 3. Check ablation (72 topo_ablation_n16 + 25 z2_broken_hz0.05)
    require(abl["mode"] == "ablation" and len(abl["runs"]) == 97, "ablation count")
    abl_sym = [r for r in abl["runs"] if r["tag"] == "topo_ablation_n16"]
    abl_z2b = [r for r in abl["runs"] if r["tag"] == "z2_broken_hz0.05"]
    require(len(abl_sym) == 72 and len(abl_z2b) == 25, "ablation split")
    check_runs(abl_sym, 1e-4, DENSE_SNAPS, require_z2_zero=True)
    check_runs(abl_z2b, 1e-4, DENSE_SNAPS, require_z2_broken=True)
    tor_fm = [r for r in abl_sym if r["topology"] == "2d_torus_fm" and r["t_a"] == 16.0][0]
    tor_sg1 = [r for r in abl_sym if r["topology"] == "2d_torus_sg" and r["seed"] == 1 and r["t_a"] == 16.0][0]
    require(tor_sg1["final_S1"] > 2.0 * tor_fm["final_S1"], "torus frustration amplification")

    # 4. Check exact_ref, smoke, pilot
    require(len(eref["runs"]) == 7, "exact_ref count")
    check_runs([r for r in eref["runs"] if r["h_z"] == 0.0], 1e-4, DENSE_SNAPS, require_z2_zero=True)
    check_runs([r for r in eref["runs"] if r["h_z"] != 0.0], 1e-4, DENSE_SNAPS, require_z2_broken=True)
    require(len(smoke["runs"]) == 16 and smoke["dt_mult"] == 2, "smoke count")
    check_runs(smoke["runs"], 1e-4, DENSE_SNAPS, require_z2_zero=True)
    require(len(pilot["runs"]) == 1 and pilot["dt_mult"] == 1, "pilot count")
    check_runs(pilot["runs"], 1e-4, ORIG_SNAPS, require_z2_zero=True)

    # 5. Pure-stdlib exact 2-qubit midpoint ODE and 8-qubit unitary Trotter-2 replays
    r2 = [r for r in eref["runs"] if r["tag"] == "ref_2q_fm"][0]
    s1_2, s2_2, ez_2, ex_2 = exact_2q_midpoint(2.0, steps=4000)
    d2 = max(abs(s1_2 - r2["final_S1"]), abs(s2_2 - r2["final_S2"]),
             abs(ez_2 - r2["final_Ez"]), abs(ex_2 - r2["final_Ex"]))
    require(d2 < 1e-6, f"2q exact ODE mismatch {d2}")

    r8_sym = [r for r in eref["runs"] if r["tag"] == "ref_8q_1d_fm"][0]
    r8_hz = [r for r in eref["runs"] if r["tag"] == "ref_8q_1d_fm_hz"][0]
    ez8, ex8, mz8 = exact_8q_trotter2(2.0, 0.0, steps=400)
    d8_sym = max(abs(ez8 - r8_sym["final_Ez"]), abs(ex8 - r8_sym["final_Ex"]), abs(mz8 - r8_sym["final_max_abs_mz"]))
    require(d8_sym < 1e-4, f"8q sym Trotter-2 mismatch {d8_sym}")
    ez8h, ex8h, mz8h = exact_8q_trotter2(2.0, 0.15, steps=400)
    d8_hz = max(abs(ez8h - r8_hz["final_Ez"]), abs(ex8h - r8_hz["final_Ex"]), abs(mz8h - r8_hz["final_max_abs_mz"]))
    require(d8_hz < 1e-4, f"8q hz=0.15 Trotter-2 mismatch {d8_hz}")

    # 6. Exact 1D gauge invariance (1d_chain_sg vs 1d_chain_fm) across all n, seeds, t_a
    max_gauge = 0.0
    for n, _, _, _ in PROD_GRID:
        fms = {r["t_a"]: r for r in prod["runs"] if r["n"] == n and r["topology"] == "1d_chain_fm"}
        for r in prod["runs"]:
            if r["n"] == n and r["topology"] == "1d_chain_sg":
                f = fms[r["t_a"]]
                for fld in ("final_S1", "final_S2", "final_Ez", "final_Ex", "res_energy_density"):
                    max_gauge = max(max_gauge, abs(r[fld] - f[fld]))
    r8_sg = [r for r in eref["runs"] if r["tag"] == "ref_8q_1d_sg"][0]
    for fld in ("final_S1", "final_S2", "final_Ez", "final_Ex"):
        max_gauge = max(max_gauge, abs(r8_sg[fld] - r8_sym[fld]))
    require(max_gauge < 1e-10, f"1D gauge invariance broken {max_gauge}")

    # 7. Threshold-hierarchy statistics on production 411 x 4 = 1644 points
    czz_ge_fid = sum(a >= b for r in prod["runs"] for a, b in zip(r["chi_czz_tail"], r["chi_fid"]))
    mx_le_fid = sum(a <= b for r in prod["runs"] for a, b in zip(r["chi_mx_tail"], r["chi_fid"]))
    eng_le_fid = sum(a <= b for r in prod["runs"] for a, b in zip(r["chi_eng_tail"], r["chi_fid"]))
    eng_fc_ne_tail = sum(a != b for r in prod["runs"] for a, b in zip(r["chi_eng"], r["chi_eng_tail"]))
    require(czz_ge_fid > 1500 and eng_le_fid == 1644 and eng_fc_ne_tail > 50, "hierarchy stats")

    if not quiet:
        pr = prod["runs"]
        print("CHECK 1/9 [PASS] Schema, finiteness, and exact grid counts: prod=411, dt_check=28, ablation=97 (72+25), exact_ref=7, smoke=16, pilot=1")
        print(f"CHECK 2/9 [PASS] Certified spectral bounds (prod 411): max_herm={max(r['max_hermitian_err'] for r in pr):.3e}, max_tr={max(r['max_trace_err'] for r in pr):.3e}, max_pur={max(r['max_purity_err'] for r in pr):.3e}, max_eig_res={max(r['eig_residual'] for r in pr):.3e}, max_orth={max(r['orthogonality_err'] for r in pr):.3e}, max_proj={max(r['max_projection_err'] for r in pr):.3e}, min_eval={min(r['min_raw_eval'] for r in pr):.3e}")
        print(f"CHECK 3/9 [PASS] RK4 norm guard & full-rank reconstruction (prod 411): max_norm_err={max(r['max_norm_err'] for r in pr):.4e} (<1e-4), max_full_rank_err={max(r['trunc_curve'][-1][k] for r in pr for k in ('infid','mz_err','mx_err','czz_err','edge_czz_err','e_err')):.3e}")
        print(f"CHECK 4/9 [PASS] dt_check O(dt^5) RK4 scaling (7 worst cases, mult=1,2,4,8): norm_ratio(1->4) in [{min_r14:.2f}, {max_r14:.2f}], max|S1(4)-S1(8)|={max_s1_48:.3e}, max|dEz(4)-dEz(8)|/n={max_ez_48:.3e}")
        print(f"CHECK 5/9 [PASS] Exact stdlib replays: 2q_midpoint_max_diff={d2:.3e}, 8q_trotter2_sym_diff={d8_sym:.3e}, 8q_trotter2_hz0.15_diff={d8_hz:.3e}")
        print(f"CHECK 6/9 [PASS] 1D gauge invariance (1d_chain_sg vs 1d_chain_fm): max_diff={max_gauge:.3e}")
        print(f"CHECK 7/9 [PASS] Z2 parity: prod_max|mz|={max(r['final_max_abs_mz'] for r in pr):.3e} (411/411 chi_mz=[1,1,1,1]); z2_broken_hz0.05 min|mz|={min(r['final_max_abs_mz'] for r in abl_z2b):.4f}, max|mz|={max(r['final_max_abs_mz'] for r in abl_z2b):.4f}")
        print(f"CHECK 8/9 [PASS] Graph invariants & n=16 ablation: all components=1, all RRG strictly regular, 2d_torus_sg(s=1,ta=16) S1={tor_sg1['final_S1']:.4f} vs 2d_torus_fm S1={tor_fm['final_S1']:.4f}")
        print(f"CHECK 9/9 [PASS] Threshold hierarchy (1644 pts): chi_czz_tail>=chi_fid={czz_ge_fid}/1644, chi_mx_tail<=chi_fid={mx_le_fid}/1644, chi_eng_tail<=chi_fid={eng_le_fid}/1644, chi_eng_first!=tail={eng_fc_ne_tail}/1644")
        print("VERDICT: PASS (9/9 checks)")


def tamper_test():
    def write_mut(dst, fname, mutator):
        obj = load_gz(SUB, fname)
        mutator(obj)
        with gzip.open(dst / fname, "wt", encoding="utf-8") as fh:
            json.dump(obj, fh)

    cases = [
        ("T1_entropy_shift", "results_v2.json.gz", lambda o: o["runs"][0].__setitem__("final_S1", o["runs"][0]["final_S1"] + 0.01)),
        ("T2_eig_residual", "results_v2.json.gz", lambda o: o["runs"][5].__setitem__("eig_residual", 1e-6)),
        ("T3_chi_czz_tail", "results_v2.json.gz", lambda o: o["runs"][10]["chi_czz_tail"].__setitem__(1, o["runs"][10]["chi_czz_tail"][1] * 2)),
        ("T4_chi_eng_first", "results_v2.json.gz", lambda o: o["runs"][12]["chi_eng"].__setitem__(3, 1 if o["runs"][12]["chi_eng"][3] != 1 else 2)),
        ("T5_norm_guard", "results_v2.json.gz", lambda o: o["runs"][20].__setitem__("max_norm_err", 5e-4)),
        ("T6_edge_gt_allpairs", "results_v2.json.gz", lambda o: o["runs"][30]["trunc_curve"][0].__setitem__("edge_czz_err", o["runs"][30]["trunc_curve"][0]["czz_err"] + 0.05)),
        ("T7_gauge_invariance", "results_v2.json.gz", lambda o: next(r for r in o["runs"] if r["topology"] == "1d_chain_sg").__setitem__("final_Ez", 0.0)),
        ("T8_dt_check_ratio", "dt_check.json.gz", lambda o: next(r for r in o["runs"] if r["tag"] == "dt_mult=4").__setitem__("max_norm_err", 1e-4)),
    ]
    caught = 0
    for label, fname, mut in cases:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for p in SUB.glob("*.json.gz"):
                shutil.copy2(p, tdp / p.name)
            write_mut(tdp, fname, mut)
            try:
                run_verify(tdp, quiet=True)
            except AssertionError as exc:
                caught += 1
                print(f"TAMPER [CAUGHT] {label}: {exc}")
            else:
                raise RuntimeError(f"TAMPER MISSED: {label}")
    print(f"TAMPER_SUMMARY: {caught}/{len(cases)} caught")
    require(caught == len(cases), "not all tampers caught")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--tamper-test":
        tamper_test()
    else:
        run_verify(SUB)
