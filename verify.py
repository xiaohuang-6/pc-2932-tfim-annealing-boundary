#!/usr/bin/env python3
"""Pure Python 3 stdlib verifier for PC-002932 (coherent TFIM quantum annealing)."""
import cmath
import gzip
import hashlib
import json
import math
import re
import shutil
import statistics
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
TAS16 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
QL_PAT = re.compile(r"^WARNING: QL iteration limit reached at l=([0-3])$")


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


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sign_test_p(k, n):
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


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


def check_manifest(sub_dir):
    mf = sub_dir / "MANIFEST.sha256"
    require(mf.is_file(), "missing MANIFEST.sha256")
    entries = {}
    for line in mf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split()
        entries[rel] = digest
    actual = sorted(
        str(p.relative_to(sub_dir))
        for p in sub_dir.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256"
    )
    require(sorted(entries.keys()) == actual, f"MANIFEST file list mismatch: {sorted(entries.keys())} vs {actual}")
    for rel, exp in entries.items():
        got = sha256_file(sub_dir / rel)
        require(got == exp, f"SHA-256 mismatch for {rel}: {got} != {exp}")
    return len(entries)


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
        co = math.cos(h * om)
        si = -1j * math.sin(h * om) / om
        nv0 = (co + si * a) * v0 + (si * b) * v1
        nv1 = (si * b) * v0 + (co - si * a) * v1
        v0, v1 = nv0, nv1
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


def count_nonmono(runs, field):
    return sum(
        any(r["trunc_curve"][i + 1][field] > r["trunc_curve"][i][field] + 1e-12 for i in range(len(r["trunc_curve"]) - 1))
        for r in runs
    )


def fwht(a):
    arr = list(a)
    size = len(arr)
    h = 1
    while h < size:
        step = h << 1
        for i in range(0, size, step):
            for j in range(i, i + h):
                x = arr[j]
                y = arr[j + h]
                arr[j] = x + y
                arr[j + h] = x - y
        h = step
    return arr


def orthonorm_err(mat_r, mat_i, rows, cols):
    max_err = 0.0
    for k in range(rows):
        bk = k * cols
        for l in range(k, rows):
            bl = l * cols
            sr = 0.0
            si = 0.0
            for x in range(cols):
                ar, ai = mat_r[bk + x], mat_i[bk + x]
                br, bi = mat_r[bl + x], mat_i[bl + x]
                sr += ar * br + ai * bi
                si += ar * bi - ai * br
            err = math.hypot(sr - (1.0 if k == l else 0.0), si)
            if err > max_err:
                max_err = err
    return max_err


def eval_schmidt_state(wit, w_r, w_i):
    n = wit["n"]
    chi = wit["chi_witness"]
    m = 1 << (n // 2)
    kB = 1 << (n - n // 2)
    dim = m * kB
    u_r, u_i = wit["U_re"], wit["U_im"]
    v_r, v_i = wit["V_re"], wit["V_im"]
    uw_r = [[u_r[k * m + a] * w_r[k] - u_i[k * m + a] * w_i[k] for a in range(m)] for k in range(chi)]
    uw_i = [[u_r[k * m + a] * w_i[k] + u_i[k * m + a] * w_r[k] for a in range(m)] for k in range(chi)]
    pr = [0.0] * dim
    pi = [0.0] * dim
    for k in range(chi):
        ur = uw_r[k]
        ui = uw_i[k]
        bv = k * kB
        for b in range(kB):
            vr = v_r[bv + b]
            vi = v_i[bv + b]
            off = b * m
            for a in range(m):
                pr[off + a] += ur[a] * vr - ui[a] * vi
                pi[off + a] += ur[a] * vi + ui[a] * vr
    probs = [pr[x] * pr[x] + pi[x] * pi[x] for x in range(dim)]
    n2 = sum(probs)
    wh = fwht(probs)
    mz = [wh[1 << i] / n2 for i in range(n)]
    ex_czz = wit["exact_czz"]
    max_czz = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            val = wh[(1 << i) | (1 << j)] / n2 - mz[i] * mz[j]
            err = abs(val - ex_czz[i * n + j])
            if err > max_czz:
                max_czz = err
    max_edge = 0.0
    ez = 0.0
    for u, v, j_val in wit["edges"]:
        corr = wh[(1 << u) | (1 << v)] / n2
        ez += j_val * corr
        err = abs(corr - mz[u] * mz[v] - ex_czz[u * n + v])
        if err > max_edge:
            max_edge = err
    max_mx = 0.0
    for i in range(n):
        bit = 1 << i
        step = bit << 1
        acc = 0.0
        for base in range(0, dim, step):
            for off in range(bit):
                x0 = base + off
                x1 = x0 + bit
                acc += pr[x0] * pr[x1] + pi[x0] * pi[x1]
        err = abs(2.0 * acc / n2 - wit["exact_mx"][i])
        if err > max_mx:
            max_mx = err
    max_mz = max(abs(mz[i] - wit["exact_mz"][i]) for i in range(n))
    e_err = abs(ez - wit["exact_Ez"]) / n
    sig = [math.sqrt(ev) for ev in wit["evals"]]
    wn2 = sum(a * a + b * b for a, b in zip(w_r, w_i))
    ov_r = sum(s * a for s, a in zip(sig, w_r))
    ov_i = sum(s * b for s, b in zip(sig, w_i))
    infid = max(0.0, 1.0 - (ov_r * ov_r + ov_i * ov_i) / wn2)
    return {
        "wn2": wn2, "n2": n2, "infid": infid,
        "czz": max_czz, "edge": max_edge, "mx": max_mx, "mz": max_mz, "e_err": e_err,
    }


def run_verify(sub_dir, quiet=False):
    n_manifest = check_manifest(sub_dir)
    arch = sub_dir / "audit_archive"

    prod = load_gz(sub_dir / "results_v2.json.gz")
    dtc = load_gz(sub_dir / "dt_check.json.gz")
    abl = load_gz(sub_dir / "ablation.json.gz")
    sabl = load_gz(sub_dir / "seed_ablation_n16.json.gz")
    eref = load_gz(sub_dir / "exact_ref.json.gz")
    smoke = load_gz(sub_dir / "smoke_v2.json.gz")
    pilot = load_gz(sub_dir / "pilot_v2.json.gz")
    orig = load_gz(arch / "results_orig.json.gz")
    v1 = load_gz(arch / "results_v1.json.gz")
    wit = load_gz(sub_dir / "reweight_witness.json.gz")

    for name, obj in [
        ("results_v2", prod), ("dt_check", dtc), ("ablation", abl),
        ("seed_ablation_n16", sabl), ("exact_ref", eref), ("smoke_v2", smoke),
        ("pilot_v2", pilot), ("results_orig", orig), ("results_v1", v1),
    ]:
        require(obj["problem_id"] == "PC-002932", f"problem_id {name}")
        require(finite_tree(obj), f"nonfinite {name}")
        require(len(obj["runs"]) == obj["total_runs"], f"total_runs mismatch {name}")
    require(wit["problem_id"] == "PC-002932" and finite_tree(wit), "reweight_witness header/finiteness")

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
    abl_idx = {(r["topology"], r["seed"], r["t_a"]): r for r in abl_sym}
    tor_fm16 = abl_idx[("2d_torus_fm", 0, 16.0)]
    tor_sg0_16 = abl_idx[("2d_torus_sg", 0, 16.0)]
    tor_sg1_16 = abl_idx[("2d_torus_sg", 1, 16.0)]
    r4_fm0_16 = abl_idx[("rrg4_fm", 0, 16.0)]
    r4_sg0_16 = abl_idx[("rrg4_sg", 0, 16.0)]
    r4_fm1_16 = abl_idx[("rrg4_fm", 1, 16.0)]
    r4_sg1_16 = abl_idx[("rrg4_sg", 1, 16.0)]
    r6_fm0_16 = abl_idx[("rrg6_fm", 0, 16.0)]
    r6_sg0_16 = abl_idx[("rrg6_sg", 0, 16.0)]
    require(tor_sg1_16["final_S1"] / tor_fm16["final_S1"] > 2.1, "torus s=1 ratio")
    require(tor_sg0_16["final_S1"] / tor_fm16["final_S1"] > 1.8, "torus s=0 ratio")
    require(r4_sg0_16["final_S1"] < r4_fm0_16["final_S1"], "rrg4 s=0 exception at t_a=16")
    require(r4_sg1_16["final_S1"] > r4_fm1_16["final_S1"], "rrg4 s=1 ratio at t_a=16")
    require(r6_sg0_16["final_S1"] > r6_fm0_16["final_S1"], "rrg6 s=0 ratio at t_a=16")

    # 4. Check expanded 16-seed n=16 paired FM/SG ablation (486 runs)
    require(sabl["mode"] == "seed_ablation" and sabl["dt_mult"] == 4 and len(sabl["runs"]) == 486, "seed_ablation count")
    check_runs(sabl["runs"], 1e-4, DENSE_SNAPS, require_z2_zero=True)
    sa_idx = {(r["topology"], r["seed"], r["t_a"]): r for r in sabl["runs"]}
    require(len(sa_idx) == 486, "seed_ablation duplicate keys")
    ov_keys = sorted(set(abl_idx) & set(sa_idx))
    require(len(ov_keys) == 60, f"expected 60 overlap runs, got {len(ov_keys)}")
    max_ov_diff = max(
        abs(abl_idx[k][fld] - sa_idx[k][fld])
        for k in ov_keys
        for fld in ("final_S1", "final_S2", "final_Ez", "final_Ex", "res_energy_density")
    )
    require(max_ov_diff < 1e-12, f"seed_ablation vs ablation overlap mismatch {max_ov_diff}")
    sa_summary = {}
    for fam in ("2d_torus", "rrg4", "rrg6"):
        for ta in TAS16:
            rats = []
            for s in range(16):
                fm_r = sa_idx[(f"{fam}_fm", 0 if fam == "2d_torus" else s, ta)]
                sg_r = sa_idx[(f"{fam}_sg", s, ta)]
                require(fm_r["cut_edges"] == sg_r["cut_edges"], f"cut_edges mismatch {fam} s={s} ta={ta}")
                rats.append(sg_r["final_S1"] / fm_r["final_S1"])
            n_gt = sum(x > 1.0 for x in rats)
            sa_summary[(fam, ta)] = (n_gt, sign_test_p(n_gt, 16), statistics.median(rats), min(rats), max(rats))
    require(sa_summary[("2d_torus", 16.0)][0] == 16, "torus 16/16 at t_a=16")
    require(sa_summary[("2d_torus", 0.5)][0] == 0, "torus 0/16 at t_a=0.5")
    require(sa_summary[("rrg4", 16.0)][0] == 15, "rrg4 15/16 at t_a=16")
    require(sa_summary[("rrg6", 16.0)][0] == 15, "rrg6 15/16 at t_a=16")

    # 5. Check exact_ref, smoke, pilot
    require(len(eref["runs"]) == 7, "exact_ref count")
    check_runs([r for r in eref["runs"] if r["h_z"] == 0.0], 1e-4, DENSE_SNAPS, require_z2_zero=True)
    check_runs([r for r in eref["runs"] if r["h_z"] != 0.0], 1e-4, DENSE_SNAPS, require_z2_broken=True)
    require(len(smoke["runs"]) == 16 and smoke["dt_mult"] == 2, "smoke count")
    check_runs(smoke["runs"], 1e-4, DENSE_SNAPS, require_z2_zero=True)
    require(len(pilot["runs"]) == 1 and pilot["dt_mult"] == 1, "pilot count")
    check_runs(pilot["runs"], 1e-4, ORIG_SNAPS, require_z2_zero=True)

    # 6. Pure-stdlib exact 2-qubit midpoint ODE and 8-qubit unitary Trotter-2 replays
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

    # 7. Exact 1D gauge invariance (1d_chain_sg vs 1d_chain_fm) across all n, seeds, t_a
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

    # 8. Production FM/SG pair counts (2d_grid + 3d_cubic) and threshold hierarchy (1644 pts)
    prod_frust_gt = 0
    prod_frust_tot = 0
    for n, tas, _, _ in PROD_GRID:
        for fam in ("2d_grid", "3d_cubic"):
            fms = {r["t_a"]: r for r in prod["runs"] if r["n"] == n and r["topology"] == f"{fam}_fm"}
            for r in prod["runs"]:
                if r["n"] == n and r["topology"] == f"{fam}_sg":
                    prod_frust_tot += 1
                    if r["final_S1"] > fms[r["t_a"]]["final_S1"] + 1e-10:
                        prod_frust_gt += 1
    require(prod_frust_tot == 138 and prod_frust_gt == 76, f"prod FM/SG counts {prod_frust_gt}/{prod_frust_tot}")

    czz_ge_fid = sum(a >= b for r in prod["runs"] for a, b in zip(r["chi_czz_tail"], r["chi_fid"]))
    edge_le_fid = sum(a <= b for r in prod["runs"] for a, b in zip(r["chi_edge_czz_tail"], r["chi_fid"]))
    mx_le_fid = sum(a <= b for r in prod["runs"] for a, b in zip(r["chi_mx_tail"], r["chi_fid"]))
    eng_le_fid = sum(a <= b for r in prod["runs"] for a, b in zip(r["chi_eng_tail"], r["chi_fid"]))
    eng_fc_ne_tail = sum(a != b for r in prod["runs"] for a, b in zip(r["chi_eng"], r["chi_eng_tail"]))
    mx_fc_ne_tail = sum(a != b for r in prod["runs"] for a, b in zip(r["chi_mx"], r["chi_mx_tail"]))
    require(czz_ge_fid == 1577 and edge_le_fid == 1535 and mx_le_fid == 1633 and eng_le_fid == 1644, "hierarchy stats")
    require(eng_fc_ne_tail == 70 and mx_fc_ne_tail == 3, "first-vs-tail mismatch counts")

    # 9. Archived before/after audit verification (orig vs v1 vs v2)
    with gzip.open(arch / "ql_warnings_orig.err.gz", "rt", encoding="utf-8") as fh:
        ql_lines = fh.read().splitlines()
    require(len(ql_lines) == 679, f"QL warning count {len(ql_lines)} != 679")
    ql_hist = {}
    for ln in ql_lines:
        m = QL_PAT.match(ln)
        require(m is not None, f"unexpected warning line: {ln}")
        lv = m.group(1)
        ql_hist[lv] = ql_hist.get(lv, 0) + 1
    with gzip.open(arch / "solve_orig.cpp.gz", "rt", encoding="utf-8") as fh:
        orig_src = fh.read()
    require(len(orig_src.splitlines()) == 960, "solve_orig line count")
    require("WARNING: QL iteration limit reached at l=" in orig_src, "solve_orig QL warning string")
    require("if (1.0 - cum[c] < 1e-10) break;" in orig_src, "solve_orig 1e-10 early exit")
    with gzip.open(arch / "solve_v1.cpp.gz", "rt", encoding="utf-8") as fh:
        v1_src = fh.read()
    require(len(v1_src.splitlines()) == 789 and "LAPACKE_zheevd" in v1_src, "solve_v1 check")

    def rkey(r):
        return (r["n"], r["topology"], r["seed"], r["t_a"])

    om = {rkey(r): r for r in orig["runs"]}
    v1m = {rkey(r): r for r in v1["runs"]}
    v2m = {rkey(r): r for r in prod["runs"]}
    require(len(om) == len(v1m) == len(v2m) == 411 and set(om) == set(v1m) == set(v2m), "audit archive keys")

    max_ds1_o1 = max(abs(om[k]["final_S1"] - v1m[k]["final_S1"]) for k in om)
    require(max_ds1_o1 < 5.0e-8, f"orig vs v1 |dS1|={max_ds1_o1}")
    masked = []
    for k in om:
        for a, b in zip(om[k]["trunc_curve"], v1m[k]["trunc_curve"]):
            if a["infid"] < 1e-10 and a["czz_err"] == 0.0 and b["czz_err"] > 0.0:
                masked.append((b["czz_err"], k, a["chi"]))
    masked.sort(reverse=True)
    require(len(masked) == 1461 and masked[0][1] == (20, "2d_grid_sg", 1, 1) and masked[0][2] == 128, "masked zero check")
    require(abs(masked[0][0] - 2.22668391099638e-7) < 1e-12, f"masked max {masked[0][0]}")

    v1_max_norm = max(r["max_norm_err"] for r in v1["runs"])
    v2_max_norm = max(r["max_norm_err"] for r in prod["runs"])
    require(v1_max_norm / v2_max_norm > 1009.0, "norm reduction ratio")
    max_ds1_12 = max(abs(v1m[k]["final_S1"] - v2m[k]["final_S1"]) for k in v1m)
    max_dez_12 = max(abs(v1m[k]["final_Ez"] - v2m[k]["final_Ez"]) / k[0] for k in v1m)
    max_dinf_12 = max(
        abs(a["infid"] - b["infid"])
        for k in v1m
        for a, b in zip(v1m[k]["trunc_curve"], v2m[k]["trunc_curve"])
    )
    require(abs(max_ds1_12 - 8.190202e-4) < 1e-6, "v1-v2 max |dS1|")
    require(abs(max_dez_12 - 5.140529e-4) < 1e-6, "v1-v2 max |dEz|/n")
    require(abs(max_dinf_12 - 2.410076e-4) < 1e-6, "v1-v2 max |d_infid|")

    kj = (18, "3d_cubic_sg", 0, 2.0)
    ej1 = {x["chi"]: x["e_err"] for x in v1m[kj]["trunc_curve"]}[2]
    ej2 = {x["chi"]: x["e_err"] for x in v2m[kj]["trunc_curve"]}[2]
    require(v1m[kj]["chi_eng"][3] == 2 and v2m[kj]["chi_eng"][3] == 96, "chi_eng 2->96 jump")
    require(ej1 < 1e-4 < ej2, "e_err(2) threshold crossing")

    kd = (16, "2d_grid_sg", 2, 0.5)
    cd1 = {x["chi"]: x for x in v1m[kd]["trunc_curve"]}[2]
    cd2 = {x["chi"]: x for x in v2m[kd]["trunc_curve"]}[2]
    d_dbl_czz = abs(cd1["czz_err"] - cd2["czz_err"])
    d_dbl_inf = abs(cd1["infid"] - cd2["infid"])
    require(abs(d_dbl_czz - 4.783330e-3) < 1e-6 and abs(d_dbl_inf - 1.055719e-6) < 1e-8, "doublet shift check")

    nonm_e = count_nonmono(prod["runs"], "e_err")
    nonm_czz = count_nonmono(prod["runs"], "czz_err")
    require(nonm_e == 115 and nonm_czz == 92, f"nonmono counts {nonm_e}, {nonm_czz}")
    v1_eng_ne = sum(
        r["chi_eng"][i] != min_chi_tail(r["trunc_curve"], eps, "e_err", 1 << (r["n"] // 2))
        for r in v1["runs"]
        for i, eps in enumerate(EPS_LIST)
    )
    require(v1_eng_ne == 71, f"v1 chi_eng!=tail {v1_eng_ne}")

    p_r = pilot["runs"][0]
    v1_p = v1m[rkey(p_r)]
    d_pilot = max(
        max(abs(p_r[f] - v1_p[f]) for f in ("final_S1", "final_S2", "final_Ez", "res_energy_density", "max_norm_err")),
        max(abs(a[f] - b[f]) for a, b in zip(p_r["trunc_curve"], v1_p["trunc_curve"]) for f in ("infid", "czz_err", "e_err")),
    )
    require(d_pilot < 1e-15, f"pilot vs v1 mismatch {d_pilot}")

    # 10. Rank-24 Schmidt re-weighting witness (observable thresholds are upper bounds, not lower bounds)
    kw = (16, "3d_cubic_fm", 0, 1.0)
    rw_ref = v2m[kw]
    require(wit["n"] == 16 and wit["topology"] == "3d_cubic_fm" and wit["seed"] == 0 and wit["t_a"] == 1.0, "witness case")
    require(wit["nsteps"] == rw_ref["nsteps"] and wit["chi_witness"] == 24 and rw_ref["chi_czz"][2] == 48, "witness rank/nsteps")
    require(len(wit["edges"]) == rw_ref["num_edges"] == 28, "witness edge count")
    require(all(j_val == -1.0 for _, _, j_val in wit["edges"]), "witness FM signs")
    require(sum((u < 8) != (v < 8) for u, v, _ in wit["edges"]) == rw_ref["cut_edges"] == 8, "witness cut_edges")
    evals_w = wit["evals"]
    require(len(evals_w) == 24 and all(ev > 0.0 for ev in evals_w), "witness evals")
    require(all(evals_w[i] >= evals_w[i + 1] for i in range(23)), "witness evals sorted")
    m_w = 1 << 8
    require(len(wit["U_re"]) == len(wit["U_im"]) == 24 * m_w, "witness U shape")
    require(len(wit["V_re"]) == len(wit["V_im"]) == 24 * m_w, "witness V shape")
    u_orth = orthonorm_err(wit["U_re"], wit["U_im"], 24, m_w)
    v_orth = orthonorm_err(wit["V_re"], wit["V_im"], 24, m_w)
    require(u_orth < 1e-11 and v_orth < 1e-10, f"witness orthonorm err U={u_orth} V={v_orth}")
    require(abs(wit["exact_Ez"] - rw_ref["final_Ez"]) < 1e-11, "witness exact_Ez mismatch")
    require(abs(wit["exact_Ex"] - rw_ref["final_Ex"]) < 1e-11, "witness exact_Ex mismatch")
    require(max(abs(x) for x in wit["exact_mz"]) < 1e-12, "witness exact_mz nonzero")
    tc24_ref = next(row for row in rw_ref["trunc_curve"] if row["chi"] == 24)
    sig_w = [math.sqrt(ev) for ev in evals_w]
    sn_w = math.sqrt(sum(evals_w))
    res_s24 = eval_schmidt_state(wit, [s / sn_w for s in sig_w], [0.0] * 24)
    require(abs(res_s24["infid"] - tc24_ref["infid"]) < 1e-11, "witness s24 infid mismatch")
    require(abs(res_s24["czz"] - tc24_ref["czz_err"]) < 1e-10, "witness s24 czz mismatch")
    require(abs(res_s24["edge"] - tc24_ref["edge_czz_err"]) < 1e-10, "witness s24 edge mismatch")
    require(abs(res_s24["mx"] - tc24_ref["mx_err"]) < 1e-10, "witness s24 mx mismatch")
    require(abs(res_s24["e_err"] - tc24_ref["e_err"]) < 1e-10, "witness s24 e_err mismatch")
    require(res_s24["czz"] > 1e-3, "expected Schmidt-24 czz_err > 1e-3")

    res_wczz = eval_schmidt_state(wit, wit["w_czz_re"], wit["w_czz_im"])
    require(abs(res_wczz["wn2"] - 1.0) < 1e-12 and abs(res_wczz["n2"] - 1.0) < 1e-10, "w_czz norm")
    require(res_wczz["czz"] < 1e-3, f"w_czz max_czz_err={res_wczz['czz']} >= 1e-3")
    require(res_wczz["infid"] > 1e-3, "expected w_czz infid > 1e-3")

    res_wall = eval_schmidt_state(wit, wit["w_all_re"], wit["w_all_im"])
    require(abs(res_wall["wn2"] - 1.0) < 1e-12 and abs(res_wall["n2"] - 1.0) < 1e-10, "w_all norm")
    require(max(res_wall["czz"], res_wall["edge"], res_wall["mx"], res_wall["mz"], res_wall["e_err"]) < 1e-3,
            f"w_all observable >= 1e-3: {res_wall}")
    require(res_wall["infid"] > 1e-3, "expected w_all infid > 1e-3")

    if not quiet:
        pr = prod["runs"]
        sr = sabl["runs"]
        print(f"CHECK 1/12 [PASS] Schema, finiteness, counts & MANIFEST ({n_manifest} SHA-256 entries): prod=411, dt_check=28, ablation=97 (72+25), seed_ablation=486, exact_ref=7, smoke=16, pilot=1, orig=411, v1=411, reweight_witness=1")
        print(f"CHECK 2/12 [PASS] Certified spectral bounds (prod 411): max_herm={max(r['max_hermitian_err'] for r in pr):.3e}, max_tr={max(r['max_trace_err'] for r in pr):.3e}, max_pur={max(r['max_purity_err'] for r in pr):.3e}, max_eig_res={max(r['eig_residual'] for r in pr):.3e}, max_orth={max(r['orthogonality_err'] for r in pr):.3e}, max_proj={max(r['max_projection_err'] for r in pr):.3e}, min_eval={min(r['min_raw_eval'] for r in pr):.3e}")
        print(f"CHECK 3/12 [PASS] RK4 norm guard & full-rank reconstruction (prod 411 + seed_abl 486): prod_max_norm={v2_max_norm:.4e}, sabl_max_norm={max(r['max_norm_err'] for r in sr):.4e} (<1e-4), max_full_rank_err={max(r['trunc_curve'][-1][k] for r in pr+sr for k in ('infid','mz_err','mx_err','czz_err','edge_czz_err','e_err')):.3e}")
        print(f"CHECK 4/12 [PASS] dt_check O(dt^5) RK4 scaling (7 worst cases, mult=1,2,4,8): norm_ratio(1->4) in [{min_r14:.2f}, {max_r14:.2f}], max|S1(4)-S1(8)|={max_s1_48:.3e}, max|dEz(4)-dEz(8)|/n={max_ez_48:.3e}")
        print(f"CHECK 5/12 [PASS] Exact stdlib replays: 2q_midpoint_max_diff={d2:.3e}, 8q_trotter2_sym_diff={d8_sym:.3e}, 8q_trotter2_hz0.15_diff={d8_hz:.3e}")
        print(f"CHECK 6/12 [PASS] 1D gauge invariance (1d_chain_sg vs 1d_chain_fm): max_diff={max_gauge:.3e}")
        print(f"CHECK 7/12 [PASS] Z2 parity: prod+sabl max|mz|={max(r['final_max_abs_mz'] for r in pr+sr):.3e} (897/897 chi_mz=[1,1,1,1]); z2_broken_hz0.05 min|mz|={min(r['final_max_abs_mz'] for r in abl_z2b):.4f}, max|mz|={max(r['final_max_abs_mz'] for r in abl_z2b):.4f}")
        print(f"CHECK 8/12 [PASS] Graph invariants & ablation FM/SG pairs: torus_s0={tor_sg0_16['final_S1']/tor_fm16['final_S1']:.4f}x, torus_s1={tor_sg1_16['final_S1']/tor_fm16['final_S1']:.4f}x, rrg4_s0={r4_sg0_16['final_S1']/r4_fm0_16['final_S1']:.4f}x, rrg4_s1={r4_sg1_16['final_S1']/r4_fm1_16['final_S1']:.4f}x, rrg6_s0={r6_sg0_16['final_S1']/r6_fm0_16['final_S1']:.4f}x; prod 2d/3d SG>FM={prod_frust_gt}/{prod_frust_tot}")
        print(f"CHECK 9/12 [PASS] Threshold hierarchy (1644 pts): chi_czz_tail>=chi_fid={czz_ge_fid}/1644, chi_edge_czz_tail<=chi_fid={edge_le_fid}/1644, chi_mx_tail<=chi_fid={mx_le_fid}/1644, chi_eng_tail<=chi_fid={eng_le_fid}/1644, chi_eng_first!=tail={eng_fc_ne_tail}/1644 (nonmono e={nonm_e}/411, czz={nonm_czz}/411)")
        print(f"CHECK 10/12 [PASS] 16-seed n=16 paired ablation (486 runs, 60/60 overlap max_diff={max_ov_diff:.3e}): t_a=16 SG>FM torus={sa_summary[('2d_torus',16.0)][0]}/16 (med={sa_summary[('2d_torus',16.0)][2]:.4f}x, [{sa_summary[('2d_torus',16.0)][3]:.4f},{sa_summary[('2d_torus',16.0)][4]:.4f}]), rrg4={sa_summary[('rrg4',16.0)][0]}/16 (med={sa_summary[('rrg4',16.0)][2]:.4f}x, [{sa_summary[('rrg4',16.0)][3]:.4f},{sa_summary[('rrg4',16.0)][4]:.4f}]), rrg6={sa_summary[('rrg6',16.0)][0]}/16 (med={sa_summary[('rrg6',16.0)][2]:.4f}x, [{sa_summary[('rrg6',16.0)][3]:.4f},{sa_summary[('rrg6',16.0)][4]:.4f}])")
        print(f"CHECK 11/12 [PASS] Archived audit (orig->v1->v2): ql_warnings={len(ql_lines)} (l0={ql_hist['0']},l1={ql_hist['1']},l2={ql_hist['2']},l3={ql_hist['3']}), masked_zero_czz={len(masked)} (max={masked[0][0]:.3e}), orig_vs_v1|dS1|={max_ds1_o1:.3e}, v1_vs_v2 norm={v1_max_norm/v2_max_norm:.1f}x |dS1|={max_ds1_12:.3e} |dEz|/n={max_dez_12:.3e} |d_inf|={max_dinf_12:.3e}, jump_chi_eng=2->96 (v1_ne={v1_eng_ne}/1644), doublet_dczz={d_dbl_czz:.3e}, pilot_diff={d_pilot:.3e}")
        print(f"CHECK 12/12 [PASS] Rank-24 re-weighting witness (3d_cubic_fm, n=16, t_a=1, eps=1e-3, chi_czz=48): orth=({u_orth:.2e},{v_orth:.2e}), s24_czz={res_s24['czz']:.3e}, w_czz=(czz={res_wczz['czz']:.3e}, edge={res_wczz['edge']:.3e}, e_err={res_wczz['e_err']:.3e}, inf={res_wczz['infid']:.3e}), w_all=(czz={res_wall['czz']:.3e}, edge={res_wall['edge']:.3e}, mx={res_wall['mx']:.3e}, e_err={res_wall['e_err']:.3e}, mz={res_wall['mz']:.2e}, inf={res_wall['infid']:.3e})")
        print("VERDICT: PASS (12/12 checks)")


def refresh_manifest(sub_dir):
    entries = []
    for p in sorted(sub_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            entries.append(f"{sha256_file(p)}  {p.relative_to(sub_dir)}")
    (sub_dir / "MANIFEST.sha256").write_text("\n".join(entries) + "\n", encoding="utf-8")


def tamper_test():
    def copy_sub(dst):
        shutil.copytree(SUB, dst, dirs_exist_ok=True)

    def write_mut_gz(dst, rel, mutator, update_mf=True):
        p = dst / rel
        obj = load_gz(p)
        mutator(obj)
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            json.dump(obj, fh)
        if update_mf:
            refresh_manifest(dst)

    def drop_ql_line(dst):
        p = dst / "audit_archive/ql_warnings_orig.err.gz"
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(lines[:-1]) + "\n")
        refresh_manifest(dst)

    def corrupt_manifest(dst):
        p = dst / "MANIFEST.sha256"
        txt = p.read_text(encoding="utf-8")
        p.write_text(("0" if txt[0] != "0" else "1") + txt[1:], encoding="utf-8")

    def shift_witness_weights(o):
        ev = o["evals"]
        sn = math.sqrt(sum(ev))
        o["w_czz_re"] = [math.sqrt(x) / sn for x in ev]
        o["w_czz_im"] = [0.0] * len(ev)

    cases = [
        ("T1_entropy_shift", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: o["runs"][0].__setitem__("final_S1", o["runs"][0]["final_S1"] + 0.01))),
        ("T2_eig_residual", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: o["runs"][5].__setitem__("eig_residual", 1e-6))),
        ("T3_chi_czz_tail", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: o["runs"][10]["chi_czz_tail"].__setitem__(1, o["runs"][10]["chi_czz_tail"][1] * 2))),
        ("T4_chi_eng_first", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: o["runs"][12]["chi_eng"].__setitem__(3, 1 if o["runs"][12]["chi_eng"][3] != 1 else 2))),
        ("T5_norm_guard", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: o["runs"][20].__setitem__("max_norm_err", 5e-4))),
        ("T6_edge_gt_allpairs", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: o["runs"][30]["trunc_curve"][0].__setitem__("edge_czz_err", o["runs"][30]["trunc_curve"][0]["czz_err"] + 0.05))),
        ("T7_gauge_invariance", lambda d: write_mut_gz(d, "results_v2.json.gz", lambda o: next(r for r in o["runs"] if r["topology"] == "1d_chain_sg").__setitem__("final_Ez", 0.0))),
        ("T8_dt_check_ratio", lambda d: write_mut_gz(d, "dt_check.json.gz", lambda o: next(r for r in o["runs"] if r["tag"] == "dt_mult=4").__setitem__("max_norm_err", 1e-4))),
        ("T9_seed_abl_overlap", lambda d: write_mut_gz(d, "seed_ablation_n16.json.gz", lambda o: next(r for r in o["runs"] if r["topology"] == "2d_torus_sg" and r["seed"] == 0 and r["t_a"] == 16.0).__setitem__("final_S1", 2.0))),
        ("T10_seed_abl_cut_pair", lambda d: write_mut_gz(d, "seed_ablation_n16.json.gz", lambda o: next(r for r in o["runs"] if r["topology"] == "rrg4_sg" and r["seed"] == 3 and r["t_a"] == 16.0).__setitem__("cut_edges", 99))),
        ("T11_ql_warning_count", drop_ql_line),
        ("T12_orig_masked_zero", lambda d: write_mut_gz(d, "audit_archive/results_orig.json.gz", lambda o: next(x for x in next(r for r in o["runs"] if r["n"] == 20 and r["topology"] == "2d_grid_sg" and r["seed"] == 1 and r["t_a"] == 1)["trunc_curve"] if x["chi"] == 128).__setitem__("czz_err", 2.22668391099638e-7))),
        ("T13_manifest_sha256", corrupt_manifest),
        ("T14_reweight_orthonorm", lambda d: write_mut_gz(d, "reweight_witness.json.gz", lambda o: o["U_re"].__setitem__(0, o["U_re"][0] + 0.01))),
        ("T15_reweight_czz_fail", lambda d: write_mut_gz(d, "reweight_witness.json.gz", shift_witness_weights)),
    ]
    caught = 0
    for label, apply_mut in cases:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            copy_sub(tdp)
            apply_mut(tdp)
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
