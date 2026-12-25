# PC-002932: Audit, Time-Step Refinement, and Controlled Ablations of Coherent TFIM Quantum Annealing

**Claim:** `partial result` — audited, repaired, and 4x time-step-refined exact statevector study of the half-chain Schmidt-rank truncation boundary for coherent transverse-field Ising model (TFIM) quantum annealing on `n = 16, 18, 20` qubits across 1D chains, 2D open grids and tori, 3D rectangular-prism clusters, and non-planar random regular graphs (`z = 3, 4, 6`), plus an explicit Z2-symmetry-breaking longitudinal-field ablation. This dataset provides exact finite-size single-cut reference curves; it does not prove a general asymptotic polynomial-time classical simulability boundary across arbitrary spatial dimensions, tensor-network ansatze (looped PEPS/BP, NQS/t-VMC), or thermodynamic system sizes.

## Model and Schedule

For a graph `G = (V, E)` on `n` qubits with couplings `J_ij in {-1, +1}` (BFS-reordered from a pseudo-peripheral vertex to reduce half-chain cut width) and optional longitudinal field `h_z`:

```text
H(s) = -(1 - s) sum_{i=0}^{n-1} X_i + s (sum_{(i,j) in E} J_ij Z_i Z_j - h_z sum_{i=0}^{n-1} Z_i),
s(t) = t / t_a,   |psi(0)> = |+>^{otimes n}.
```

At `h_z = 0`, global spin-flip parity `X^{otimes n}` commutes with `H(s)` and fixes `|psi(0)>`, so evolution uses exact half-dimension symmetry reduction (`dim/2 = 2^{n-1}`) and reconstructs the upper half by bitwise complement at each snapshot; when `h_z != 0`, full `2^n`-amplitude evolution is used. Reduced density matrices `rho_A = Psi Psi^dagger / ||psi||^2` across the half-chain cut (`A = [0..n/2-1]`, `B = [n/2..n-1]`) are formed via sequential LP64 MKL `cblas_zgemm` and diagonalized via `LAPACKE_zheevd` with full eigenpair residual and orthogonality certification. Every candidate Schmidt rank `chi in {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024}` (capped at `2^{n/2}`) is explicitly projected via `cblas_zgemm`, and observables (`<Z_i>`, `<X_i>`, all-pairs connected `C_{ij}^{zz}`, graph-edge `C_{uv}^{zz}`, and `<H_z>/n`) are evaluated via Walsh-Hadamard transform plus direct `<X_i>` sums.

## Forensic Audit: Defects Found and Fixed

1. **Unreliable hand-coded eigensolver and silent zeroing (original archive):** The original hand-coded Householder + implicit-shift QL routine logged 679 `QL iteration limit reached` warnings in stderr without failing, and an early-exit shortcut wrote literal `0.0` for uncomputed high-rank observable errors once `infid < 1e-10` (e.g., hiding `2.23e-7` in `czz_err` at `n=20, 2d_grid_sg, seed=1, t_a=1, chi=128`). Replaced with MKL `LAPACKE_zheevd`, full-matrix Hermiticity/trace/purity/PSD/residual/orthogonality gates, and explicit projection at every rank including full rank.
2. **RK4 time-step under-resolution at `eps = 1e-4` (v1 vs v2):** Even with `zheevd`, the original nominal steps (`dt = 0.012` at `n=16`, `dt = 0.01` at `n=18, 20`) reached raw norm drift `max_norm_err = 7.45e-3` (`n=16, 3d_cubic_fm, t_a=32`). Comparing `dt_mult = 1` vs `dt_mult = 4` across all 411 production trajectories showed errors exceeding `eps = 1e-4` by up to an order of magnitude: `|dS1| <= 8.19e-4` (`n=18, 3d_cubic_fm, t_a=12`), `|dEz|/n <= 5.14e-4` (`n=20, 3d_cubic_fm, t_a=16`), and `|d_infid| <= 2.41e-4`. Refining `dt` by `4x` (`dt_mult = 4`, tightened hard guard `max_norm_err < 1e-4`) reduced `max_norm_err` by `1,010x` to `7.38e-6`.
3. **Trivial `chi_mz` under exact Z2 symmetry:** Because `<Z_i> = 0` identically for `h_z = 0`, `chi_mz == [1, 1, 1, 1]` on all 411/411 symmetric runs (`final_max_abs_mz = 0.0` in v2). Added nontrivial transverse local magnetization error (`mx_err`, `chi_mx`, `chi_mx_tail`), graph-bond correlation error (`edge_czz_err`, `chi_edge_czz`, `chi_edge_czz_tail`), and a 25-run `h_z = 0.05` symmetry-breaking ablation where `max|mz|` reaches `0.4296`.
4. **Non-monotonic first-crossing `chi_*` thresholds:** Across 411 runs, `e_err(chi)` is non-monotonic in 115/411 runs and `czz_err(chi)` in 92/411. First-crossing `chi_eng` disagrees with the monotone tail-supremum `min{chi : for all chi' >= chi, err(chi') <= eps}` on `70/1,644` threshold points (and `chi_mx` on `3/1,644`). For example, on `n=18, 3d_cubic_sg, seed=0, t_a=2`, `e_err(2)` shifted from `9.58e-5` (v1) to `1.01e-4` (v2), jumping first-crossing `chi_eng(1e-4)` from `2` to `96` (`48x`), whereas `chi_eng_tail = [2, 32, 48, 96]`. Both first-crossing and tail-supremum vectors are now emitted.
5. **Unchecked connectivity in `make_rrg`:** The configuration-model generator did not verify connectivity despite its comment. An explicit BFS connectivity check (`components == 1`) and regularity assertion (`deg_min == deg_max == k`) were added; all 18 production `rrg3`/`rrg4` instances (`n=16, 18, 20`) pass `components == 1` identically.
6. **Geometry and gauge-invariance transparency:** `1d_chain_sg` is a tree (zero frustration, gauge-equivalent to `1d_chain_fm`; verified to `max diff = 5.20e-12` across all `n`, seeds, and `t_a`). The `3d_cubic` clusters are open rectangular prisms (`2x2x4`, `2x3x3`, `2x2x5`, `avg_degree = 3.50, 3.67, 3.60`), not bulk degree-6 3D cubic lattices, and `2d_grid` is `4x4`, `3x6`, `4x5` (`avg_degree = 3.00, 3.00, 3.10`). Exact `geometry`, `cut_edges`, `ground_degeneracy`, and ground-state frustration fraction `frustration_frac = (|E| + E0) / (2|E|)` are recorded for every run.
7. **Denser entropy sampling:** Snapshot fractions expanded from 6 to 11 (`{0.10, 0.25, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.85, 0.92, 1.00}`), strictly containing the original 6.

Note on near-degenerate Schmidt doublets: on `n=16, 2d_grid_sg, seed=2, t_a=0.5`, `czz_err(chi=2)` changed by `4.78e-3` (`0.08139 -> 0.08617`) between v1 and v2 while `infid(chi=2)` shifted by only `1.06e-6`. Direct spectral inspection confirms near-degenerate doublets at `lam[2] = 0.112075122684`, `lam[3] = 0.112075066727` (gap `5.60e-8`) and `lam[4] = 0.019276398018`, `lam[5] = 0.019276386809` (gap `1.12e-8`), so truncating at `chi=2` or `chi=4` splits a doublet and induces basis-dependent two-spin correlation errors.

## Key Verified Results

### Spectral Certification and Time-Step Convergence (`results_v2.json.gz`, `dt_check.json.gz`)

- **411 production trajectories (`dt_mult = 4`):** `max_norm_err = 7.3759e-6` (`< 1e-4`), `max_hermitian_err = 1.110e-16`, `max_trace_err = 1.177e-14`, `max_purity_err = 9.540e-13`, `max_eig_residual = 5.034e-15`, `max_orthogonality_err = 1.066e-13`, `max_projection_err = 7.994e-15`, `min_raw_eval = -1.600e-15`, `max_full_rank_err = 3.997e-15`, `final_max_abs_mz = 0.0`.
- **7 worst-case convergence trajectories (`dt_mult in {1, 2, 4, 8}`, 28 runs):**

| Case `(n, topology, seed, t_a)` | `norm_err` (`m=1`) | `norm_err` (`m=4`) | `norm_err` (`m=8`) | `r(1/4)` | `r(4/8)` | `|dS1(4-8)|` | `|dEz(4-8)|/n` | `max|dCzzErr(4-8)|` |
|---|---|---|---|---|---|---|---|---|
| `(16, 2d_grid_fm, 0, 32)` | `3.23e-3` | `3.18e-6` | `9.95e-8` | `1015.1` | `32.0` | `1.22e-7` | `5.57e-8` | `4.15e-8` |
| `(16, 3d_cubic_fm, 0, 32)` | `7.45e-3` | `7.38e-6` | `2.31e-7` | `1009.9` | `32.0` | `3.12e-7` | `2.08e-7` | `1.05e-7` |
| `(16, rrg4_sg, 0, 32)` | `2.28e-3` | `2.24e-6` | `6.99e-8` | `1016.8` | `32.0` | `1.78e-8` | `1.88e-8` | `1.77e-8` |
| `(18, 3d_cubic_fm, 0, 24)` | `5.44e-3` | `5.38e-6` | `1.68e-7` | `1011.3` | `32.0` | `4.08e-7` | `2.62e-7` | `5.75e-8` |
| `(20, 3d_cubic_fm, 0, 16)` | `4.78e-3` | `4.74e-6` | `1.48e-7` | `1010.0` | `32.0` | `1.57e-7` | `5.22e-7` | `2.00e-7` |
| `(20, rrg4_sg, 1, 2)` | `4.68e-5` | `4.58e-8` | `1.43e-9` | `1020.0` | `32.0` | `6.22e-8` | `2.98e-8` | `6.34e-8` |
| `(20, rrg4_sg, 1, 16)` | `9.42e-4` | `9.25e-7` | `2.89e-8` | `1018.6` | `32.0` | `3.22e-7` | `1.16e-8` | `1.31e-7` |

Every ratio `r(1/4)` matches asymptotic RK4 `4^5 = 1024`, every `r(4/8)` equals `2^5 = 32.0`, and `dt_mult = 4` achieves `<= 5.22e-7` error (`~190x` below `eps = 1e-4`).

### Peak Entanglement and Bond-Dimension Summary (`results_v2.json.gz`)

| `n` (`S_max`) | Topology | BFS `cut_edges` | `frustration_frac` | Peak `S_1` (`S_1/S_max`, `t_a`) | Max `chi` at `eps=1e-2` (`fid / mx_t / edge_czz_t / czz_t`) | Max `chi_czz_t(1e-4)` |
|---|---|---|---|---|---|---|
| 16 (5.545) | `1d_chain_fm/sg` | 1 | 0 | 0.7536 (0.136, 32) | 4 / 2 / 2 / 4 | 16 |
| 16 (5.545) | `2d_grid_fm` | 6 | 0 | 2.4066 (0.434, 2) | 16 / 16 / 16 / 24 | 64 |
| 16 (5.545) | `2d_grid_sg` | 6 | 0.042-0.167 | 2.4030 (0.433, 2) | 16 / 16 / 16 / 24 | 64 |
| 16 (5.545) | `3d_cubic_fm` | 8 | 0 | 2.4240 (0.437, 2) | 16 / 12 / 16 / 24 | 96 |
| 16 (5.545) | `3d_cubic_sg` | 8 | 0.143-0.179 | 2.3922 (0.431, 2) | 16 / 12 / 16 / 24 | 64 |
| 16 (5.545) | `rrg3_sg` | 4-8 | 0.083-0.167 | 2.8849 (0.520, 2) | 32 / 24 / 32 / 48 | 128 |
| 16 (5.545) | `rrg4_sg` | 6-12 | 0.156-0.219 | 3.3225 (0.599, 2) | 64 / 48 / 48 / 64 | 192 |
| 18 (6.238) | `1d_chain_fm/sg` | 1 | 0 | 0.7402 (0.119, 16) | 4 / 2 / 2 / 4 | 16 |
| 18 (6.238) | `2d_grid_fm` | 5 | 0 | 1.8986 (0.304, 2) | 12 / 8 / 8 / 12 | 48 |
| 18 (6.238) | `2d_grid_sg` | 5 | 0.111-0.148 | 1.8802 (0.301, 2) | 8 / 8 / 8 / 16 | 48 |
| 18 (6.238) | `3d_cubic_fm` | 11 | 0 | 3.1896 (0.511, 2) | 48 / 24 / 32 / 48 | 192 |
| 18 (6.238) | `3d_cubic_sg` | 11 | 0.152 | 3.1565 (0.506, 2) | 32 / 24 / 32 / 48 | 192 |
| 18 (6.238) | `rrg3_sg` | 3-7 | 0.111-0.148 | 3.2665 (0.524, 2) | 48 / 32 / 32 / 48 | 192 |
| 18 (6.238) | `rrg4_sg` | 10-12 | 0.194-0.250 | 3.6921 (0.592, 2) | 64 / 48 / 64 / 96 | 256 |
| 20 (6.931) | `1d_chain_fm/sg` | 1 | 0 | 0.7402 (0.107, 16) | 4 / 2 / 2 / 4 | 24 |
| 20 (6.931) | `2d_grid_fm` | 7 | 0 | 2.5435 (0.367, 2) | 24 / 16 / 16 / 24 | 128 |
| 20 (6.931) | `2d_grid_sg` | 7 | 0.097-0.194 | 2.5104 (0.362, 2) | 24 / 16 / 16 / 24 | 96 |
| 20 (6.931) | `3d_cubic_fm` | 6 | 0 | 2.2604 (0.326, 2) | 16 / 12 / 16 / 24 | 96 |
| 20 (6.931) | `3d_cubic_sg` | 6 | 0.083-0.111 | 2.2800 (0.329, 2) | 16 / 12 / 16 / 24 | 96 |
| 20 (6.931) | `rrg3_sg` | 10 | 0.067-0.133 | 3.7864 (0.546, 2) | 64 / 48 / 64 / 96 | 384 |
| 20 (6.931) | `rrg4_sg` | 12-18 | 0.125-0.200 | 4.5034 (0.650, 2) | 192 / 128 / 128 / 192 | 512 |

Two structural effects stand out:

- **Finite-size `cut_edges` dominance:** `2d_grid` dips at `n=18` (`3x6`, `cut=5`, `S_1=1.899`) below `n=16` (`4x4`, `cut=6`, `S_1=2.407`), while `3d_cubic` peaks at `n=18` (`2x3x3`, `cut=11`, `S_1=3.190`) above `n=20` (`2x2x5`, `cut=6`, `S_1=2.260`). In contrast, `1d_chain` remains area-law (`S_1 <= 0.754`) while `rrg3_sg` and `rrg4_sg` grow steadily in `S_1/S_max`.
- **Observable threshold hierarchy (`411 x 4 = 1,644` points):** `chi_czz_tail >= chi_fid` on `1,577/1,644` (`95.9%`; strictly `>` on `688`, up to `4x` larger at `(20, 3d_cubic_sg, 1, 1, eps=1e-4): 64 vs 16`), `chi_edge_czz_tail <= chi_fid` on `1,535/1,644` (`93.4%`), `chi_mx_tail <= chi_fid` on `1,633/1,644` (`99.3%`), and `chi_eng_tail <= chi_fid` on `1,644/1,644` (`100%`).

### Controlled `n = 16` Ablations (`ablation.json.gz`, 97 runs)

- **Coordination, planarity, and frustration at fixed `n = 16` (`72` runs, `h_z = 0`):** The 4x4 torus `2d_torus_fm` (isomorphic to the 4D hypercube `Q_4`, `z=4`, `cut=12`, `ffr=0`) yields `S_1 = 3.3839` at `t_a = 2`, falling to `1.0274` at `t_a = 16`. Adding frustration on the identical torus (`2d_torus_sg`, `seed=1`, `deg0=20`, `ffr=0.219`) leaves the short-time peak nearly unchanged (`3.3853` at `t_a=2`) but keeps `S_1 = 2.2312` at `t_a=16` (`+117%`, `2.17x` higher, delaying adiabaticity). Similarly, pairing FM and SG couplings on the exact same `rrg4` graphs (`seed=1`, `cut=10`, `ffr=0` vs `0.219`) increases `S_1(t_a=8)` from `1.5600` to `2.0468` and `S_1(t_a=16)` from `0.9878` to `1.1630`. Raising connectivity to `rrg6_sg` (`seed=1`, `z=6`, `cut=22`, `ffr=0.229`) drives `S_1(t_a=1) = 4.1049` (`74.0%` of `S_max`) and `chi_czz_tail(1e-2) = 128` (half the maximal Schmidt rank `256`).
- **Explicit Z2 symmetry breaking (`25` runs, `h_z = 0.05`):** Longitudinal magnetization becomes strongly nonzero (`max|mz| in [0.0065, 0.4296]`) and `chi_mz_tail` becomes nontrivial (e.g., `2d_grid_fm, t_a=2`: `chi_mz_tail=[2,8,16,16]`, `chi_mx_tail=[8,16,16,48]`, `chi_czz_tail=[12,24,48,64]`; `rrg4_sg, t_a=1`: `chi_fid=[24,32,32,64]`, `chi_czz_tail=[12,48,96,128]`).

### Independent Verification Against Exact Small-System Propagators

- Exact 2-qubit Z2-even midpoint ODE (`M = 4000`, pure Python stdlib): `max diff = 6.183e-8` across `S_1, S_2, E_z, E_x`.
- Exact 8-qubit unitary 2nd-order Suzuki-Trotter (`M = 400`, pure Python stdlib): `max diff = 1.205e-5` (`h_z = 0`) and `1.107e-5` (`h_z = 0.15`); tighter `M = 1600` NumPy cross-check gave `|dS1| <= 3.74e-8`, `|dEz| <= 7.52e-7`, `|dEx| <= 1.80e-7`.
- Finite-size adiabaticity check: FM graphs (`deg0 = 2`) approach `S_1 -> ln 2 = 0.69315` at the largest `t_a` (`n=16, 2d_grid_fm, t_a=32: S_1=0.73986, e_res=0.02429`; `n=18, 1d_chain_fm, t_a=24: S_1=0.69246`).

## Limitations

- Single-cut optimal Schmidt projections bound any MPS bond dimension across the central cut, but do **not** measure time-evolution error accumulation of TEBD/TDVP nor the cost of looped 2D/3D PEPS/belief-propagation or t-VMC/NQS ansatze.
- Finite sizes `n <= 20` show non-monotonic `S_1(t_a)` peaking near `t_a ~ 1-2` before decaying toward `ln(deg0)` in the finite-size adiabatic limit, unlike thermodynamic Kibble-Zurek growth where `xi(t_a)` grows with `t_a`.
- `3d_cubic` clusters are quasi-1D open prisms with `avg_degree <= 3.67`, not bulk 3D degree-6 lattices.
- Disorder sample sizes are small (4/3/2 SG seeds at `n=16/18/20`); `1d_chain_sg` is unfrustrated and gauge-equivalent to `1d_chain_fm`.

## Reproducibility and Verification

```text
submission/
  solve_v2.cpp.gz      # C++17/OpenMP/MKL solver (results_v2, dt_check, exact_ref, smoke_v2, pilot_v2)
  solve_v2_abl.cpp.gz  # 1-line diff (attempt < 100000 for deg >= 5) used for ablation.json.gz
  build.sh             # g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror + sequential LP64 MKL
  results_v2.json.gz   # 411 production trajectories (dt_mult=4, 11 snapshots, full truncation curves)
  dt_check.json.gz     # 28 convergence trajectories (7 cases x mult in {1,2,4,8})
  ablation.json.gz     # 97 n=16 runs (72 topology/frustration + 25 Z2-broken h_z=0.05)
  exact_ref.json.gz    # 7 exact small-system references (n=2,8,10)
  smoke_v2.json.gz     # 16 smoke trajectories (n=10, dt_mult=2)
  pilot_v2.json.gz     # 1 compatibility pilot (n=16 1d_chain_fm t_a=0.5, dt_mult=1)
verify.py              # Pure Python 3 stdlib verifier (9 check groups + 8 --tamper-test mutations)
verify.sh              # Runs PYTHONDONTWRITEBYTECODE=1 python3 verify.py
check_output.txt       # Deterministic output of verify.sh (byte-identical x2)
log.md                 # Audit chronology
```

Run:

```bash
bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 verify.py --tamper-test
```

## References

All arXiv preprints and DOIs verified via the arXiv API and Crossref REST API:

- G. Vidal, *Phys. Rev. Lett.* 91, 147902 (2003), https://arxiv.org/abs/quant-ph/0301063, https://doi.org/10.1103/PhysRevLett.91.147902
- J. Dziarmaga, *Phys. Rev. Lett.* 95, 245701 (2005), https://arxiv.org/abs/cond-mat/0509490, https://doi.org/10.1103/PhysRevLett.95.245701
- U. Schollwöck, *Ann. Phys.* 326, 96 (2011), https://arxiv.org/abs/1008.3477, https://doi.org/10.1016/j.aop.2010.09.012
- J. Tindall and M. T. Fishman, *SciPost Phys.* 15, 222 (2023), https://arxiv.org/abs/2306.17837, https://doi.org/10.21468/SciPostPhys.15.6.222
- A. D. King et al., *Science* 388, 199-204 (2025), https://arxiv.org/abs/2403.00910, https://doi.org/10.1126/science.ado6285
- J. Tindall, A. Mello, M. Fishman, M. Stoudenmire, and D. Sels, *Science* 392, 868-872 (2026), https://arxiv.org/abs/2503.05693, https://doi.org/10.1126/science.adx2728
- L. Mauron and G. Carleo, *Challenging the Quantum Advantage Frontier with Large-Scale Classical Simulations of Annealing Dynamics* (2025), https://arxiv.org/abs/2503.08247
- J. Vovrosh et al., *Phys. Rev. Research* 8, 023311 (2026), https://arxiv.org/abs/2511.19340, https://doi.org/10.1103/x4gs-g63p
- S. Abel, A. Constantin, and L. A. Nutricati, *Quantum Annealing: Optimisation, Sampling, and Many-Body Dynamics* (2026), https://arxiv.org/abs/2605.06857
- R. Wiersema, *Numerical simulation of D-Wave's quantum advantage experiment with time-dependent variational Monte Carlo* (2026), https://arxiv.org/abs/2609.01719
