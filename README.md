# PC-002932: Audit, Time-Step Refinement, and Controlled Ablations of Coherent TFIM Quantum Annealing

**Claim:** `partial result` — audited, repaired, and 4x time-step-refined exact statevector study of fidelity-optimal half-chain Schmidt-rank truncation thresholds of the final (`s = 1`) state for coherent transverse-field Ising model (TFIM) quantum annealing on `n = 16, 18, 20` qubits across 1D chains, 2D open grids and tori, 3D rectangular-prism clusters, and non-planar random regular graphs (`z = 3, 4, 6`), plus an expanded 16-seed `n = 16` paired ferromagnetic/frustrated ablation, an explicit Z2-symmetry-breaking longitudinal-field ablation, and a rank-24 Schmidt re-weighting witness (`submission/reweight_witness.json.gz`). All historical solver versions, the original eigensolver warning log, and intermediate v1 outputs are archived under `submission/audit_archive/` and checked by `verify.py`. This dataset provides exact finite-size single-cut reference curves; the observable thresholds are properties of fidelity-optimal truncation of the final (`s = 1`) state (upper bounds on the rank needed at the central cut, not lower bounds on MPS bond dimension), and the study does not establish a general asymptotic polynomial-time classical simulability boundary across arbitrary spatial dimensions, tensor-network ansatze (looped PEPS/BP, NQS/t-VMC), or thermodynamic system sizes.

## Model and Schedule

For a graph `G = (V, E)` on `n` qubits with couplings `J_ij in {-1, +1}` (BFS-reordered from a pseudo-peripheral vertex to reduce half-chain cut width) and optional longitudinal field `h_z`:

```text
H(s) = -(1 - s) sum_{i=0}^{n-1} X_i + s (sum_{(i,j) in E} J_ij Z_i Z_j - h_z sum_{i=0}^{n-1} Z_i),
s(t) = t / t_a,   |psi(0)> = |+>^{otimes n}.
```

At `h_z = 0`, global spin-flip parity `X^{otimes n}` commutes with `H(s)` and fixes `|psi(0)>`, so evolution uses exact half-dimension symmetry reduction (`dim/2 = 2^{n-1}`) and reconstructs the upper half by bitwise complement at each snapshot; when `h_z != 0`, full `2^n`-amplitude evolution is used. Reduced density matrices `rho_A = Psi Psi^dagger / ||psi||^2` across the half-chain cut (`A = [0..n/2-1]`, `B = [n/2..n-1]`) are formed via sequential LP64 MKL `cblas_zgemm` and diagonalized via `LAPACKE_zheevd` with full eigenpair residual and orthogonality certification. Every candidate Schmidt rank `chi in {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024}` (capped at `2^{n/2}`) is explicitly projected via `cblas_zgemm`, and observables (`<Z_i>`, `<X_i>`, all-pairs connected `C_{ij}^{zz}`, graph-edge `C_{uv}^{zz}`, and `<H_z>/n`) are evaluated via Walsh-Hadamard transform plus direct `<X_i>` sums.

## Forensic Audit: Defects Found and Fixed (Reproducible from `submission/audit_archive/`)

Every before/after claim below is verified directly by `verify.py` (Check 11/12) against the archived original solver (`solve_orig.cpp.gz`, 960 lines), its stderr log (`ql_warnings_orig.err.gz`), original results (`results_orig.json.gz`, 411 runs), intermediate MKL-repaired v1 solver (`solve_v1.cpp.gz`, 789 lines, `build_v1.sh`), and v1 results (`results_v1.json.gz`, 411 runs).

1. **Unreliable hand-coded eigensolver and silent zeroing (`orig -> v1`):** `solve_orig.cpp.gz` used a hand-coded Householder + implicit-shift QL routine that logged **679** `WARNING: QL iteration limit reached at l={0..3}` lines to stderr (`l=0`: 472, `l=1`: 153, `l=2`: 51, `l=3`: 3; see `ql_warnings_orig.err.gz`) without aborting. An early-exit shortcut (`if (1.0 - cum[c] < 1e-10) break;`) also wrote literal `0.0` for high-rank observable errors, masking **1,461** nonzero `czz_err` entries (up to `2.227e-7` at `n=20, 2d_grid_sg, seed=1, t_a=1, chi=128`) and **1,373** nonzero `e_err` entries (up to `4.872e-12`). Replacing the eigensolver with sequential LP64 MKL `LAPACKE_zheevd` and explicit projection at every rank (`solve_v1.cpp.gz`) agreed with `results_orig.json.gz` to `setprecision(8)` formatting (`max|dS1| = 4.984e-8`, `max|dS2| = 4.990e-8`, `max|dEz| = 4.952e-7`, `max|d_infid| = 4.991e-9`) while eliminating all QL warnings and zeroed errors.
2. **RK4 time-step under-resolution at `eps = 1e-4` (`v1 -> v2`):** Even with `zheevd`, the nominal v1 steps (`dt = 0.012` at `n=16`, `dt = 0.01` at `n=18, 20`) reached raw norm drift `max_norm_err = 7.449e-3` (`n=16, 3d_cubic_fm, t_a=32`). Comparing `results_v1.json.gz` (`dt_mult = 1`) against `results_v2.json.gz` (`dt_mult = 4`) across all 411 production trajectories reveals errors exceeding `eps = 1e-4`: `max|dS1| = 8.190e-4` (`n=18, 3d_cubic_fm, t_a=12`), `max|dEz|/n = 5.141e-4` (`n=20, 3d_cubic_fm, t_a=16`), and `max|d_infid| = 2.410e-4` (`n=18, 3d_cubic_fm, t_a=12, chi=2`). Refining `dt` by `4x` (`dt_mult = 4`, guard `max_norm_err < 1e-4`) cut `max_norm_err` by `1,009.9x` to `7.376e-6`.
3. **Trivial `chi_mz` under exact Z2 symmetry:** Because `<Z_i> = 0` identically for `h_z = 0`, `chi_mz == [1, 1, 1, 1]` on all 411/411 symmetric production runs (`final_max_abs_mz = 0.0`) and all 486/486 `seed_ablation_n16` runs. Added nontrivial transverse local magnetization error (`mx_err`, `chi_mx`, `chi_mx_tail`), graph-bond correlation error (`edge_czz_err`, `chi_edge_czz`, `chi_edge_czz_tail`), and a 25-run `h_z = 0.05` symmetry-breaking ablation (`max|mz| in [0.0065, 0.4296]`).
4. **Non-monotonic first-crossing `chi_*` thresholds (`v1 -> v2`):** Across 411 runs, `e_err(chi)` is non-monotonic in `115/411` runs and `czz_err(chi)` in `92/411` (in both v1 and v2). First-crossing `chi_eng` disagrees with the monotone tail-supremum `min{chi : for all chi' >= chi, err(chi') <= eps}` on `71/1,644` v1 points and `70/1,644` v2 points (and `chi_mx` on `3/1,644` v2 points). Specifically, on `n=18, 3d_cubic_sg, seed=0, t_a=2`, `e_err(chi=2)` shifted from `9.577e-5` (v1) to `1.015e-4` (v2), jumping first-crossing `chi_eng(1e-4)` from `2` to `96` (`48x`), whereas `chi_eng_tail = [2, 32, 48, 96]` in v2. Both first-crossing and tail-supremum vectors are now emitted.
5. **Unchecked connectivity in `make_rrg`:** Added explicit BFS connectivity (`components == 1`) and regularity assertions (`deg_min == deg_max == k`); all 18 unique production `rrg3`/`rrg4` graphs (`n=16, 18, 20`) pass `components == 1` identically.
6. **Geometry and gauge-invariance transparency:** `1d_chain_sg` is a tree (zero frustration, gauge-equivalent to `1d_chain_fm`; verified to `max diff = 5.201e-12` across all `n`, seeds, and `t_a`). The `3d_cubic` clusters are open rectangular prisms (`2x2x4`, `2x3x3`, `2x2x5`, `avg_degree = 3.50, 3.67, 3.60`), not bulk degree-6 3D cubic lattices, and `2d_grid` is `4x4`, `3x6`, `4x5` (`avg_degree = 3.00, 3.00, 3.10`). Exact `geometry`, `cut_edges`, `ground_degeneracy`, and `frustration_frac = (|E| + E0) / (2|E|)` are recorded for every run.
7. **Denser entropy sampling:** Snapshot fractions expanded from 6 to 11 (`{0.10, 0.25, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.85, 0.92, 1.00}`), strictly containing the original 6.

Note on near-degenerate Schmidt doublets: on `n=16, 2d_grid_sg, seed=2, t_a=0.5`, `czz_err(chi=2)` changed by `4.783e-3` (`0.08139 -> 0.08617`) between `results_v1.json.gz` and `results_v2.json.gz` while `infid(chi=2)` shifted by only `1.056e-6` (`0.182378 -> 0.182379`). Inspecting the `LAPACKE_zheevd` spectrum at `s = 1.0` (1-based indexing) confirms near-degenerate doublets at `lambda_2 = 0.112075122684`, `lambda_3 = 0.112075066727` (gap `5.60e-8`) and `lambda_4 = 0.019276398018`, `lambda_5 = 0.019276386809` (gap `1.12e-8`), with `1 - (lambda_1 + lambda_2) = 0.182379033319` matching `infid(chi=2)`, so truncating at `chi=2` splits a doublet and induces basis-dependent two-spin correlation errors.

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

### Peak Entanglement and Fidelity-Optimal Truncation-Threshold Summary (`results_v2.json.gz`)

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
- **Observable threshold hierarchy (`411 x 4 = 1,644` points):** For fidelity-optimal Schmidt truncation of the final (`s = 1`) state, `chi_czz_tail >= chi_fid` holds on `1,577/1,644` (`95.9%`; strictly `>` on `688`, up to `4x` larger at `(16, 3d_cubic_fm, 0, 1, eps=1e-4)` and `(20, 3d_cubic_sg, 1, 1, eps=1e-4)`: `64 vs 16`), `chi_edge_czz_tail <= chi_fid` on `1,535/1,644` (`93.4%`), `chi_mx_tail <= chi_fid` on `1,633/1,644` (`99.3%`), and `chi_eng_tail <= chi_fid` on `1,644/1,644` (`100%`). These observable thresholds are upper bounds on the minimum Schmidt rank needed at the central cut to reproduce each observable within `eps` (not lower bounds on MPS bond dimension and not a simulability boundary).

### Rank-24 Re-Weighting Witness: Observable Thresholds Are Not Lower Bounds (`reweight_witness.json.gz`)

On `(n = 16, 3d_cubic_fm, seed = 0, t_a = 1, eps = 1e-3)`, fidelity-optimal truncation gives `chi_fid(1e-3) = 16` (`infid(12) = 1.379e-2 > 1e-3`, `infid(16) = 6.969e-5 <= 1e-3`) while `chi_czz(1e-3) = chi_czz_tail(1e-3) = 48` (`czz_err(48) = 1.386e-4`). At `chi = 24`, normalized fidelity-optimal truncation has `infid = 9.374e-6` yet `max_czz_err = 1.385e-3` (pairs `(1, 14)` and `(2, 13)`), `edge_czz_err = 2.269e-6`, `mx_err = 1.500e-6`, and `e_err = 1.614e-6`. Re-weighting the **same** 24 leading Schmidt pairs (`|phi(w)> = sum_{k=1}^{24} w_k |u_k>_A |v_k>_B`, `||w||_2 = 1`, exact Schmidt rank `<= 24` across the central cut, verified from scratch in pure Python 3 stdlib by `verify.py` Check 12/12):

| State (Schmidt rank `<= 24`) | `infid` vs `|psi(1)>` | `max_czz_err` | `edge_czz_err` | `mx_err` | `e_err` | `mz_err` |
|---|---|---|---|---|---|---|
| Normalized Schmidt-24 (`results_v2`) | `9.374e-6` | `1.385e-3` | `2.269e-6` | `1.500e-6` | `1.614e-6` | `5.638e-16` |
| Re-weighted `w_czz` (rank `24`) | `4.890e-3` | `2.778e-4` | `2.731e-4` | `2.559e-3` | `1.331e-4` | `9.888e-16` |
| Re-weighted `w_all` (rank `24`) | `5.454e-3` | `3.066e-4` | `3.010e-4` | `3.059e-4` | `1.332e-4` | `8.512e-16` |

Thus `w_czz` cuts `max_czz_err` by `5.0x` (to `2.778e-4 < 1e-3`), and `w_all` reproduces **all** tracked observables simultaneously to `<= 3.066e-4 < 1e-3` at half the rank of `chi_czz(1e-3) = 48` (at higher state infidelity `5.454e-3 > 1e-3`).

## Complete Ferromagnetic vs. Frustrated Pairing Analysis

**Revision 1 retraction:** The earlier single-instance phrasing that "frustration alone raises `2d_torus` `S_1(t_a=16)` by `2.17x`" is withdrawn. That figure corresponds to `2d_torus_sg` seed 1 only (the largest ratio among 16 seeds). The effect of sign frustration on `S_1(t_a)` depends strongly on **both** annealing time `t_a` and the disorder instance. Below we report **every** FM/SG pair across `ablation.json.gz`, `results_v2.json.gz`, and the expanded 16-seed `seed_ablation_n16.json.gz`.

### 1. All FM/SG Pairs in `ablation.json.gz` (`n = 16`, `h_z = 0`, 72 runs)

All paired `rrg4` and `rrg6` FM/SG runs share the exact same underlying connected graph (verified in C++ and matching `cut_edges`). Note that `rrg6_sg` seed 1 (`cut=22`, `S_1(t_a=1) = 4.1049`) had no paired `rrg6_fm` seed 1 in `ablation.json.gz`; that missing pair is supplied in `seed_ablation_n16.json.gz` below (`rrg6_fm` seed 1 vs `rrg6_sg` seed 1 gives ratio `1.7923` at `t_a = 16`).

| Family (seed) | `cut` | `ffr` | `deg0` | `S_1(SG)/S_1(FM)` at `t_a = 0.5 / 1 / 2 / 4 / 8 / 16` | `S_1(16)` SG vs FM |
|---|---|---|---|---|---|
| `2d_torus` (s=0) | 12 | 0.188 | 24 | `0.9727 / 0.9870 / 1.0096 / 1.0513 / 1.3525 / 1.8553` | `1.9061 vs 1.0274` |
| `2d_torus` (s=1) | 12 | 0.219 | 20 | `0.9978 / 0.9940 / 1.0004 / 1.1378 / 1.5657 / 2.1718` | `2.2312 vs 1.0274` |
| `rrg4` (s=0) | 10 | 0.156 | 8 | `0.9763 / 0.9624 / 1.0004 / 0.9467 / 0.9446 / 0.8823` | `0.8586 vs 0.9731` |
| `rrg4` (s=1) | 10 | 0.219 | 40 | `0.9972 / 1.0012 / 1.0484 / 1.1584 / 1.3121 / 1.1773` | `1.1630 vs 0.9878` |
| `rrg6` (s=0) | 18 | 0.271 | 76 | `1.1179 / 1.0565 / 1.0488 / 1.3009 / 1.4871 / 1.7137` | `1.6037 vs 0.9358` |
| `rrg6_sg` (s=1, unpaired) | 22 | 0.229 | 16 | *No `rrg6_fm` s=1 in `ablation.json.gz`; `S_1(1)=4.1049`, `S_1(16)=1.7169`* | *see 16-seed table* |

On `rrg4` seed 0, frustration **lowers** entropy relative to the identical FM graph at `t_a = 0.5, 1, 4, 8, 16` (e.g., `0.8586` vs `0.9731`, ratio `0.8823`, at `t_a = 16`).

### 2. All FM/SG Pairs in `results_v2.json.gz` (`n = 16, 18, 20`, `h_z = 0`)

- `1d_chain`: unfrustrated (`ffr = 0`, `deg0 = 2`); all `69/69` `1d_chain_sg` vs `1d_chain_fm` pairs satisfy `S_1(SG)/S_1(FM) = 1.0000` (gauge-equivalent to `5.201e-12`).
- `2d_grid` and `3d_cubic`: across `138` frustrated-vs-FM pairs, `SG > FM` on **`76/138`** and `SG < FM` on **`62/138`**. Exact per-seed ratios (`t_a` lists: `n=16`: `0.5,1,2,4,8,12,16,24,32`; `n=18`: `1,2,4,8,12,16,24`; `n=20`: `1,2,4,8,12,16`):

| `n` | Family | `seed` | `ffr` | `deg0` | `SG > FM` | `S_1(SG)/S_1(FM)` across `t_a` | `S_1(max t_a)` SG vs FM |
|---|---|---|---|---|---|---|---|
| 16 | `2d_grid` | 0 | 0.167 | 32 | 6/9 | `0.998 / 0.995 / 0.971 / 1.052 / 1.131 / 1.181 / 1.204 / 1.047 / 1.028` | `0.7609 vs 0.7399` |
| 16 | `2d_grid` | 1 | 0.042 | 4 | 5/9 | `1.000 / 1.000 / 0.998 / 0.995 / 1.002 / 1.006 / 1.006 / 1.011 / 1.006` | `0.7441 vs 0.7399` |
| 16 | `2d_grid` | 2 | 0.167 | 32 | 6/9 | `0.999 / 0.995 / 0.975 / 1.009 / 1.111 / 1.297 / 1.495 / 1.765 / 1.931` | `1.4287 vs 0.7399` |
| 16 | `2d_grid` | 3 | 0.125 | 8 | 6/9 | `0.998 / 0.995 / 0.973 / 1.037 / 1.151 / 1.256 / 1.352 / 1.387 / 1.353` | `1.0011 vs 0.7399` |
| 16 | `3d_cubic` | 0 | 0.179 | 8 | 6/9 | `0.999 / 0.999 / 0.985 / 1.080 / 1.245 / 1.387 / 1.468 / 1.390 / 1.235` | `0.9278 vs 0.7514` |
| 16 | `3d_cubic` | 1 | 0.143 | 8 | 5/9 | `0.987 / 0.997 / 0.987 / 0.997 / 1.062 / 1.077 / 1.152 / 1.345 / 1.458` | `1.0956 vs 0.7514` |
| 16 | `3d_cubic` | 2 | 0.179 | 26 | 5/9 | `0.986 / 0.996 / 0.982 / 0.975 / 1.033 / 1.108 / 1.246 / 1.407 / 1.472` | `1.1058 vs 0.7514` |
| 16 | `3d_cubic` | 3 | 0.179 | 10 | 6/9 | `0.999 / 0.999 / 0.982 / 1.065 / 1.178 / 1.293 / 1.436 / 1.650 / 1.754` | `1.3179 vs 0.7514` |
| 18 | `2d_grid` | 0 | 0.148 | 12 | 1/7 | `0.999 / 0.988 / 1.023 / 0.973 / 0.897 / 0.851 / 0.826` | `0.7561 vs 0.9151` |
| 18 | `2d_grid` | 1 | 0.111 | 8 | 1/7 | `0.998 / 0.984 / 0.990 / 1.002 / 0.966 / 0.929 / 0.873` | `0.7989 vs 0.9151` |
| 18 | `2d_grid` | 2 | 0.148 | 22 | 5/7 | `0.999 / 0.990 / 1.132 / 1.199 / 1.269 / 1.342 / 1.465` | `1.3404 vs 0.9151` |
| 18 | `3d_cubic` | 0 | 0.152 | 8 | 5/7 | `0.998 / 0.990 / 1.007 / 1.105 / 1.214 / 1.362 / 1.380` | `1.1223 vs 0.8132` |
| 18 | `3d_cubic` | 1 | 0.152 | 2 | 5/7 | `0.991 / 0.988 / 1.138 / 1.375 / 1.515 / 1.624 / 1.539` | `1.2513 vs 0.8132` |
| 18 | `3d_cubic` | 2 | 0.152 | 2 | 5/7 | `0.988 / 0.985 / 1.034 / 1.214 / 1.373 / 1.548 / 1.619` | `1.3165 vs 0.8132` |
| 20 | `2d_grid` | 0 | 0.194 | 114 | 4/6 | `0.996 / 0.966 / 1.048 / 1.199 / 1.340 / 1.493` | `1.9378 vs 1.2977` |
| 20 | `2d_grid` | 1 | 0.097 | 4 | 0/6 | `0.999 / 0.987 / 0.975 / 0.977 / 0.971 / 0.985` | `1.2788 vs 1.2977` |
| 20 | `3d_cubic` | 0 | 0.083 | 2 | 0/6 | `0.995 / 0.999 / 0.947 / 0.944 / 0.957 / 0.961` | `0.8671 vs 0.9023` |
| 20 | `3d_cubic` | 1 | 0.111 | 2 | 5/6 | `0.999 / 1.009 / 1.008 / 1.093 / 1.091 / 1.072` | `0.9671 vs 0.9023` |

### 3. Expanded 16-Seed Paired FM/SG Ablation (`seed_ablation_n16.json.gz`, 486 runs, `n = 16`, `dt_mult = 4`)

Using `solve_seed_ablation.cpp.gz` (moving the `components == 1` check ahead of sign sampling and asserting identical FM/SG edge lists for every pair), we ran **16** seeds (`0..15`) across `2d_torus` (1 FM + 16 SG), `rrg4` (16 paired FM/SG), and `rrg6` (16 paired FM/SG) at `t_a in {0.5, 1, 2, 4, 8, 16}` (`max_norm_err = 6.382e-5`, `max_eig_res = 3.623e-15`, `max_orth = 3.799e-14`, `max_proj = 4.663e-15`, `final_max_abs_mz = 0.0`). All **60/60** runs overlapping `ablation.json.gz` match identically (`max_diff = 0.000e+00`). Two-sided exact binomial sign-test `p`-values test `H0: P(S_1(SG) > S_1(FM)) = 0.5`:

| Family | `t_a` | `SG > FM` | Sign-test `p` | Median ratio | IQR | Mean | Range `[min, max]` |
|---|---|---|---|---|---|---|---|
| `2d_torus` | 0.5 | 0/16 | `3.05e-5` | 0.9729 | `[0.9718, 0.9985]` | 0.9773 | `[0.9459, 0.9992]` |
| `2d_torus` | 1 | 0/16 | `3.05e-5` | 0.9865 | `[0.9823, 0.9961]` | 0.9870 | `[0.9712, 0.9980]` |
| `2d_torus` | 2 | 9/16 | `0.804` | 1.0003 | `[0.9922, 1.0042]` | 0.9976 | `[0.9763, 1.0096]` |
| `2d_torus` | 4 | 8/16 | `1.000` | 0.9979 | `[0.9574, 1.0272]` | 1.0017 | `[0.9162, 1.1378]` |
| `2d_torus` | 8 | 16/16 | `3.05e-5` | 1.2206 | `[1.0960, 1.2867]` | 1.2160 | `[1.0059, 1.5657]` |
| `2d_torus` | 16 | 16/16 | `3.05e-5` | 1.4881 | `[1.1252, 1.6455]` | 1.4806 | `[1.0138, 2.1718]` |
| `rrg4` | 0.5 | 6/16 | `0.455` | 0.9991 | `[0.9854, 1.0103]` | 1.0007 | `[0.9763, 1.0571]` |
| `rrg4` | 1 | 5/16 | `0.210` | 0.9928 | `[0.9797, 1.0013]` | 0.9911 | `[0.9624, 1.0268]` |
| `rrg4` | 2 | 11/16 | `0.210` | 1.0056 | `[0.9935, 1.0219]` | 1.0104 | `[0.9850, 1.0484]` |
| `rrg4` | 4 | 15/16 | `5.19e-4` | 1.0744 | `[1.0536, 1.1323]` | 1.0833 | `[0.9467, 1.2026]` |
| `rrg4` | 8 | 15/16 | `5.19e-4` | 1.2596 | `[1.1517, 1.3354]` | 1.2398 | `[0.9446, 1.4151]` |
| `rrg4` | 16 | 15/16 | `5.19e-4` | 1.4206 | `[1.1981, 1.6929]` | 1.4439 | `[0.8823, 1.9409]` |
| `rrg6` | 0.5 | 13/16 | `0.0213` | 1.0369 | `[1.0027, 1.0649]` | 1.0344 | `[0.9755, 1.1179]` |
| `rrg6` | 1 | 9/16 | `0.804` | 1.0021 | `[0.9901, 1.0146]` | 1.0056 | `[0.9814, 1.0565]` |
| `rrg6` | 2 | 14/16 | `0.00418` | 1.0347 | `[1.0263, 1.0484]` | 1.0334 | `[0.9984, 1.0527]` |
| `rrg6` | 4 | 14/16 | `0.00418` | 1.1425 | `[1.0904, 1.2000]` | 1.1388 | `[0.9514, 1.3009]` |
| `rrg6` | 8 | 14/16 | `0.00418` | 1.3826 | `[1.2680, 1.4843]` | 1.3466 | `[0.9541, 1.6323]` |
| `rrg6` | 16 | 15/16 | `5.19e-4` | 1.6386 | `[1.4732, 1.8105]` | 1.6057 | `[0.9580, 2.0298]` |

At `n = 16`, frustration tends to **lower** `S_1` on `2d_torus` at short times (`0/16` above FM at `t_a = 0.5, 1`), has near-unit effect at the peak `t_a = 2`, and elevates late-time `S_1(t_a = 16)` on `46/48` paired instances across the three families — with wide instance-to-instance spread (`1.0138x` to `2.1718x` on `2d_torus`, `0.8823x` to `1.9409x` on `rrg4`, `0.9580x` to `2.0298x` on `rrg6`), showing that `2d_torus` seed 1 (`2.1718x`) was the upper extreme and `rrg4` seed 0 (`0.8823x`) and `rrg6` seed 7 (`0.9580x`) are genuine reversals.

Per-seed `t_a = 16` values (`S_1(SG)/S_1(FM)`):
- `2d_torus` (`FM = 1.0274`, `cut = 12`): s0 `1.8553` (d0=24), s1 `2.1718` (d0=20), s2 `1.1054` (d0=2), s3 `1.4341` (d0=2), s4 `1.4599` (d0=100), s5 `1.5641` (d0=4), s6 `1.5164` (d0=18), s7 `1.4105` (d0=12), s8 `1.5351` (d0=22), s9 `1.0580` (d0=20), s10 `1.0466` (d0=2), s11 `2.1208` (d0=320), s12 `1.0138` (d0=18), s13 `1.1846` (d0=6), s14 `1.6726` (d0=34), s15 `1.5402` (d0=20).
- `rrg4`: s0 `0.8823` (d0=8), s1 `1.1773` (d0=40), s2 `1.4732` (d0=20), s3 `1.1747` (d0=4), s4 `1.6805` (d0=8), s5 `1.1122` (d0=44), s6 `1.2605` (d0=4), s7 `1.9409` (d0=6), s8 `1.4049` (d0=6), s9 `1.7687` (d0=50), s10 `1.4125` (d0=14), s11 `1.3544` (d0=12), s12 `1.7386` (d0=40), s13 `1.4287` (d0=18), s14 `1.6971` (d0=20), s15 `1.5963` (d0=28).
- `rrg6`: s0 `1.7137` (d0=76), s1 `1.7923` (d0=16), s2 `1.4701` (d0=2), s3 `1.9147` (d0=4), s4 `1.7872` (d0=2), s5 `1.7273` (d0=2), s6 `1.8165` (d0=4), s7 `0.9580` (d0=2), s8 `1.4823` (d0=6), s9 `1.2366` (d0=12), s10 `1.4933` (d0=12), s11 `1.5234` (d0=12), s12 `1.2174` (d0=2), s13 `2.0298` (d0=16), s14 `1.9652` (d0=12), s15 `1.5635` (d0=18).

### Explicit Z2 Symmetry Breaking (`ablation.json.gz`, 25 runs, `h_z = 0.05`)

Longitudinal magnetization becomes strongly nonzero (`max|mz| in [0.0065, 0.4296]`) and `chi_mz_tail` becomes nontrivial (e.g., `2d_grid_fm, t_a=2`: `chi_mz_tail=[2,8,16,16]`, `chi_mx_tail=[8,16,16,48]`, `chi_czz_tail=[12,24,48,64]`; `rrg4_sg, t_a=1`: `chi_fid=[24,32,32,64]`, `chi_czz_tail=[12,48,96,128]`).

### Independent Verification Against Exact Small-System Propagators

- Exact 2-qubit Z2-even midpoint ODE (`M = 4000`, pure Python stdlib): `max diff = 6.183e-8` across `S_1, S_2, E_z, E_x`.
- Exact 8-qubit unitary 2nd-order Suzuki-Trotter (`M = 400`, pure Python stdlib): `max diff = 1.205e-5` (`h_z = 0`) and `1.107e-5` (`h_z = 0.15`).
- Finite-size adiabaticity check: FM graphs (`deg0 = 2`) approach `S_1 -> ln 2 = 0.69315` at the largest `t_a` (`n=16, 2d_grid_fm, t_a=32: S_1=0.73986, e_res=0.02429`; `n=18, 1d_chain_fm, t_a=24: S_1=0.69246`).

## Limitations

- **Interpretation of single-cut truncation thresholds:** By the Eckart-Young-Mirsky theorem, fidelity-optimal rank-`chi` Schmidt projection minimizes state infidelity `1 - |<psi(1)|phi>|^2` over all pure states of Schmidt rank `<= chi` across the central cut. Consequently, `chi_fid(eps)` reflects a lower bound on the central-cut MPS bond dimension required to represent the final (`s = 1`) state to fidelity `>= 1 - eps` (specifically, on our discrete rank grid, the exact minimum Schmidt rank lies strictly above the preceding grid value and at most `chi_fid(eps)`). By contrast, the observable thresholds `chi_czz`, `chi_edge_czz`, `chi_mx`, `chi_eng` (and `chi_mz` when `h_z != 0`) are properties of **fidelity-optimal truncation of the final (`s = 1`) state** — i.e., **upper bounds** on the minimum rank needed at this cut to reproduce each observable within `eps` — and are **not** lower bounds on MPS bond dimension and **not** a classical simulability boundary, because non-Schmidt-truncated states can reproduce the same observables at strictly lower rank (e.g., `submission/reweight_witness.json.gz` for `3d_cubic_fm, n=16, t_a=1, eps=1e-3`: `chi_czz = 48`, while re-weighting the 24 leading Schmidt pairs gives `max_czz_err = 2.778e-4`, or `<= 3.066e-4` across all observables simultaneously). These single-cut projections also do **not** measure time-evolution error accumulation of TEBD/TDVP nor the cost of looped 2D/3D PEPS/belief-propagation or t-VMC/NQS ansatze.
- Finite sizes `n <= 20` show non-monotonic `S_1(t_a)` peaking near `t_a ~ 1-2` before decaying toward `ln(deg0)` in the finite-size adiabatic limit, unlike thermodynamic Kibble-Zurek growth where `xi(t_a)` grows with `t_a`.
- `3d_cubic` clusters are quasi-1D open prisms with `avg_degree <= 3.67`, not bulk 3D degree-6 lattices.
- Production disorder sample sizes are small (4/3/2 SG seeds at `n=16/18/20`); the expanded 16-seed paired study covers `n = 16` only; `1d_chain_sg` is unfrustrated and gauge-equivalent to `1d_chain_fm`.

## Reproducibility and Verification

```text
submission/
  solve_v2.cpp.gz             # C++17/OpenMP/MKL solver (results_v2, dt_check, exact_ref, smoke_v2, pilot_v2)
  solve_v2_abl.cpp.gz         # 1-line diff (attempt < 100000 for deg >= 5) used for ablation.json.gz
  solve_seed_ablation.cpp.gz  # Moves connectivity check before sign sampling + adds seed_ablation mode
  build.sh                    # g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror + sequential LP64 MKL
  results_v2.json.gz          # 411 production trajectories (dt_mult=4, 11 snapshots, full truncation curves)
  dt_check.json.gz            # 28 convergence trajectories (7 cases x mult in {1,2,4,8})
  ablation.json.gz            # 97 n=16 runs (72 topology/frustration + 25 Z2-broken h_z=0.05)
  seed_ablation_n16.json.gz   # 486 n=16 runs (16 seeds x {2d_torus, rrg4, rrg6} FM/SG pairs x 6 t_a)
  exact_ref.json.gz           # 7 exact small-system references (n=2,8,10)
  smoke_v2.json.gz            # 16 smoke trajectories (n=10, dt_mult=2)
  pilot_v2.json.gz            # 1 compatibility pilot (n=16 1d_chain_fm t_a=0.5, dt_mult=1)
  reweight_witness.cpp.gz     # Extractor for top-24 Schmidt pairs of (16, 3d_cubic_fm, s=0, t_a=1)
  reweight_witness.json.gz    # Certified rank-24 re-weighting witness (w_czz, w_all) verified in Check 12/12
  MANIFEST.sha256             # SHA-256 checksums for all 19 files in submission/ and audit_archive/
  audit_archive/
    solve_orig.cpp.gz         # Original hand-coded Householder/QL solver (960 lines)
    ql_warnings_orig.err.gz   # Original stderr log (679 QL iteration limit warnings)
    results_orig.json.gz      # Original archive output (411 runs)
    solve_v1.cpp.gz           # Intermediate MKL LAPACKE_zheevd v1 solver (789 lines)
    build_v1.sh               # Build script for v1 solver
    results_v1.json.gz        # Intermediate v1 output (411 runs, dt_mult=1)
verify.py                     # Pure Python 3 stdlib verifier (12 check groups + 15 --tamper-test mutations)
verify.sh                     # Runs PYTHONDONTWRITEBYTECODE=1 python3 verify.py
check_output.txt              # Deterministic output of verify.sh (byte-identical x2)
log.md                        # Audit and revision chronology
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
