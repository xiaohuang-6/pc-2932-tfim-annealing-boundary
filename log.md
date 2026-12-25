# PC-002932 Audit and Verification Log

1. **Duplicate check:** Queried `OpenRSI-Foundation/physics-commons` for `PC-2932` across all issue states. No open or accepted duplicate existed.
2. **Source and archive inspection:** Audited both the original exact-statevector C++ solver (`solve.cpp`, 960 lines, 411 runs) and an intermediate MKL-repaired v1 solver (411 runs).
   - Original stderr contained **679** `QL iteration limit reached` warnings from the hand-coded Householder/QL eigensolver; an early-exit shortcut also wrote literal `0.0` for high-rank observable errors (`2.23e-7` masked at `n=20, 2d_grid_sg, seed=1, t_a=1, chi=128`).
   - Intermediate v1 replaced the eigensolver with sequential LP64 MKL `LAPACKE_zheevd`, full eigensystem residual/orthogonality verification, Z2-even half-dimension RK4 evolution, Walsh-Hadamard observables, and explicit projections at every rank, matching all 411 runs of the original archive to `setprecision(8)` formatting (`|dS1| <= 4.98e-8`) while eliminating QL warnings and zeroed errors.
3. **Deep numerical audit of v1 (`dt_mult = 1`):**
   - Verified all 18 `rrg3`/`rrg4` graphs (`n = 16, 18, 20`) are simple, connected (`components = 1`), and strictly regular (`deg_min == deg_max`).
   - Found `max_norm_err = 7.45e-3` (`n=16, 3d_cubic_fm, t_a=32`), and step-halving revealed observable shifts exceeding `eps = 1e-4` (up to `1.41e-3` in `C_{ij}^{zz}` and `4.98e-4` in `E_z/n` on `n=20, 3d_cubic_fm, t_a=16`).
   - Found `chi_mz == [1, 1, 1, 1]` on all 411/411 runs due to exact Z2 spin-flip parity `<Z_i> = 0`.
   - Found non-monotonic `e_err(chi)` (`115/411` runs) and `czz_err(chi)` (`92/411`), causing first-crossing `chi_eng` to differ from the monotone tail-supremum on `71/1,644` v1 points (`70/1,644` in v2).
   - Found `1d_chain_sg` is unfrustrated (gauge-equivalent to `1d_chain_fm`).
4. **Repaired solver (`solve_v2.cpp`):**
   - Compiled cleanly with `-O3 -std=c++17 -march=x86-64-v3 -Wall -Wextra -Wpedantic -Werror -fopenmp -fno-math-errno` against sequential LP64 MKL.
   - Added explicit `components == 1` and regularity assertions in `make_rrg`, exact graph metadata (`geometry`, `deg_min`, `deg_max`, `neg_edges`, `pos_edges`, `frustration_frac`), transverse local magnetization `<X_i>` (`mx_err`, `chi_mx`, `chi_mx_tail`), graph-bond correlation error (`edge_czz_err`, `chi_edge_czz`, `chi_edge_czz_tail`), monotone tail-supremum `chi_*_tail` vectors, full-Hilbert-space fallback for `h_z != 0`, and 11 snapshot fractions.
   - Pilot compatibility check against v1 (`n=16, 1d_chain_fm, t_a=0.5, dt_mult=1`, 6 snapshots): `max_diff = 1.39e-17`.
   - Independent exact NumPy checks (`exact_ref.json`): 2-qubit midpoint ODE `max_diff <= 6.18e-8`; 8-qubit unitary Trotter-2 (`M = 1600`) `|dS1| <= 3.74e-8`, `|dEz| <= 7.52e-7`, `|dEx| <= 1.80e-7` (both `h_z = 0` and `h_z = 0.15`); 8-qubit 1D gauge invariance `<= 9.99e-16`; 10-qubit sudden anneal (`t_a = 0.05`) `|dS1| = 2.57e-10`.
5. **Production v2 (`dt_mult = 4`, `norm_guard = 1e-4`), `dt_check`, and `n = 16` ablations:**
   - Full 411-run `results_v2.json.gz` + 28-run `dt_check.json.gz` completed on 128 CPU cores in 18m08s (empty stderr).
   - `max_norm_err` dropped `1,010x` from `7.45e-3` to `7.38e-6`; `dt_check` confirmed exact RK4 `O(dt^5)` norm scaling (`r(1/4) in [1009.9, 1020.0]`, `r(4/8) = 32.0`) and `dt_mult = 4` accuracy `|S1(4)-S1(8)| <= 4.08e-7`, `|Ez(4)-Ez(8)|/n <= 5.22e-7`.
   - Between v1 and v2, `|dS1|` reached `8.19e-4`, `|dEz|/n` reached `5.14e-4`, and `chi_eng(1e-4)` jumped `48x` (`2 -> 96`) on `n=18, 3d_cubic_sg, seed=0, t_a=2` where `e_err(2)` crossed `1e-4` (`9.58e-5 -> 1.01e-4`).
   - Verified `4.78e-3` `czz_err(chi=2)` shift on `n=16, 2d_grid_sg, seed=2, t_a=0.5` arises from splitting a near-degenerate Schmidt doublet (`lam[2] = 0.112075122684`, `lam[3] = 0.112075066727`, gap `5.60e-8`).
   - Controlled 97-run `n = 16` ablation (`solve_v2_abl.cpp.gz`, 1-line retry-limit change `100000` for `deg >= 5`) isolated topology, coordination (`z = 3, 4, 6`), frustration (`2d_torus_fm` vs `2d_torus_sg`, `rrg4_fm` vs `rrg4_sg`), and explicit Z2 symmetry breaking (`h_z = 0.05`).
6. **Literature check:** Verified all 10 cited works (including all 4 problem sources) via the arXiv API and Crossref REST API.
7. **Pure-stdlib verification:** `bash verify.sh` (`PYTHONDONTWRITEBYTECODE=1`) passed `9/9` checks and produced byte-identical output across two consecutive runs; `verify.py --tamper-test` caught `8/8` mutations.
