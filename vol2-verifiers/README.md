# Volume II Verification Suites (`vol2-verifiers/`)

Standalone zero-dependency Rust (`.rs`, compiled with `rustc -O`, `#![forbid(unsafe_code)]` on all `v21.0.0` suites) and Python (`.py`) verification suites accompanying **Volume II: *Cross-Radix Torus Uncertainty, Binary Squaring-Tower Sparsity, and Multi-Wall Carry Dynamics in the Collatz Map*** (**Theorems 1–40** + **`v21.0.0` Supplement Theorems 41–74 / Program Theorems 89–122**; see [`../docs/volume-2-part-vii-theorems-89-122.md`](../docs/volume-2-part-vii-theorems-89-122.md)) and the standalone closed-problem paper ***Sharp Binary Squaring-Tower Zero Tradeoffs, the $W \approx 650$ Sublinear Negative-Borrow Staircase Crossover, and Exclusion of $3^M$*** (**Theorems 1–8**).

## Quick Verification Guide

All Rust scripts have **zero external crates** (standard library only) and compile directly via `rustc -O`:

```bash
# Fast symbolic & algebraic theorem checks (Python 3)
python3 vol2-verifiers/track1_theorems.py
python3 vol2-verifiers/trackM2_staircase_exclusion.py
python3 vol2-verifiers/trackB_theorems_verify.py
python3 vol2-verifiers/trackM1_theorems.py
python3 vol2-verifiers/trackU2_uncertainty_theorems.py
python3 vol2-verifiers/trackS1_theorems_verify.py
python3 vol2-verifiers/trackS2_dual_fejer_verify.py
python3 vol2-verifiers/trackX1_coset_verify.py
python3 vol2-verifiers/trackX2_verify_big_torus.py
python3 vol2-verifiers/trackX2_verify_dispersion_laws.py
python3 vol2-verifiers/trackT1_verify.py
python3 vol2-verifiers/trackT2_tail_and_collision.py
python3 vol2-verifiers/trackT3_verify.py

# High-scale multi-threaded Rust censuses (compile with rustc -O)
rustc -O vol2-verifiers/trackA_theorem_verify.rs -o /tmp/trackA_theorem_verify && /tmp/trackA_theorem_verify
rustc -O vol2-verifiers/trackM2_pow3_staircase_scan.rs -o /tmp/trackM2_scan && /tmp/trackM2_scan
rustc -O vol2-verifiers/trackT3_ballot_census.rs -o /tmp/trackT3_ballot && /tmp/trackT3_ballot
```

## Directory Map by Monograph Part

| Volume II Part | Theorems | Verification Files |
|---|---|---|
| **Part I:** Binary Squaring-Tower Sparsity & $3^M$ Exclusion | **Theorems 1–8** | `track1_theorems.py`, `trackA_theorem_verify.rs`, `trackA_tower_adversary.rs`, `track1_adversary.rs`, `track1_a4_bidirectional.rs`, `track1_even_odd_squares.rs`, `trackM2_staircase_exclusion.py`, `trackM2_pow3_staircase_scan.rs`, `trackM2_vmax_r3.rs` |
| **Part II:** Global $T_{\mathrm{wall}}$, $9^{-m}$ Blackout & $n \le 7$ Sturmian Ceiling | **Theorems 9–17** | `trackB_coalescence.rs`, `trackB_garden_of_eden.rs`, `trackB_theorems_verify.py`, `track2_covariance_anatomy.py`, `track2_l30_2gate.rs`, `joint_neuralese_ablation.py`, `track2_cross_radix_theorems.py`, `trackM1_theorems.py`, `trackM1_corridor_census.rs`, `trackM1_corridor_census.json` |
| **Part III:** Sorted Cross-Radix Torus $[0,1)_3 \times [0,1)_2$ Uncertainty | **Theorems 18–21** | `trackU1_torus_dp_spectrum.rs`, `trackU1_verify_dp.py`, `trackU2_uncertainty_theorems.py`, `trackU2_swap_cosine.rs`, `trackU2_exhaustive_census.rs` |
| **Part IV:** Block Dispersion, 4pt-to-2pt Collapse & Dual-Fejér Theory | **Theorems 22–26** | `trackS1_theorems_verify.py`, `trackS1_shifted_l4_census.rs`, `torus_block_breakthrough.rs`, `trackS2_dual_fejer_verify.py`, `trackS2_hilbert_and_eblk_census.rs` |
| **Part V:** Coset Layer-Freezing & Telescoped $w$-Wall Big Torus | **Theorems 27–33** | `trackX1_coset_verify.py`, `trackX1_coset_bound_census.rs`, `trackX2_verify_big_torus.py`, `trackX2_multiwall_census.rs`, `trackX2_verify_dispersion_laws.py` |
| **Part VI:** Coset Parseval, $\mathbb{Z}/Q\mathbb{Z}$ Completion, Carry Saturation, Ballot Excursions & Bugeaud–Laurent Thresholds | **Theorems 34–40** | `trackT1_verify.py`, `trackT1_dispersion_census.rs`, `trackT2_tail_and_collision.py`, `trackT2_collision_and_ipr.rs`, `trackT3_ballot_census.rs`, `trackT3_ballot_census.json`, `trackT3_verify.py` |
| **Part VII (`v21.0.0`):** Mellin–Wilson Carry OPE, `U1440` Deep-$q$ Contraction, `243`-State Cramér–Doob Saddle Theory & $Q=7.22\times 10^{14}$ Single-Lag Census | **Theorems 41–58**<br/>*(Program 89–106)* | `trackZ_zeptoverse_verifier.rs`, `trackZ_zeptoverse_theorems.py`, `trackR_roadblock_universal_laws.rs/.py`, `trackC_closure_theorems_95_96.rs/.py`, `trackS_theorems_97_98.rs/.py`, `trackT_theorems_99_100.rs/.py`, `trackU_theorems_101_102.rs/.py`, `trackV_theorems_103_104.rs/.py`, `trackW_theorems_105_106.rs/.py` |
| **Part VIII (`v21.0.0`):** `530`-Convergent Cycle Envelope, $w\le 84$ Wall-Cycle Extinction, Block-Basel `95%` All-Scale Saturation, Half-Depth $1.50\times 10^{17}$ Closure, `59,049`-State RG (`2.01x`), Adelic Solenoid & Collatz–Frey Szpiro-`6` Curve | **Theorems 59–74**<br/>*(Program 107–122)* | `trackX_theorems_107_108.rs/.py`, `trackY_theorems_109_112.rs/.py`, `trackZ2_theorems_113_114.rs/.py`, `trackZ3_theorems_115_116.rs/.py`, `trackZ4_theorems_117_118.rs/.py`, `trackN_theorems_119_122.rs/.py` |
