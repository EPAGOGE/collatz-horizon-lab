# `collatz-horizon-lab` — Carry-Horizons, Zero-Sum Shtuka Gauges, and Exact Bond-Dimension-$S$ MPS Reductions of the Collatz Problem

**Author:** Justin T. Hill · **EPAGOGE Research** (`justin@epagoge.io`)  
**Release:** Monograph v9 (December 2026) · **25 Unconditional Theorems** · **`#![forbid(unsafe_code)]` Rust Verifier (`16/16` Suites, $17.59\text{T}$ / $2^{44}$ Frontier)**

---

## Papers Built in This Repository

- **[50-Page Research Monograph (v9) — PDF](paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf)** ([LaTeX source](paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.tex))  
  *Carry-Horizons, Zero-Sum Shtuka Gauges, and Exact Bond-Dimension-$S$ MPS Reductions of the Collatz Problem: Twenty-Five Machine-Verified Unconditional Theorems, $17.59$-Trillion ($2^{44}$) Proof of Conjecture 7.1 ($L \le 44$), Cross-Radix Spectral Complementarity, and Exponential-Horizon Shell Annihilation ($L \ge 45$).*
- **[4-Page Companion Technical Note — PDF](paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.pdf)** ([LaTeX source](paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.tex))  
  *Why Modular Residue-Profile Budgets Hit the "One-Profile vs. Three-Profile" Wall in Collatz — and How Coercive Adelic Ghost-Carry Potentials Break It.*
- **[25-Theorem Architecture & Audit Blueprint](docs/collatz_carry_horizon_shtuka_blueprint.md)**

![Stage 23: 17.59-Trillion (2^44) Zero-Unsafe Rust Proof & Exponential-Horizon High-Valuation Shell Annihilation](figures/Collatz_Stage23_17Trillion_and_Exponential_Horizon_Annihilation.png)

---

## Key Machine-Verified Results (Monograph v9)

Every theorem is proved algebraically, audited against the **Three-System Adversarial Litmus Test** ($3n+1$ vs. $3n-1$ vs. $5n+1$), and machine-verified inside a zero-dependency `#![forbid(unsafe_code)]` Rust crate ([`rust-verifier/`](rust-verifier/)) paired with 85-to-130 digit arbitrary-precision Python audits:

1. **Zero-Sum Shtuka Gauges & Carry-Free Bond-Dimension-$(S+1)$ MPS Contraction (Theorems 1–4):**
   - Weyl-certified $L^2$ operator-norm contraction $\|D_\theta^{-1} L_{k,s} D_\theta\|_2 = \frac{3^s}{2^{1+s}-1} < 1$ for $s \in (0, 1)$ (`0.954774` at $s = 0.25$), while $\mathbb{Z}_2 \cap \mathbb{Q}_{<0}$ ghost cycles force $\|\theta_k\|_\infty \gtrsim c k$ for any pure $2$-adic budget.
   - Exact zero-truncation $O(S^2)$ MPS contraction of the $2^S$-point Fourier transform $\widehat{\mathbf{1}_{B_S}}(\xi)$ (evaluated out to $2^{240} \approx 1.76 \times 10^{72}$ residue classes), **Free-Halving Spectral Zeros** across $1 - \log_3 2 \approx 36.91\%$ of depths, and exact modular reflection $B_S^{(3n-1)} \equiv -B_S^{(3n+1)} \pmod{2^S}$ proving that *no magnitude-only Fourier or translation-invariant $L^{2p}$ moment bound can ever prove Collatz*.
2. **Self-Contained Exponential-Horizon Rhin–Ballot Bridge & Cycle Exclusion (Theorems 5–10):**
   - Pure-integer `u128`/`i128` 30-digit Diophantine interval scan of $1 \le t \le 301{,}993$ ($N_{\min} \le 7{,}216{,}102{,}493 < 10^{10} < 2^{34}$) + Rhin's linear-forms-in-logarithms bound, establishing $n \notin B_S \implies \tau_{\mathrm{glide}}(n) \le S$ unconditionally for all $n > 10^{10}$ and $1 \le S \le S_{\max}(L(n)) = \max\big(301{,}993, \lfloor 2^{(L(n) - 8.25425)/14.3}\rfloor\big)$, and excluding all non-trivial positive cycles of compressed length $P < 301{,}994$.
   - Symbolic $2$-adic dominance identity $\mathrm{cert}(k) \equiv 2^{k-1} - |B_k|$ (`96.5837%` certified at $k = 24$), unconditional dyadic-block $L^1$/$L^2$ carry-spin decoupling ($25L, 40L, 44L$), $\Theta(1)$ Cosine–Sine Plancherel non-decay barrier, and exact bidirectional $3$-adic short-arc duality.
3. **$2\text{D}$ Chiral Carry Lattice, Farkas Budget-Wall Duality, & Coercive Ghost Potentials (Theorems 11–15):**
   - Spacewise $\{0,1,2\}$ carry-lattice tensor network with top-front spectral convergence $O(9^{-w})$ to $\log_3 2$, universal base-$3$ carry–parity coboundary $2 s_3(T_{\mathrm{bit}}(x)) - s_3(x) \equiv 2 B(x) + 3\epsilon(x)$, Farkas LP duality proof of the $(2;1,4)$ residue-budget trap, global constant-horizon no-go $\sup \Delta_M V / M \ge \log_2(3/2)$, and parameter-free coercive universal ghost potential $\mathcal{G}_P(x) \ge 0$.
4. **$17.59$-Trillion ($2^{44}$) Zero-`unsafe` Rust Proof of Conjecture 7.1 for $1 \le L \le 44$:**
   - Zero-allocation streaming parallel `mod 2^38` DFS tree sieve with `16`-bit L2 jump table and algebraic step-by-$2$ even-drop skipping (`98.5923%` fast-dropped, cross-checked bit-for-bit across $12.88$ billion integers against `mod 2^24`) verifies **all $1 \le n \le 2^{44} = 17{,}592{,}186{,}044{,}416$** in `416.18s`, proving $\max_{2 \le n < 2^{44}} \tau_{\mathrm{glide}}(n) = 688 < 1{,}100 = 25 \times 44$ and rediscovering from scratch the OEIS `A006877` global champion `13,179,928,405,231` at $L = 44$ ([`rust_formal_verification_report.json`](rust_formal_verification_report.json)).
5. **Post-Horizon Cushion-Fibered MPS, Chiral Base-$3$ MGF, Cross-Radix Complementarity, & Exponential-Horizon Annihilation (Theorems 16–25):**
   - Proves $> 99.52\%$ immediate pre-horizon extinction for every shell $L \ge 45$, linear preimage diameter ($\mu \equiv 1$ across all $6{,}385{,}637$ states of $B_{29}$), $120$-bit Dirichlet–MPS post-horizon resolvent (`RMS = 3.27e-17`), $3\times$ chiral base-$3$ carry symmetry breaking ($\Lambda_+(\lambda) = (1 + 2\cosh 2\lambda)/3$ vs. $\Lambda_- \equiv 1/3$), ultrametric–Archimedean cross-radix uncertainty $R_{\mathrm{wrap}} \cdot 2^j \ge 3^{m-b}$, and **Theorem 25**: unconditional Doob-kernel annihilation of **all $\ge 45{,}030$ initial post-horizon valuation shells** $L \le M \le \lfloor 0.15\, S_{\max}(L)\rfloor$ ($< 2^{-2{,}600} < 10^{-782}$, plunging double-exponentially as $\exp(-c \cdot 2^{L/14.3})$ for $L \ge 270$) plus $\mathcal{E}_{\mathrm{shell}}, \mathrm{Var}_H < 2^{-14{,}000} < 10^{-4{,}214}$ at $S_{\max}(L)$.

![Stage 22: Cross-Radix Spectral Complementarity & Valuation-Shell Doob Duality](figures/Collatz_Stage22_CrossRadix_Complementarity_and_Frontier.png)

### Exact Remaining Open Analytic Step ($L \ge 45$)

By Theorem 5 and Theorem 25, for every shell $L \ge 45$, $|\mathcal{S}_L \cap B_{S_{\max}(L)}| \in \mathbb{Z}_{\ge 0}$ has main term plus its first $\ge 45{,}030$ post-horizon valuation shells unconditionally bounded by $< 10^{-4{,}214} + 10^{-782} \ll 1/4$. Proving signed cancellation $\big|\sum_{M > 0.15\, S_{\max}(L)}^{S_{\max}(L)} D_M(\mathcal{S}_L)\big| < 1/2$ across the remaining deep low-valuation shells for $L \ge 45$ (distinguishing $3n+1$ from $3n-1$ along deterministic orbits) remains open and is logically sufficient to close the 1937 Collatz Conjecture for all $n \ge 1$.

---

## Reproducing the Paper & Formal Verification

### 1. Build Both PDFs from Source (`make paper`)
Requires TeX Live (`pdflatex`):
```bash
make paper
```
Outputs `paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf` and `paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.pdf`.

### 2. Run the `#![forbid(unsafe_code)]` Rust Formal Verifier
- **Fast Algebraic & Exponential-Horizon Suites (~10s, 14 suites):**
  ```bash
  make verify-fast
  ```
- **Full `16/16` Suite Including All $1 \le n \le 2^{44} = 17.59\text{ Trillion}$ (~7 min on Apple Silicon):**
  ```bash
  make verify-full
  ```
  Writes certified machine output to [`rust_formal_verification_report.json`](rust_formal_verification_report.json).

### 3. Arbitrary-Precision & Tensor-Network Audit Scripts (Stages 1–23)
All standalone Python experiment drivers (`run_collatz_horizon_lab.py`, `exp4_*.py` … `exp23_*.py`) use relative repository paths and output JSON certificates (`stage4_*.json` … `stage23_*.json`) and publication figures in [`figures/`](figures/).

---

## License

Copyright © 2026 **Justin T. Hill · EPAGOGE Research**.
- **Software, Zero-`unsafe` Rust Verifier & Audit Scripts (`rust-verifier/`, `*.py`, `Makefile`):** Licensed under [Apache-2.0](LICENSE).
- **Monograph v9, Companion Technical Note, Blueprint & Figures (`paper/`, `docs/`, `figures/`):** Licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (see [LICENSE](LICENSE)).
