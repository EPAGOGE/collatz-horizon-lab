# `collatz-horizon-lab` — Carry-Horizons, Zero-Sum Shtuka Gauges, and Exact Bond-Dimension-$S$ MPS Reductions of the Collatz Problem

**Author:** Justin T. Hill · **EPAGOGE Research** (`justin@epagoge.io`)  
**Release:** Monograph v10 (`v10.0.0`, December 2026) · **28 Unconditional Theorems** · **`#![forbid(unsafe_code)]` Rust Verifier (`19/19` Suites, $70.37\text{T}$ / $2^{46}$ Frontier)**

---

## Papers Built in This Repository

- **[53-Page Research Monograph (v10) — PDF](paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf)** ([LaTeX source](paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.tex))  
  *Carry-Horizons, Zero-Sum Shtuka Gauges, and Exact Bond-Dimension-$S$ MPS Reductions of the Collatz Problem: Twenty-Eight Machine-Verified Unconditional Theorems, $70.37$-Trillion ($2^{46}$) Proof of Conjecture 7.1 ($L \le 46$), Sub-Gaussian Drift-Tube Localization, and Chiral Bilinear Duality ($L \ge 47$).*
- **[4-Page Companion Technical Note — PDF](paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.pdf)** ([LaTeX source](paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.tex))  
  *Why Modular Residue-Profile Budgets Hit the "One-Profile vs. Three-Profile" Wall in Collatz — and How Coercive Adelic Ghost-Carry Potentials Break It.*
- **[28-Theorem Architecture & Audit Blueprint](docs/collatz_carry_horizon_shtuka_blueprint.md)**

![Stage 24: 70.37-Trillion (2^46) Zero-Unsafe Rust Proof, Drift-Tube Localization & Chiral Bilinear Duality](figures/Collatz_Stage24_70Trillion_DriftTube_and_Chiral_Mirror.png)

---

## Key Machine-Verified Results (Monograph v10)

Every theorem is proved algebraically, audited against the **Three-System Adversarial Litmus Test** ($3n+1$ vs. $3n-1$ vs. $5n+1$), and machine-verified inside a zero-dependency `#![forbid(unsafe_code)]` Rust crate ([`rust-verifier/`](rust-verifier/)) paired with 85-to-130 digit arbitrary-precision Python audits:

1. **Zero-Sum Shtuka Gauges & Carry-Free Bond-Dimension-$(S+1)$ MPS Contraction (Theorems 1–4):**
   - Weyl-certified $L^2$ operator-norm contraction $\|D_\theta^{-1} L_{k,s} D_\theta\|_2 = \frac{3^s}{2^{1+s}-1} < 1$ for $s \in (0, 1)$ (`0.954774` at $s = 0.25$), while $\mathbb{Z}_2 \cap \mathbb{Q}_{<0}$ ghost cycles force $\|\theta_k\|_\infty \gtrsim c k$ for any pure $2$-adic budget.
   - Exact zero-truncation $O(S^2)$ MPS contraction of the $2^S$-point Fourier transform $\widehat{\mathbf{1}_{B_S}}(\xi)$ (evaluated out to $2^{240} \approx 1.76 \times 10^{72}$ residue classes), **Free-Halving Spectral Zeros** across $1 - \log_3 2 \approx 36.91\%$ of depths, and exact modular reflection $B_S^{(3n-1)} \equiv -B_S^{(3n+1)} \pmod{2^S}$ proving that *no magnitude-only Fourier or translation-invariant $L^{2p}$ moment bound can ever prove Collatz*.
2. **Self-Contained Exponential-Horizon Rhin–Ballot Bridge & Cycle Exclusion (Theorems 5–10):**
   - Pure-integer `u128`/`i128` 30-digit Diophantine interval scan of $1 \le t \le 301{,}993$ ($N_{\min} \le 7{,}216{,}102{,}493 < 10^{10} < 2^{34}$) + Rhin's linear-forms-in-logarithms bound, establishing $n \notin B_S \implies \tau_{\mathrm{glide}}(n) \le S$ unconditionally for all $n > 10^{10}$ and $1 \le S \le S_{\max}(L(n)) = \max\big(301{,}993, \lfloor 2^{(L(n) - 8.25425)/14.3}\rfloor\big)$, and excluding all non-trivial positive cycles of compressed length $P < 301{,}994$.
   - Symbolic $2$-adic dominance identity $\mathrm{cert}(k) \equiv 2^{k-1} - |B_k|$ (`96.5837%` certified at $k = 24$), unconditional dyadic-block $L^1$/$L^2$ carry-spin decoupling ($25L, 40L, 44L$), $\Theta(1)$ Cosine–Sine Plancherel non-decay barrier, and exact bidirectional $3$-adic short-arc duality.
3. **$2\text{D}$ Chiral Carry Lattice, Farkas Budget-Wall Duality, & Coercive Ghost Potentials (Theorems 11–15):**
   - Spacewise $\{0,1,2\}$ carry-lattice tensor network with top-front Markov convergence to the Benford limit $\log_3 2$ (pre-asymptotic rate $O(9^{-w})$ across $1 \le w \le 7$), universal base-$3$ carry–parity coboundary $2 s_3(T_{\mathrm{bit}}(x)) - s_3(x) \equiv 2 B(x) + 3\epsilon(x)$, Farkas LP duality proof of the $(2;1,4)$ residue-budget trap, global constant-horizon no-go $\sup \Delta_M V / M \ge \log_2(3/2)$, and parameter-free coercive universal ghost potential $\mathcal{G}_P(x) \ge 0$.
4. **$70.37$-Trillion ($2^{46}$) Zero-`unsafe` Rust Proof of Conjecture 7.1 for $1 \le L \le 46$:**
   - Zero-allocation streaming parallel `mod 2^36` DFS tree sieve (`98.4642%` fast-dropped) with exact `mod 16` four-step affine lookahead and an L1d-resident `128 KB` `15`-bit jump table (cross-checked bit-for-bit across $12.88$ billion integers against `mod 2^24`) verifies **all $1 \le n \le 2^{46} = 70{,}368{,}744{,}177{,}664$** in `1,022.27s`, proving $\max_{2 \le n < 2^{46}} \tau_{\mathrm{glide}}(n) = 712 < 1{,}150 = 25 \times 46$ and rediscovering from scratch the OEIS `A060412` / `A060413` $31.84$-trillion global record dropping-time champion `31,835,572,457,967` at $L = 45$ ([`rust_formal_verification_report.json`](rust_formal_verification_report.json)).
5. **Post-Horizon Cushion-Fibered MPS, Cross-Radix Complementarity, Drift-Tube Localization, & Chiral Bilinear Duality (Theorems 16–28):**
   - Proves $> 99.596\%$ immediate pre-horizon extinction for every shell $L \ge 47$, linear preimage diameter ($\mu \equiv 1$ on $B_{29}$), $120$-bit Dirichlet–MPS post-horizon resolvent (`RMS = 3.27e-17`), ultrametric–Archimedean cross-radix uncertainty $R_{\mathrm{wrap}} \cdot 2^j \ge 3^{m-b}$, unconditional annihilation of **$\ge 69{,}189$ initial post-horizon valuation shells** ($\mu_{\mathrm{cut}} = 0.230$, plunging double-exponentially as $\exp(-c \cdot 2^{L/14.3})$ for $L \ge 270$), **Asymmetric Sub-Gaussian Drift-Tube Localization** (confining all deep-shell mass to a $3$-bit conditional altitude sandwich around $L + 0.20752(S - M)$ up to $< 0.044 e^{-A}$), **Chiral Post-Horizon Mirror Duality** ($B_3(x_-) \equiv B_3(x_+)$ and deep-shell pointwise bilinear $L^1$ lower bound $\ge 17 - 10^{-782}$), and **Exact Left-Eigenvector Scalar Sub-Gaussian Base-$3$ Carry-Charge MGF** ($\mathrm{Var}(Q_3) \equiv \frac{8}{3}W_3 - \frac{29}{12}$).

![Stage 23: Exponential-Horizon High-Valuation Shell Annihilation & Double-Exponential Collapse](figures/Collatz_Stage23_17Trillion_and_Exponential_Horizon_Annihilation.png)

### Exact Remaining Open Analytic Step ($L \ge 47$)

By Theorems 5, 25, and 26, for every shell $L \ge 47$, $|\mathcal{S}_L \cap B_{S_{\max}(L)}| \in \mathbb{Z}_{\ge 0}$ has main term $< 10^{-4{,}214}$, its first $\ge 69{,}189$ post-horizon valuation shells unconditionally bounded by $< 1.1 \times 10^{-6}$, and 100% of out-of-tube phase space bounded by $< 0.044 e^{-A}$. Theorems 27 and 28 prove unconditionally that pointwise bilinear $L^1$-modulus bounds, $H = \pm 1$ cosine/sine splits, unsigned $3$-adic/Diophantine distance bounds, and single-time base-$3$ MGF bounds cannot close the remaining deep-shell signed sum $\big|\sum_{M > 0.230\, S_{\max}(L)}^{S_{\max}(L)} D_M^{\mathrm{tube}}(\mathcal{S}_L; A)\big| < 1/2$ without proving **multi-step deterministic cross-radix carry decorrelation** across $\Omega(W_3)$ iterates inside the critical drift tube (or bounding cumulative $2$-adic re-entry valuations across rational ghost-basin switches), which remains an open problem in analytic number theory.

---

## Reproducing the Paper & Formal Verification

### 1. Build Both PDFs from Source (`make paper`)
Requires TeX Live (`pdflatex`):
```bash
make paper
```
Outputs `paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf` and `paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.pdf`.

### 2. Run the `#![forbid(unsafe_code)]` Rust Formal Verifier
- **Fast Algebraic, Drift-Tube & Chiral-Mirror Suites (~10s, 17 suites):**
  ```bash
  make verify-fast
  ```
- **Full `19/19` Suite Including All $1 \le n \le 2^{46} = 70.37\text{ Trillion}$ (~17 min on Apple Silicon):**
  ```bash
  make verify-full
  ```
  Writes certified machine output to [`rust_formal_verification_report.json`](rust_formal_verification_report.json).

### 3. Zenodo Archival DOI Readiness
[`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json) are pre-configured at the repository root so toggling `EPAGOGE/collatz-horizon-lab` in Zenodo's GitHub integration and publishing a GitHub Release automatically mints an immutable archival DOI.

---

## License

Copyright © 2026 **Justin T. Hill · EPAGOGE Research**.
- **Software, Zero-`unsafe` Rust Verifier & Audit Scripts (`rust-verifier/`, `*.py`, `Makefile`):** Licensed under [Apache-2.0](LICENSE).
- **Monograph v10, Companion Technical Note, Blueprint & Figures (`paper/`, `docs/`, `figures/`):** Licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (see [LICENSE](LICENSE)).
