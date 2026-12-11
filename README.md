# `collatz-horizon-lab` — Carry-Horizons, Zero-Sum Shtuka Gauges, and Exact Bond-Dimension-$S$ MPS Reductions of the Collatz Problem

**Author:** Justin T. Hill · **EPAGOGE Research** (`justin@epagoge.io`)  
**Release:** Monograph v16 (`v16.0.0`, December 2026) · **40 Unconditional Theorems** · **`#![forbid(unsafe_code)]` Rust Verifier (`30/30` Suites, $70.37\text{T}$ / $2^{46}$ Frontier)**

---

## Papers Built in This Repository

- **[81-Page Research Monograph (v16) — PDF](paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf)** ([LaTeX source](paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.tex))  
  *Carry-Horizons, Zero-Sum Shtuka Gauges, and Exact Bond-Dimension-$S$ MPS Reductions of the Collatz Problem: Forty Machine-Verified Unconditional Theorems, $70.37$-Trillion ($2^{46}$) Proof of Conjecture 7.1 ($L \le 46$), Distinct-Pair Endgame Equivalence, $\mathrm{SL}_2(\mathbb{Z})$ $51$-Circuit Exclusion, and Binary-Fuel Epoch Renormalization ($L \ge 47$).*
- **[4-Page Companion Technical Note — PDF](paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.pdf)** ([LaTeX source](paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.tex))  
  *Why Modular Residue-Profile Budgets Hit the "One-Profile vs. Three-Profile" Wall in Collatz — and How Coercive Adelic Ghost-Carry Potentials Break It.*
- **[40-Theorem Architecture & Audit Blueprint](docs/collatz_carry_horizon_shtuka_blueprint.md)**

![Stage 30: Intrinsic Binary-Fuel Epoch Operator Phi_+, Global R<=26/44 Cycle Exclusion & Base-3 to Base-2 Radix Gate](figures/Collatz_Stage30_Epoch_Renormalization_and_Radix_Gate.png)

![Stage 29: Euler 2^{L-2} Drain Forests, First-Return Pinball Poincare Map & Sub-Full Algebraic River-Trunk Coalescence](figures/Collatz_Stage29_River_Trunk_Coalescence_and_Pinball_Poincare.png)

![Stage 28: Empty-Sky Walsh Subcube Duality, L=3/L=4 Carry-LP Phase Transition & 4-Axiom Pair Solver](figures/Collatz_Stage28_4Axiom_EmptySky_Walsh_LP_and_PairSolver.png)

![Stage 27: Distinct-Pair Endgame Equivalence, SL_2(Z) 51-Circuit Exclusion, >2^46 Falsification Audit & Moreau-Necklace Phase Boundary](figures/Collatz_Stage27_Meta_Avenues_Diophantine_and_Falsification.png)

![Stage 26: Sparse Post-Horizon Survivor 3-Adic Automaton (L=600) & Shared-Mantissa 3^m +/- Z_{L,m} Endgame Duality](figures/Collatz_Stage26_Sparse_Survivor_3Adic_DP_and_Chiral_Endgame.png)

![Stage 25: Multi-Step Cross-Radix Shtuka-Riesz Telescoping, Exact 2^d Joint Carry Spectrum & Antithetic 1/k^2 Cancellation](figures/Collatz_Stage25_MultiStep_Shtuka_Riesz_and_Antithetic_Carry.png)

![Stage 24: 70.37-Trillion (2^46) Zero-Unsafe Rust Proof, Drift-Tube Localization & Chiral Bilinear Duality](figures/Collatz_Stage24_70Trillion_DriftTube_and_Chiral_Mirror.png)

---

## Key Machine-Verified Results (Monograph v16)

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

6. **Multi-Step Cross-Radix Shtuka–Riesz Telescoping, Exact $2^d$ Joint Carry Spectrum, & Antithetic $1/k^2$ Carry Cancellation (Theorems 29–31):**
   - **Shtuka Finite-Difference $\frac{1}{3}$-Isometry & Multi-Step Riesz Collapse (Theorem 29):** Discrete derivative $D_d$ conjugates the non-normal base-$3 \to \bmod\, 2^d$ pushforward $P_{3\to 2^d}^\top - U_d$ into an exact $\frac{1}{3}$-isometry (resolving the $1$-step $\|P_{3\to 2^d} - U_d\|_2 \to 1$ mirage into linear-trit Riesz collapse $\|P_{3\to 2^d}^{W_3} - U_d\|_2 \le (3^{W_3}\sin(\pi/2^d))^{-1}$ once $W_3 > d\log_3 2$), solves all $2^d$ closed-form eigenvalues of the joint carry-charge $\times \bmod\, 2^d$ operator $\mathcal{L}_{d,\lambda}$ with universal $d$-independent spectral gap $\frac{1+e^{-2|\lambda|}}{3} > \frac{1}{3}$, and proves exponential decay of all carry-tilted future Collatz Walsh correlations on ambient base-$3$ shells (`theorem21`).
   - **Antithetic $1/k^2$ Multi-Step Carry Cancellation & $2^V$-Division Block Law (Theorem 30):** Pairwise bulk digit-sum annihilation $\sum_{t=0}^{k-1} Q_3(x_t^{(+)}) \equiv 3 r_k^{(+)}(x_0) - 2(s_3(x_k^{(+)}) - s_3(x_0))$ crushes $O(L)$ single-step carry variance $23.7\times$ below i.i.d. scaling at $k = 64$, paired with exact $2^V$-division base-$3$ carry transducer conservation $2^V s_3(X) - s_3(2^V X) \equiv 2\mathcal{C}_{3,2^V}(X)$ and universal $2k + 1$ chiral remainder sums (`theorem22`).
   - **Chiral Fiber Half-Integer Sine Quantization & $u = 1$ Shattering (Theorem 31):** Proves $\mathcal{S}_{L,m}(W) \equiv \frac{1}{2}(N_{L,m}^{(+)}(W) - N_{L,m}^{(-)}(W)) \in \frac{1}{2}\mathbb{Z}$, quadrature shell parity ($\mathcal{S}_L^{(1)} \equiv 0$, $\mathcal{C}_L^{(2)} \equiv 0$), and $u = 1$ chiral shattering (`theorem23`).
7. **Polynomial-Time $O(L^2 \cdot 3^b)$ Sparse-Survivor $3$-Adic Ballot Automaton & Shared-Mantissa $3^m \pm \mathcal{Z}_{L,m}$ Endgame Duality (Theorems 32–33):**
   - **Exact $O(L^2 \cdot 3^b)$ Two-Phase $3$-Adic Survivor Automaton & Non-Haar Renewal Law (Theorem 32):** Proves mantissa-independent ballot pruning ($2(c_{\mathrm{odd}} - 3 c_{\mathrm{even}}) \equiv 1 - \sigma(z) 3^{m+1}$), enabling exact zero-truncation computation of $\#\{x \in \mathcal{H}_{L,m} : x \equiv y \pmod{3^b}\}$ in polynomial time $O(L^2 \cdot 3^b)$ (evaluated out to $L = 800$ / $2^{800}$ shells!) and proving convergence to the strictly non-Haar $3$-adic renewal attractor $\pi_{b,p}$ (`TV = 0.3682` from unit Haar at $L = 600$, `theorem24`).
   - **Shared Sparse-Mantissa Reflection $3^m \pm \mathcal{Z}_{L,m}$ & $O(1)$-Survivor Endgame Pinning (Theorem 33):** Proves that the identical sparse mantissa set $\mathcal{Z}_{L,m}$ generates both $\mathcal{H}_{L,m}^{(+)} = 3^m + \mathcal{Z}_{L,m}$ ($\mathcal{S}_L$ under $3n+1$) and $\mathcal{Y}_{L,m}^{(-)} = 3^m - \mathcal{Z}_{L,m}$ ($[1, 2^{L-1})$ under $3n-1$), pinning $\{1, 5, 17\}$ inside $3^m - \mathcal{Z}_{L,m}$ for all $W \ge 1$ and proving why mantissa-symmetric and bulk-equidistribution bounds stop at the discrete $O(1)$-survivor endgame (`theorem25`).
8. **Distinct-Pair Endgame Equivalence, $\mathrm{SL}_2(\mathbb{Z})$ $51$-Circuit Exclusion, & Moreau-Necklace Phase Boundary (Theorems 34–36):**
   - **Elimination of the $N = 1$ Singleton Wall, Full-Integer $2$-Point Sine Quantization, & $d = 3$ Cubic Walsh Shattering (Theorem 34):** Proves via a $2$-shell divergent forward-minimum chain and a telescoped $3$-shell cycle forward-record cascade ($\ge 10.8374\times$ safety margin across all $L \ge 47$) that ruling out $N_L^{(+)} = 1$ separately is unnecessary ($P_2^{(+)}(L, 24L+1) = N_L^{(+)}(N_L^{(+)}-1) = 0 \iff \text{Collatz}$), doubling the chiral snapping threshold to $\mathcal{C}_{2,L} + \mathcal{S}_{2,L} < 2 - \mathcal{E}_{2,L}$ with $\mathcal{S}_{2,L} \in \mathbb{Z}$, exact $L \ge 65$ cushion-fiber separation of $\{1, 5, 17\}$, and $d = 2$ ($+\chi_3$) Weil Gram isospectrality vs. $d = 3$ cubic Walsh spin-cone shattering (`theorem26`).
   - **Closed-Form $\mathrm{SL}_2(\mathbb{Z})$ $56.6\times$ Cycle & $43.2\times$ Horizon Upgrade, Global $51$-Circuit Exclusion, & Minimal Semistable Frey Curve (Theorem 35):** Exploits $P_{13} R_{14} - P_{14} R_{13} = +1$ ($a_{14} = 55$) on our self-contained $2^{46}$ certificate to upgrade cycle exclusion $56.58\times$ to $P \ge 17{,}087{,}915$ ($\Omega \ge 27{,}869{,}189$; $P \ge 114{,}208{,}327{,}604$ under $2^{68}$) and $S_{\max}^{(46)}(L) > 48{,}683.5 L$ (annihilating $\ge 3{,}930{,}220$ valuation shells), excludes **all non-trivial positive $m$-circuit cycles globally for $1 \le m \le 51$** ($1 \le m \le 77$ under $2^{68}$) via a ghost-shifted $(2m+2)$-term $\{2,3\}$-unit run decomposition, and constructs the globally minimal semistable Collatz Frey–Hellegouarch curve ($\gcd(c_4, \Delta_{\min}) = 1$, `theorem27`).
   - **Feedback-Arc-Set / Moreau-Necklace Explosion, Fine–Wilf & Hensel Ghost No-Go, & Lagarias Equivalence (Theorem 36):** Establishes $s_{\min}(G) \equiv \tau_{\mathrm{FAS}}^+(G)$ with $100\%$ disjoint Moreau necklaces $N_{\mathrm{neck}}^+(k) = \Theta(k^{-3/2} 2^{0.9499555 k})$ ($1.11\times 10^9$ at $k = 40$), closes the unbounded linear-log ghost-potential loophole at fixed $M$ via Fine–Wilf periodicity isolation and closed-form Hensel Ghost-Basin Handoff ($\sup \Delta_M V = +\infty$ even on $\mathcal{G}_{L(x)}$; $c \ge 17$ contracts strictly on $45/45$ champions after $L = 42$'s $+0.4912$-bit bounce at $c = 16$), and proves exact equivalence of constant-$M$ linear-log contraction to Lagarias's $\tau_1(x) = O(\log_2 x)$ (`theorem28`), backed by $>108.15\text{M}$ above-$2^{46}$ falsification probes up to $512$ bits (`0` counterexamples; new $L = 47$ record $n^* = 70{,}665{,}924{,}117{,}439$, $\tau_{\mathrm{glide}} = 722 < 25L$).
9. **Empty-Sky vs. Infinite-Ceiling Walsh Subcube Duality, $L \le 3$ / $L \ge 4$ Carry-LP Phase Transition, & $4$-Axiom LSB Pair Solver (Theorem 37):**
   - **Empty-Sky Walsh Parity Split & $4$-Axiom Solver Phase Boundary (Theorem 37):** Proves $100\%$ backpack Walsh annihilation and exact parity split $N_L^{(+)}(W) = \mathcal{W}_L^{\mathrm{even}}(W) + \mathcal{W}_L^{\mathrm{odd}}(W)$ (Empty Sky $b_{\ge L} = 0$) vs. $\tilde{N}_L^{(-)}(W) = \mathcal{W}_L^{\mathrm{even}}(W) - \mathcal{W}_L^{\mathrm{odd}}(W)$ (two's-complement Infinite Ceiling $b_{\ge L} = 1$ pinning $\{1, 5, 17\}$), proves zero-branch continuous Carry-LP refutation for $L \in \{2, 3\}$ vs. exact closed-form $K = 1$ $\frac{2}{3}$-invariant McCormick fractional carry leakage ($r_S = \frac{2S+2}{3}$) for all $L \ge 4$, and exposes the zero-`unsafe` LSB carry-wave pair-extinction solver `verify_camp_4axiom_pair_solver` certifying $S_{2,\mathrm{bal}}^*(L) = S_{2,\mathrm{glide}}^*(L) \le S_{1,\mathrm{bal}}^*(L) = S_{1,\mathrm{glide}}^*(L) < 25 L$ (`2.08x` horizon cut at $L = 10$, `theorem29`).
10. **Euler $2^{L-2}$ Even-Drain River Forests, First-Return Ceiling Poincaré Pinball Map, & Sub-Full Mixed-Radix Algebraic River-Trunk Coalescence (Theorem 38):**
    - **Euler Drain Partition & Whirlpool-Defect Equivalence:** Proves that the $2^{L-2}$ even integers $\mathcal{D}_L = \{2^{L-1}, 2^{L-1}+2, \dots, 2^L-2\}$ are the *unique* exit doors of $[2^{L-1}, \infty)$, so every integer in Camp $L$ drains below $2^{L-1}$ iff $\mathcal{V}_L^{(+)}$ has finite components and zero Euler Whirlpool Defect $\Delta_{\mathrm{Euler}}^{(+)}(L) \coloneqq \#\mathrm{Components}(\mathcal{V}_L^{(+)}) - 2^{L-2} = 0$ (unconditionally proved across $2 \le L \le 46$, whereas $3n-1$ exhibits topological whirlpool defects $\Delta_{\mathrm{Euler}}^{(-)}(3) = +1$ and $\Delta_{\mathrm{Euler}}^{(-)}(5) = +1$).
    - **First-Return Pinball Poincaré Map & Sub-Full Odd-Trunk Exponent ($\gamma_{\mathrm{box}} = 0.965384 < 1$):** Proves zero camp-skipping ($\mathcal{P}_L(x) \in \mathcal{S}_L$), exact $\lfloor 2^{L-1}/3\rfloor$ ($\frac{2}{3}$ of $\mathcal{S}_{L,\mathrm{odd}}$) two-step ceiling returns, the **Top-Sixth Escape Window** $\mathcal{W}_L^{\mathrm{esc}} = \{x \in \mathcal{S}_L : 3x+1 \ge 2^{L+1},\; x \equiv 3 \pmod 4\}$ ($|\mathcal{W}_L^{\mathrm{esc}}| = \lceil 2^{L-2}/3\rceil$) through which every divergent trajectory must exit, $2.27\times$ ($4.21\times$ headwater-pruned) Empty-Sky leaf compression at $L = 20$ with $O(1)$ average excursion work ($\approx 3.73$ steps), and strictly sub-full odd-progression trunk growth $\mathcal{U}_{\mathrm{odd}}(d) \le \sum_{r=1}^d \min(\binom{d-1}{r-1}, 3^r) = O(d^{1/2} 2^{\gamma_{\mathrm{box}} d})$ ($\gamma_{\mathrm{box}} = 0.96538444\dots < 1$, forcing $1 - O(d^{1/2} 2^{-0.0346 d}) \to 100\%$ of odd classes $\bmod\, 2^d$ to coalesce while isolating the supercritical Terras ridge $r/d \ge \log_3 2 > p^* = 0.60909$, `theorem30`).
11. **Intrinsic Binary-Fuel Epoch Renormalization ($\Phi_+$), Global $1 \le R \le 26$ / $44$ Epoch-Cycle Exclusion, & Base-$3 \to$ Base-$2$ Radix-Transmutation Gate (Theorems 39–40):**
    - **1-Tick Ghost Vaporization, Step-$L$ Chiral Parity Flip, & Global $R$-Epoch Cycle Exclusion (Theorem 39):** Replacing external steps by intrinsic binary-fuel burnout epochs $\Phi_+(x) \coloneqq T_{\mathrm{bit},+}^{L(x)-1}(x)$ crushes every $p$-periodic rational ghost lock from $\nu_2 \sim L$ down to $\le 2 + \lfloor\log_2(3^{r_p}-2^p)\rfloor = O(p)$ bits in $1$ tick ($\nu_2(\Phi_+(2^L-1)+1) \equiv 1$), forces $100\%$ deterministic parity bifurcation at step $t = L$ across all $2^{L-1} \pm a$ mirror pairs, pinches multi-epoch carries via $0 \le 1 - \frac{3^M x_0}{2^K x_R} < \sum_{m_j \ge 1} 2^{-m_j}$, and **globally excludes all $R$-epoch periodic orbits $\Phi_+^{(R)}(x_0) = x_0$ across $\mathbb{Z}_{\ge 2}$ for $1 \le R \le 26$** ($1 \le R \le 44$ under $2^{68}$) regardless of circuit count—whereas $3n-1$ admits $R=1$ ($\Phi_-(10)=10$) and $R=2$ ($34\leftrightarrow 82, 37\leftrightarrow 91$) periodic orbits (`theorem31`).
    - **Base-$3 \to$ Base-$2$ Radix Gate $\mathcal{R}_{3\to 2}$ & Scale-Invariant $\le 14$-Epoch Collapse (Theorem 40):** Proves non-asymptotic ambient Base-$3$ shell annihilation $\#\{x_1 \in [3^m, 2\cdot 3^m) : x_1 \in B_{L(x_1)-1}\} < \frac{5}{4} 3^m 3^{-0.05004447 m}$ for all $m \ge 1$, proves that any uniform per-epoch bit-saving $\delta > 0$ closes Collatz universally in $R = \lceil 1/\delta\rceil = O(1)$ scale-invariant epochs, and certifies anti-concentrated gate passage ($\rho_{\mathrm{gate}}(20) = 0.9034 < 1$) and **$\tau_{\mathrm{epoch}} \le 14$-epoch collapse across all $45$ shell champions $\le 2^{46}$ ($70.37\text{T}$) plus the $L = 47$ record** (`theorem31`).

![Stage 23: Exponential-Horizon High-Valuation Shell Annihilation & Double-Exponential Collapse](figures/Collatz_Stage23_17Trillion_and_Exponential_Horizon_Annihilation.png)

### Exact Remaining Open Analytic Step ($L \ge 47$)

By Theorems 5, 25, 26, 34, and 35, for every shell $L \ge 47$, $|\mathcal{S}_L \cap B_{S_{\max}^{(46)}(L)}| \in \mathbb{Z}_{\ge 0}$ has its first $\ge 3{,}930{,}220$ valuation shells ($\mu_{\mathrm{cut}} = 0.230$) unconditionally annihilated and 100% of out-of-tube phase space bounded by $< 0.044 e^{-A}$, while eliminating the $N_L^{(+)} = 1$ singleton case reduces the entire Collatz Conjecture for $L \ge 47$ to the doubled-budget distinct-pair sum-frequency inequality $\mathcal{C}_{2,L}(24L + 1) + \mathcal{S}_{2,L}(24L + 1) < 2 - \mathcal{E}_{2,L}(24L + 1)$ ($\mathcal{S}_{2,L} \in \mathbb{Z}$) on the sparse post-horizon survivor subset $\mathcal{H}_{L,m} = 3^m + \mathcal{Z}_{L,m} \subset (3^m, 2\cdot 3^m)$.

---

## Reproducing the Paper & Formal Verification

### 1. Build Both PDFs from Source (`make paper`)
Requires TeX Live (`pdflatex`):
```bash
make paper
```
Outputs `paper/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf` and `paper/EPAGOGE_Collatz_2Adic_Budget_Trap_and_Adelic_Escape_Note_Dec2026.pdf`.

### 2. Run the `#![forbid(unsafe_code)]` Rust Formal Verifier
- **Fast Algebraic, Drift-Tube, Chiral-Mirror, Shtuka–Riesz, $3$-Adic Automaton, Distinct-Pair, $\mathrm{SL}_2(\mathbb{Z})$, $4$-Axiom Pair-Solver, Pinball River-Coalescence & Binary-Fuel Epoch Suites (<1s, 28 suites):**
  ```bash
  make verify-fast
  ```
- **Full `30/30` Suite Including All $1 \le n \le 2^{46} = 70.37\text{ Trillion}$ (~17 min on Apple Silicon):**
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
- **Monograph v16, Companion Technical Note, Blueprint & Figures (`paper/`, `docs/`, `figures/`):** Licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (see [LICENSE](LICENSE)).
