# The EPAGOGE Collatz Carry-Horizon & Cross-Radix Torus Program: Executive Fast-Skim Synthesis (Volumes I & II)

**Justin T. Hill**  
*EPAGOGE Research* (`justin@epagoge.io`)  
December 2026

---

## Abstract

This executive companion paper provides a high-signal, fast-skim roadmap and unified mathematical reference across **both full monographs** (**88 unconditionally proved theorems & propositions in total**) of the EPAGOGE Collatz research program:
- **Volume I (`Carry-Horizon Shtuka Monograph`, Sections 2–25, 48 unconditional theorems & propositions + `#![forbid(unsafe_code)]` $2^{46} = 70.37\text{T}$ Rust verification suite):** [EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf](file:///Users/epagogellc/.gemini/antigravity/brain/f467cd3b-305d-4ea5-9707-8b3a299eb359/EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf)
- **Volume II (`Cross-Radix Torus & Squaring-Tower Monograph`, Parts I–VI, 40 unconditional theorems + $1.55\text{B}$-mode Big-Torus, $54.63\text{M}$-pattern / $41.4\text{B}$-pair carry & $158.5\text{M}$-bit Rust verification suites):** [EPAGOGE_Cross_Radix_Torus_and_Squaring_Tower_Theorems_Dec2026.pdf](file:///Users/epagogellc/.gemini/antigravity/brain/f467cd3b-305d-4ea5-9707-8b3a299eb359/EPAGOGE_Cross_Radix_Torus_and_Squaring_Tower_Theorems_Dec2026.pdf)

Every claim is cross-indexed directly to `[Vol. I, Thm X.Y]` or `[Vol. II, Thm Z]` (with a complete 88-entry lookup directory in Section 6) so a reader or referee can skim the entire program in 15 minutes and jump immediately to the complete zero-gap proof and machine verifier for any theorem. Universal Collatz convergence for all $n \ge 1$ is **not** claimed; Section 5.4 states the exact remaining asymptotic analytic inequalities with complete mathematical transparency.

---

## 1. Bird's-Eye Architecture: How Volume I and Volume II Fit Together

Both volumes attack the same underlying physical mechanism—**multi-step carry interference across the coprime radix boundary between Base $2$ and Base $3$**—at two complementary renormalization clocks on odd binary shells $S_L := \{x \text{ odd} : 2^{L-1} < x < 2^L\}$:

| Dimension | Volume I (`Carry-Horizon Shtuka Monograph`) | Volume II (`Cross-Radix Torus & Squaring-Tower Monograph`) |
|---|---|---|
| **Primary Operator** | Compressed Terras step $T_{\mathrm{bit}}(x)$ & fixed-$(L-1)$-fuel **Epoch Map** $\Phi_+(x) := T_{\mathrm{bit},+}^{L(x)-1}(x)$ | Exact Syracuse **Horizon-Wall Map** $T_{\mathrm{wall}}(x_0)$ stopping at the first odd tick $R$ where cumulative $2$-divisions $\sum_{i=1}^R g_i = L + \mathrm{ov} \ge L$ |
| **Proved Theorem Count** | **48** unconditional (`46` Theorems + `2` Propositions, Secs 2–25) | **40** unconditional (Parts I–VI: `33` pure Zero-Baker + `7` with explicit effective/subspace clauses) |
| **Machine Frontier** | `#![forbid(unsafe_code)]` Rust proof of all $n \le 2^{46} = 70.37\text{T}$ (`33/33` test suites), $240$-bit MPS, $L \le 1{,}000$ Sturmian certifier | $2.15\text{B}$ odd-worm census ($< 2^{32}$), $W \le 64$ ($4.61\times 10^{18}$) $A^4$ solver, $158.5\text{M}$-bit $3^M$ NAF scan, $54.63\text{M}$ patterns / $41.4\text{B}$ pairs / $27.1\text{B}$ triples, $1.55\text{B}$-mode Big-Torus FFT |
| **Flagship Impossibility / Mirage-Breakers** | $3n-1$ Fourier magnitude reflection no-go (`Thm 4.1`), Farkas modular loop no-go (`Thm 9.1`), Hölder–Parseval $\ge 1$ barrier (`Thm 11.2`), $3^m \pm \mathcal{Z}_{L,m}$ shared-mantissa $\{1,5,17\}$ pinning (`Thm 18.2`) | $W \approx 650$ sublinear $O_K(\sqrt{W\log_2 W})$ squaring-tower crossover (`Thm 5`), $2^{+0.050045 L_1}$ $B=1$ Weyl barrier (`Thm 21`), Discrete-Atom IPR floor (`Thm 33`), 1D `HH` rearrangement barrier (`Thm 34`) |
| **Flagship Positive Contraction Laws** | $S_{\max}^{(46)}(L) > 48{,}683.5 L$ & $51$-circuit exclusion (`Thm 19.2`), $N(N-1)=0$ distinct-pair equivalence (`Thm 19.1`), all-$L \ge 47 \to \infty$ Two-Stage Sturmian–Cramér $< 0.4459|\mathcal{H}_L|$ (`Thm 25.2`) | $3^M$ NAF staircase exclusion (`Thms 6–8`), $100\%$ GoE (`Thm 11`), $9^{-m}$ Blackout (`Thm 13`), $n \le 7$ Sturmian ceiling (`Thm 16`), Punctured Dispersion `0.0980 E_diag` (`Thm 34`), $w=4$ `< 1`-worm Abel bound (`Thm 32`), Non-Monotone Ballot & Effective Bugeaud–Laurent (`Thms 39–40`) |

```mermaid
flowchart LR
    subgraph V1["Volume I: Fixed-Fuel Shtuka & Epoch Renormalization (48 Thms/Props)"]
        V1A["2-Adic Shtuka L^2 Contraction, O(S^2) MPS & 3n-1 Reflection No-Go (Secs 2-4)"]
        V1B["Doob Spin Martingale, 2^46 (70.37T) Rust Proof & 51-Circuit Exclusion (Secs 5-7, 15-16, 19)"]
        V1C["2D Carry Lattice, Farkas Loop No-Go & 3^m +/- Z_{L,m} Endgame Wall (Secs 8-14, 17-18)"]
        V1D["Epoch Map Phi_+, Koopman LTE Resonance & <0.4459 All-L Contraction (Secs 20-25)"]
        V1A --> V1B --> V1C --> V1D
    end

    subgraph V2["Volume II: Squaring-Tower, Horizon-Wall T_wall & Cross-Radix Torus (40 Thms)"]
        V2A["Part I (Thms 1-8): Squaring-Tower Tradeoff, W~650 Staircase & 3^M NAF Exclusion"]
        V2B["Part II (Thms 9-17): 100% GoE, 9^(-m) Blackout & Universal n<=7 Sturmian Ceiling"]
        V2C["Parts III-IV (Thms 18-26): CRT Torus O(L^2) DP, Depth Uncertainty & 1/sqrt(K0) Shift-RMS"]
        V2D["Parts V-VI (Thms 27-40): Coset Parseval, Z/QZ Completion, Carry Saturation, Ballot & Bugeaud-Laurent"]
        V2A --> V2B --> V2C --> V2D
    end

    V1D --> V2B
    V1C --> V2C
```

---

## 2. Fast-Skim Synthesis of Volume I (`Carry-Horizon Shtuka Monograph`)

### 2.1 Shtuka Gauges, Exact $O(S^2)$ MPS Fourier Transfer, & Why Naive Potentials Fail (`[Vol. I, Secs 2–4, 8–9]`)

1. **Zero-Sum Shtuka $L^2$ Contraction vs. $2$-Adic Ghosts (`[Vol. I, Thm 2.1 & Prop 2.3]`):**  
   Under a zero-sum coboundary gauge $\theta_k$, the tilted mod-$2^k$ Syracuse operator contracts in exact $L^2$ norm to $\|D_\theta^{-1} L_{k,s} D_\theta\|_2 = \frac{3^s}{2^{1+s}-1} < 1$ for every $s \in (0, 1)$ ($\min \approx 0.946505$ at $s^* \approx 0.4380$; $5n+1$ diverges at $1.0844 > 1$). However, expanding negative-rational cycles in $\mathbb{Z}_2 \cap \mathbb{Q}_{<0}$ ($-1$, $-5 \leftrightarrow -7$, $-19/11$, $-65/17$) force $\|\theta_k\|_\infty \gtrsim c k \to \infty$ for every pure $2$-adic potential.
2. **Farkas Modular Loop No-Go & Coercive Universal Ghost Potential (`[Vol. I, Thms 9.1, 9.2, & 19.3]`):**  
   By Karp–Farkas LP duality on the mod-$2^k$ profile graph (even after deleting $-1$, leaving e.g. $7 \to 27 \to 9 \to 7 \pmod{32}$), *every* bounded residue budget $V(x) = \log_2 x + \Phi(x)$ with constant lookahead $M$ satisfies $\sup_{x \ge 2} \Delta_M V(x)/M \ge \log_2(3/2) > 0$. Constant-$M$ linear-log ghost potentials are equivalent to Lagarias's $\tau_1(x) = O(\log_2 x)$ (`[Vol. I, Thm 19.3]`), whereas proportional lookahead $M(x) = \lceil c L(x) \rceil$ ($c \ge 17$) restores global coercivity via $2^p N_p(T_{\mathrm{bit}}^p(x)) = 3^{r_p} N_p(x)$.
3. **Carry-Free $O(S^2)$ MPS Fourier Recursion & The $3n - 1$ Reflection Barrier (`[Vol. I, Thms 3.1, 4.1, & 11.2]`):**  
   Inverting $T_{\mathrm{bit}}$ on $\mathbb{Z}/2^S\mathbb{Z}$ gives the carry-free $2$-adic parity bijection $x(\boldsymbol{\epsilon}) \equiv -\sum_{t=0}^{S-1} \epsilon_t 2^t 3^{-(r_t + 1)} \pmod{2^S}$, contracting the $2^S$-point Fourier transform $\widehat{\mathbf{1}_{B_S}}(\xi)$ of the Terras glide-bad set $B_S$ with **zero truncation** in $O(S^2)$ operations (evaluated out to $2^{240}$) and annihilating all odd modes $\xi$ on density $1 - \log_3 2 \approx 36.91\%$ of depths. Crucially, $B_S^{(3n-1)} \equiv -B_S^{(3n+1)} \pmod{2^S}$ forces $|\widehat{\mathbf{1}_{B_S^{(3n-1)}}}(\xi)| \equiv |\widehat{\mathbf{1}_{B_S^{(3n+1)}}}(\xi)|$ (`[Vol. I, Thm 4.1]`): **no argument depending only on Fourier magnitudes $|\widehat{\mathbf{1}_{B_S}}|$ or Hölder–Parseval norms (`[Vol. I, Thm 11.2]`) can ever prove Collatz**, because $3n - 1$ has positive cycles $\{5, 7\}$ and $\{17, \dots\}$.
4. **Chiral $2\mathrm{D}$ Carry Lattice & Base-$3$ Digit-Sum Coboundary (`[Vol. I, Thms 8.1, 8.2, 13.2, & 16.3]`):**  
   Spacewise contraction obeys the zero-wraparound box bound $0 \le T_{\mathrm{bit}}^S(x_0) \le 3^{r_S(x_0)} - 1$, the universal base-$3$ digit-sum coboundary $2 s_3(T_{\mathrm{bit}}(x)) - s_3(x) = 2 B(x) + 3\epsilon(x)$ (yielding closed-cycle conservation $\sum(s_3 - 2B) = 3r$), and an exact scalar sub-Gaussian carry-charge MGF of variance $\frac{8}{3}W_3 - \frac{29}{12}$.

---

### 2.2 The $2^{46}$ ($70.37\text{T}$) Zero-Unsafe Frontier, Horizon Annihilation, & $51$-Circuit Exclusion (`[Vol. I, Secs 5–7, 10, 15–16, 19]`)

1. **Doob Carry-Spin Martingale & $2^{46}$ Machine Proof (`[Vol. I, Thm 5.1, Prop 5.2, Thm 7.3, Sec 16]`):**  
   Short-interval glide survival decomposes without Fourier transforms into $|[1, 2^L) \cap B_S| = \mathcal{E}_{\mathrm{base}}(L, S) + \mathcal{M}_0(L, S)$ with optional-stopping Chernoff decay $|B_S|/2^S \le (\log_3 2)^2 2^{-S D_{\mathrm{KL}}(\log_3 2 \| 1/2)}$, where
   $$D_{\mathrm{KL}}\!\left(\log_3 2 \,\middle\|\, \tfrac{1}{2}\right) \;=\; 1 - H_2(\log_3 2) \;=\; \mathbf{0.0500444728\dots}, \qquad D_{\mathrm{KL}}^{-1} \;=\; \mathbf{19.98222668\dots}$$
   A standalone `#![forbid(unsafe_code)]` streaming Rust DFS prover certifies **all $1 \le n \le 2^{46} = 70{,}368{,}744{,}177{,}664$** ($\max \tau_{\mathrm{glide}} = 712 < 1{,}150$ at OEIS `A060412` record $31{,}835{,}572{,}457{,}967$), proving linear-horizon Doob decoupling (`[Vol. I, Conj 7.1]`) unconditionally for all $1 \le L \le 46$ and $> 99.5960\%$ single-shell pre-horizon extinction on $L = 47$ (`[Vol. I, Thm 10.1]`).
2. **$\mathrm{SL}_2(\mathbb{Z})$ $56.58\times$ Cycle Upgrade & Global $51$-Circuit Exclusion (`[Vol. I, Thms 6.1, 6.2, & 19.2]`):**  
   Combining the $2^{46}$ certificate with $\det\binom{P_{13}\;P_{14}}{R_{13}\;R_{14}} = +1$ ($a_{14} = 55$) and Rhin's irrationality measure upgrades the Ballot-to-glide bridge to $S_{\max}^{(46)}(L) > 48{,}683.5\,L$, excludes all non-trivial cycles of compressed length $P < 17{,}087{,}915$, and globally excludes **all non-trivial positive $m$-circuit cycles for $1 \le m \le 51$** ($1 \le m \le 77$ under Barina's $2^{68}$ bound).
3. **Sub-Gaussian Drift-Tube Annihilation & Shared-Mantissa Endgame (`[Vol. I, Thms 15.1, 16.1, 18.1, 18.2, & 19.1]`):**  
   Non-asymptotic sub-Gaussian Doob envelopes annihilate all post-horizon steps $M \le 0.230\,S_{\max}(L)$ ($\ge 69{,}189$ shells, $< 10^{-782}$) and localize survivors to a $3$-bit drift tube. After $L - 1$ steps, $T_{\mathrm{bit},+}^{L-1}(2^{L-1} + r) = 3^m + z(r)$ and $T_{\mathrm{bit},-}^{L-1}(2^{L-1} - r) = 3^m - z(r)$ share the **exact same sparse mantissa multiset $\mathcal{Z}_{L,m}$** (`[Vol. I, Thm 18.2]`), generated mod $3^b$ in $O(L^2 \cdot 3^b)$ time (`[Vol. I, Thm 18.1]`), while **Theorem 19.1** eliminates the $N = 1$ singleton wall by proving Collatz is equivalent to ordered distinct-pair extinction $P_2^{(+)}(L, 24L + 1) = N_L^{(+)}(N_L^{(+)} - 1) = 0$ for all $L \ge 47$.

---

### 2.3 Epoch Operator $\Phi_+$, Koopman LTE Resonance, & All-$L$ $< 0.4459$ Sturmian Contraction (`[Vol. I, Secs 21–25]`)

1. **Euler River-Tree Growth & Epoch Ghost Vaporization (`[Vol. I, Thms 21.1, 22.1, 22.2, 23.1, & 23.2]`):**  
   The odd-trunk preimage tree grows sub-fully at exponent $\gamma_{\mathrm{box}} = p^*\log_2 3 = 0.96538444 < 1$ ($H_2(p^*) = p^*\log_2 3$, $p^* \approx 0.609090$). Iterating the binary-fuel epoch map $\Phi_+(x) := T_{\mathrm{bit},+}^{L(x)-1}(x)$ vaporizes $O(L)$-bit rational ghost locks to $O(p) \le 6$ bits in a single tick, excludes all $1 \le R \le 26$ ($44$ under $2^{68}$) epoch-periodic orbits, and obeys the exact $1:1$ Entropy–KL Resonance $H_2(\log_3 2) + D_{\mathrm{KL}}(\log_3 2 \| 1/2) \equiv 1$.
2. **Koopman $3^r$-Mode LTE Resonance & Unconditional $< 0.4459|\mathcal{H}_L|$ All-$L$ Contraction (`[Vol. I, Thms 24.1, 24.2, 25.1, & 25.2]`):**  
   Exact two-term Koopman Fourier renormalization localizes peak cross-epoch modes to signed powers $\xi^* = \pm 2^v 3^r$, which resonate with fiber multipliers $A = 3^{m_0} \bmod 2^{s+d}$ iff $m_0 \equiv -r \pmod{2^{s-2}}$ by Lifting-the-Exponent (`[Vol. I, Thm 25.1]`). Exploiting this sparse resonance via a zero-float `u128` **Two-Stage $(q + s)$-Step Sturmian–Cramér Operator** ($q = 100, s = 8, d = 6$) proves unconditionally with **zero shell gap**:
   $$\bigl|\mathcal{H}_L \cap B_{L_1 - 1}^{(+)}\bigr| \;\le\; \bigl|\mathcal{H}_L \cap B_6^{(+)}\bigr| \;<\; \mathbf{0.4459}\,|\mathcal{H}_L| \;<\; \frac{1}{2}\,|\mathcal{H}_L| \qquad (\forall\, L \ge 47 \to \infty),$$
   annihilating $> 55.41\%$ ($> 1.165$ bits) of $\mathcal{H}_L$ within $6$ steps of Epoch 2 for every $L \ge 47$, and $> 91.49\%$ ($\le 0.08510|\mathcal{H}_L|$, $+3.555\text{--}3.692$ bits) across tested shells $L \in [47, 1{,}000]$ at $(s, d) = (12, 10)$ (`[Vol. I, Thm 24.2(b)]`).

---

## 3. Fast-Skim Synthesis of Volume II (Parts I & II): Squaring-Tower Sparsity & Global $T_{\mathrm{wall}}$ Theory

### 3.1 Complete Solution of Binary Squaring-Tower Zero Sparsity & $3^M$ Exclusion (`[Vol. II, Thms 1–8]`)

A natural carry-sparsity attack asks whether repeated squaring $A \mapsto A^2 \mapsto A^4 \mapsto A^{2^K}$ (or high powers $3^L$) forces a linear density $\Omega(W)$ of internal binary $0$-bits $z(\cdot)$. Part I resolves this problem completely—uncovering a dramatic $W \approx 650$ phase crossover and then excluding $3^M$ from it:

1. **Master Two's-Complement Squaring Identity & Sharp Quadratic Tradeoff (`[Vol. II, Thms 1–4]` — Zero Baker):**  
   Writing any odd $Y$ with top $1$-run $L_1 \ge 2$ as $Y = 2^N - 2^m + r$ ($1 \le r < 2^{m-1}$ odd) gives $z(Y^2) = (N - m) + \operatorname{popcount}(u - 1 - q) - \operatorname{popcount}(r) + 1$ and the **sharp universal tradeoff**
   $$z(Y^2) \;+\; \binom{z(Y) + 2}{2} \;\ge\; m + 1 \qquad (\text{equality for every } m \ge 2 \text{ at } Y_m^* = 2^{2m-1} - 2^m + 2^{m-1} - 1),$$
   forcing $\min_{A \in S_W} \max(z(A^2), z(A^4)) \ge 2\sqrt{W} - 3$, the Sidon $B_2$ cap $d_1(Y^2) \le \frac{3+2\sqrt{2}}{8} \approx 72.86\%$, and the elementary Zero-Baker power-of-$3$ bound $2 z(3^L) + \binom{z(3^{\lceil L/2\rceil}) + 2}{2} \ge \frac{\log_2 3}{2} L - 1$.
2. **The $W \approx 650$ Sublinear Negative-Borrow Staircase Mirage-Breaker (`[Vol. II, Thm 5 / T5]` — Zero Baker):**  
   Although exhaustive ($W \le 32$, $1.07 \times 10^9$ integers) and bidirectional Newton–Hensel ($W \le 64$, $|S_{64}| = 4.61 \times 10^{18}$) censuses appear strictly linear ($\min z(A^4) \approx 0.858 W\text{--}1.195 W$ out to $W = 128$), periodic negative-borrow staircases $A(W) = 2^W - \sum_{j=1}^{k-1} 2^{jm} + C_{\mathrm{bot}}$ shatter linear thermalization above $W \approx 650$ for **every** $K \ge 1$:
   $$\min_{A \in S_W} z\!\left(A^{2^K}\right) \;\le\; \left(2^{K + 3/2} + o(1)\right)\sqrt{W \log_2 W} \;=\; o(W) \qquad (99.595\%\text{ ones in } A^4 \text{ across } 15.73\text{M bits at } W = 3.93\text{M}).$$
3. **Exclusion of $3^M$ via Reitwiesner-XOR NAF & Two-Logarithm Bounds (`[Vol. II, Thms 6–8]`):**  
   For every odd $X \ge 1$, the minimal signed-binary (Non-Adjacent Form) weight satisfies **$w_{\pm}(X) = \operatorname{popcount}(X \oplus 3X)$**, and elementary cyclotomic congruences prove $w_{\pm}(3^M) \ge 4$ for all $M \ge 5$ (`[Vol. II, Thm 6]`, Zero Baker). A seven-weapon valuation/modular filter + `u128` scan excludes all $1 \le M \le 10^8$ ($W \le 158.5\text{M}$ bits, `[Vol. II, Thm 7]`), while effective two-logarithm bounds (**Laurent–Mignotte–Nesterenko 1995 / Rhin 1987**) cap the top $1$-run of $3^M$ at $g_{\mathrm{top1}}(3^M) = O(\log W) \ll \sqrt{W\log_2 W}$ for all $W > 1.585 \times 10^8$ (`[Vol. II, Thm 8]`).

---

### 3.2 Horizon-Wall Dynamics $T_{\mathrm{wall}}$, $9^{-m}$ Blackout, & Universal $n \le 7$ Sturmian Ceiling (`[Vol. II, Thms 9–17]`)

Volume II accelerates $\Phi_+$ to the exact **Horizon-Wall operator** $T_{\mathrm{wall}}(x_0) = y$, defined by $3^R x_0 + C_H = 2^{L + \mathrm{ov}} y$ where $R \in \{1, \dots, L\}$ is the exact tick at which cumulative $2$-divisions first reach $\ge L$:

1. **Whole-Shell Coalescence & $100\%$ Asymptotic Climbing Garden-of-Eden (`[Vol. II, Thms 9–11]` — Zero Baker):**  
   Backward preimages $T_{\mathrm{wall}}^{-1}(y)$ biject onto $(R, \mathrm{ov}, H)$ with $C_H \equiv 2^{L+\mathrm{ov}} y \pmod{3^R}$ and $\frac{1}{2} 3^R < 2^{L+\mathrm{ov}} y - C_H < 3^R$. Globally across $S_L$, $|T_{\mathrm{wall}}(S_L)| / |S_L| = O(L^{-0.35621} \mathbf{0.97629188}^L) \to 0$ (matching Volume I Theorem 21.1's saddle root $2^{\gamma_{\mathrm{box}}-1} = 3^{p^*}/2 = 0.97629188$!), while Pascal's Hockey-Stick identity proves that **$1 - O(L^{-1/2} 0.96590655^L) \to 100\%$** of $S_L$ ($98.76\%$ at $L = 26$) is **unreachable from any $x_0 \le y$**.
2. **$L^2$ Radix Orthogonality & The $9^{-m}$ Holographic Secret-Sharing Blackout Theorem (`[Vol. II, Thms 12–14]` — Zero Baker):**  
   Across $536.9\text{M}$ odd integers ($L_1 \le 30$), incoming $3$-adic climbs and outgoing $2$-adic climbs decorrelate in $L^2$ ($\rho_{11}(30) = 0.99852$, $1.451$-bit wall entropy tax vs. $1.41 \times 10^{-9}$ bits of cross-wall mutual-information leakage — a $1.03 \times 10^9 : 1$ ratio). **Theorem 13** proves analytically why: each unobserved ternary digit $t \in \{0, 1, 2\}$ damps mod-$4$ parity bias by $\mathbb{E}[i^{\pm t}] = \pm i / 3$, collapsing cross-wall mutual information at rate $I \le \frac{9}{4\ln 2}\,\mathbf{9^{-m}}$ (proving Volume I Theorem 8.1(c)'s empirical $O(9^{-w})$ front rate!).
3. **Vandermonde $+1.488\text{b}/+0.488\text{b}$ Penalties & Universal $n \le 7$ Zero-Baker Sturmian Rail Ceiling (`[Vol. II, Thms 15–17]`):**  
   Concatenated $w$-wall climbs $3^{R_{\mathrm{tot}}} x_0 + C_{\mathrm{concat}} = 2^{S_{\mathrm{tot}}} x_w$ pay $+1.48808$ bits per overshoot bit $\mathrm{ov}$ and $+0.48808$ bits per stretch bit $\Delta L$ (`[Vol. II, Thm 17]`), trapping survivors in the zero-overshoot Sturmian corridor ($1$ single $7$-wall monotone survivor `3,703,424,743` across all $2.15 \times 10^9$ odd integers $< 2^{32}$). On the principal $(\mathrm{ov} = 0, \Delta L = +1, R = R_0)$ rail, **Theorem 16(2)** proves **unconditionally with Zero Baker for all $L_0 \ge 2$ in $\mathbb{Z}$** that $8$ consecutive steps span $\ge 9 - 5\log_2 3 = 1.07519 > 1$ on $\mathbb{R}/\mathbb{Z}$, capping principal rail survival at **$n \le 7$ universally** (sharp against $n = 6$ at $L_0 = 32$).

---

## 4. Fast-Skim Synthesis of Volume II (Parts III–V): Cross-Radix Torus & Multi-Wall Big-Torus Theory

### 4.1 Sorted Cross-Radix Torus $[0, 1)_3 \times [0, 1)_2$ & $O(L^2)$ Bidiagonal Uncertainty (`[Vol. II, Thms 18–21]`)

1. **CRT Slit Bijection & $O(L \cdot R)$ Lower-Bidiagonal Transfer Product (`[Vol. II, Thm 18 / Lemma U0]` — Zero Baker):**  
   Lifting 2-wall pairs $(H_1, H_2)$ onto the odd CRT torus $M = 3^{R_1} 2^{L_1}$ bijects genuine trajectories onto odd points of the $H_1$-independent slit $I_{\mathrm{slit}} = [2^{L_1-1}, 2^{L_1}) \cap (3^{R_1}/2^{1+\mathrm{ov}_1}, 3^{R_1}/2^{\mathrm{ov}_1})$ and factors every mixed Weyl mode into $\Phi_3(u_3(k))\,\Phi_2(v_2(k))$, each computable in $O(L \cdot R)$ operations as an $R \times R$ lower-bidiagonal matrix product ($u_3(k) = k \cdot 2^{-B} \bmod 3^{R_1}$, $v_2(k) = -k \cdot 3^{-R_1} \bmod 2^{L_1}$).
2. **Depth Uncertainty, $4/3^b$ Rigidity, & Schlickewei Four-Quadrant Exclusion (`[Vol. II, Thms 19–21]`):**  
   Active valuation depths $(r(k), s(k))$ obey $s(k) + r(k)\log_2 3 \ge L_1 - \log_2 K$, forcing ternary/binary digit transitions whenever one depth is shallow (`[Vol. II, Thm 19]`). Pairing adjacent columns into tridiagonal swap-blocks yields $(|B_t|)_{j, j-1} = 2|\cos(\pi \Delta_\alpha(t, j))|$ and the **$4/3^b$ No-Wraparound Rigidity Lemma** ($|\delta_t|, |\delta_{t+1}| < \frac{1}{13} \implies \delta_{t+1} = \frac{4}{3^{b_{t+1}}}\delta_t$, `[Vol. II, Thm 20]`). Exact $2$-adic carry injectivity $v_2(C_S - C_{S'}) = \min(S_{j^*}, S'_{j^*})$ yields the exact Parseval law $\sum_{v_2 \notin \{0, 2^{L_1-1}\}} |\Phi_2(v_2)|^2 = \frac{2^{L_1}}{\mathcal{H}_2} - 2 \asymp \sqrt{L_1}\,2^{+0.050045 L_1}$—proving both that **mode-by-mode ($B = 1$) unsigned bounds diverge as $2^{+0.050045 L_1}$**, and (via **Ridout / Schlickewei Subspace**) that joint shallow/single-window-Ballot quiet modes vanish for large $L_1$ (`[Vol. II, Thm 21]`), matching empirical $\sup |\Phi_3\Phi_2| \approx 5.73 \cdot 2^{-0.461 L}$ across $L = 10 \dots 160$.

---

### 4.2 Block Dispersion, 4-Point-to-2-Point Collapse, & Bilinear Coset Dispersion (`[Vol. II, Thms 22–30]`)

1. **Breaking the $B = 1$ Barrier & 4-Point Shift Autocorrelation Laws (`[Vol. II, Thms 22–26]`):**  
   Factoring out the slit-midpoint carrier $e^{-2\pi i k y_0 / M}$ and grouping frequencies into blocks $B \in (2^{0.1002 L_1}, 2^{0.9499 L_1})$ breaks $< 1.00\times \mathrm{Main}_2$ across all tested shells $L_1 = 17 \dots 23$ ($0.26\times$ Fejér and unsmoothed Vaaler interval $[+0.2376\times, 1.7639\times]$ at $L_1 = 22$). Under short shifts $1 \le h \le 2^{\beta L_1}$:
   - Ultrametric locking forces $\max(r(k), r(k+h)) \ge r(h)$ and $\max(s(k), s(k+h)) \ge s(h)$, while Ridout excludes deep shift-Ballot collisions (`[Vol. II, Thm 22]`);
   - Full-torus 4-point sums $\mathcal{A}_Q(h)$ collapse identically to 2-point products (`[Vol. II, Thm 23]`), and single-axis shifted $L^4$ moments collapse from $6{,}581.8\times$ ($h=0$) to $O(1)\times$ flat Parseval (`[Vol. II, Thm 24]`);
   - Sliding-window block energy obeys a zero-boundary identity and Dual-Fejér physical-space positivity $F_B \cdot F_{K_0} \ge 0$ (`[Vol. II, Thm 25]`), while the 8-point Parseval identity proves the **$1.00 / \sqrt{K_0} \asymp 2^{-0.5000 L_1}$ shift-RMS law** (`[Vol. II, Thm 26]`, verified to $K_0 = 172.2\text{M}$ at $L_1 = 24$, giving a **$0.40 L_1$-octave margin** over $B_{\min} \asymp 2^{0.1002 L_1}$).
2. **Coset Layer-Freezing & Bilinear Linnik Dispersion (`[Vol. II, Thms 27–30]` — Zero Baker):**  
   Zero-remainder prefix/suffix splits of constant rank $\le L_0 - R_1 + 1$ freeze $\Phi_3^{\mathrm{bot}}$ on $3^{R_1 - a_0}$-cosets and $\Phi_2^{\mathrm{top}}$ on $2^{L_1 - s_0}$-cosets with $P_2'$ half-period folding (`[Vol. II, Thms 27 & 28]`). Applying Cauchy–Schwarz **across coset leaders $k_0$** before opening the signed coset sum (`[Vol. II, Thm 29]`) achieves diagonal power saving $2^{-\frac{\eta}{2} L_1}$, driving rigorous finite-$L_1$ upper bounds down to **`0.1069 E_diag`** in the strict Linnik regime $\eta = 1/3$ (measured slope $c = +0.1750 > 0.1102$) and **`0.0416 E_diag`** at $\eta = 0.50$, while **Theorem 30** tames Base-2 shifted-$L^8$ coarse spikes by $39.5\times$.

---

### 4.3 Telescoped $w$-Wall Big Torus, Discrete-Atom IPR Transition, & Abel $< 1$-Worm Bound (`[Vol. II, Thms 31–33]`)

1. **Layer-Shifted $O(w L^2)$ Big-Torus Spectrum & The $19.9822$-Wall Horizon (`[Vol. II, Thm 31]` — Zero Baker):**  
   Telescoping $w$ walls into $3^{R_{\mathrm{pre}}} x_0 + C_{\mathrm{pre}} = 2^{S_{\mathrm{pre}}} y_{w-1}$ embeds every true trajectory into $I_{\mathrm{slit,big}}^+$ on $M_{\mathrm{big}} = 3^{R_{\mathrm{pre}}} 2^{L_{w-1}}$, cancels $3^{R_{r+1}+\dots+R_{w-1}}$ down to reduced denominator $3^{R_1+\dots+R_r}$ to factor $\Phi_3^{(\mathrm{big})}$ into $w - 1$ layer-shifted $O(L^2)$ DPs, bounds $1 \le c_3^{\mathrm{big}}(w, L) \le c_3(2, L)^{w-1}$, and proves $\mathrm{Main}_{\mathrm{big}}(w, L) \asymp L^{-w/2} 2^{(1 - 0.05004447 w) L} \to 0$ for **$w > w_{\mathrm{crit}} = 19.982227\dots$ ($w \ge 20$ walls)** (matching Volume I's $D_{\mathrm{KL}}^{-1} = 19.982227$!).
2. **Two-Term Discrete-Atom IPR Transition & Sliding-Window Abel Summation (`[Vol. II, Thms 32 & 33]` — Zero Baker):**  
   Because $P_2 = 2^L$ stays fixed while $P_3^{\mathrm{big}} = 3^{(w-1)R}$ grows, $2^L \mid h$ shifts add an exact discrete-atom Inverse Participation Ratio floor $\frac{\mathrm{RMS}|\mathcal{A}_{K_0}(h)|}{E_{\mathrm{diag}}} \approx \frac{1}{\sqrt{K_0}}\sqrt{1 + \frac{2\alpha_{\mathrm{shell}}}{\mathrm{Main}_{\mathrm{big}}(w, L)}}$ (`[Vol. II, Thm 33]`, matching all 11 multi-wall FFT runs up to $K_V = 1.55\text{B}$ with zero free parameters). Finite **Abel summation by parts** inside each block replaces linear $B$ by $\sqrt{B}$ (`[Vol. II, Thm 32]`), opening the $w = 21$ $< 1$-worm window $2^{19.9491 L} \ll B \ll 2^{20.0509 L}$ ($B^* \asymp 2^{20 L}$) and slashing the rigorous unsmoothed Vaaler bound at $w = 4, L = 8$ by **$625\times$ ($1.5015 \to 0.0024$ worms)**, certifying $N_{\mathrm{true}} = 0$ purely from Fourier modes across $100\%$ of tested $w = 4$ shells.

---

## 5. Fast-Skim Synthesis of Volume II (Part VI): Breakthroughs on Targets 1–3 (`[Vol. II, Thms 34–40]`) & Exact Remaining Frontier

### 5.1 Target 1 Advances: Pointwise Coset Parseval, Punctured Dispersion, & $\mathbb{Z}/Q\mathbb{Z}$ Completion (`[Vol. II, Thms 34–35]` — Zero Baker)

1. **$v_0$-Wise Coset Parseval (`0` Collision Variance), Punctured Dispersion, & The 1D `HH` Rearrangement Barrier (`[Vol. II, Thm 34]`):**  
   Pointwise for **every** coset leader $v_0 \in \mathbb{Z}$, $\sum_{\ell=0}^{2^{s_0-1}-1} \Phi_2^{\mathrm{bot}}(v_0 + \ell q_2; j_*)\overline{\Phi_2^{\mathrm{bot}}(v_0 + \Delta_2 + \ell q_2; j_*')} = \delta_{j_*, j_*'}\frac{2^{s_0-1}}{\binom{s_0-1}{j_*}}\overline{\Phi_2^{\mathrm{bot}}(\Delta_2; j_*)}$ (zero modular wraparound for all $\eta \le 1/3$, and $100\%$ mod-$3^{R_1}$ injectivity of $\widetilde{C}_{\mathrm{top}}$ for all $\eta \le 0.50$). Puncturing the $\le 2$ reduced-axis cosets $\mathcal{E}_{\alpha,\mathrm{axis}}(h)$ before Cauchy–Schwarz ($\mathrm{PuncDisp}_\alpha$) lifts $\eta = 0.25$ decay slope on $L_1 = 14 \dots 23$ to **`c = +0.1201 > 0.1102`** and pushes `HybPunc(1/3)` down to **`0.0980 E_diag`** ($L_1 = 21$; `0.1215` at $L_1 = 23$, `c = +0.1764`). Pair-product thresholding forces `LL + LH + HL` to decay as $O(\sqrt{L_1} 2^{-c L_1}) E_{\mathrm{diag}}$ from 1D shifted-$L^4$ flatness alone, while proving an unbreakable $\Theta(1)\,E_{\mathrm{diag}}$ 1D Hardy–Littlewood rearrangement barrier (`0.548–0.932 E_diag`, $c_{\mathrm{theory}} = 0$) unless cross-radix `HH` exclusion is invoked on $\Sigma_{\mathrm{HH}}^{(2)}$.
2. **Exact 4-Sector $\mathbb{Z}/Q\mathbb{Z}$ Dual-Frequency Completion & Zero-Sign-Cancellation Reduction (`[Vol. II, Thm 35]`):**  
   Completing $k_0 \in \{1, \dots, q_\alpha\}$ on $\mathbb{Z}/Q\mathbb{Z}$ decomposes $\mathrm{OffDiag}(D_\alpha)$ identically (`3.30e-18`) into `m = 0 + Pure-2 + Pure-3 + Mixed` with sublattice Dirichlet annihilation $\widehat{\mathbf{1}}_{\{1..q_2\}}(\xi Q') = 0$ ($1 \le \xi < q_2$) and $2^{-0.94996\eta L_1}$ unconditional saving at $m_2 = 0$. Across $L_1 = 10 \dots 23$, signed $|\mathrm{OffDiag}(D_\alpha)|/\mathrm{Diag}(D_\alpha) \asymp q_\alpha^{-1/2}$ (`c = +0.353..+0.371`, down to `6.26e-3`), and for fixed $\eta = 0.23 \in (0.2204, 1/3)$, **no sign cancellation across lags $(\ell_1, \ell_2)$ is needed**: any single-lag saving $q_2^{-\theta}$ with $\theta > \frac{\eta}{1-\eta} \approx 0.2987 < \frac{1}{2}$ closes $\mathrm{OffDiag}(D_2) = o(\mathrm{Diag}(D_2))$.

---

### 5.2 Target 2 Advances: $O_w(L_0^{2w})$ Sky Law, Multi-Wall Carry Saturation, & `1.46B` Slit Collapse (`[Vol. II, Thms 36–38]` — Zero Baker)

1. **2-Value Sky Bit-Length Law & Universal Inhomogeneous Big-Torus Extension — Absorbing Target 2(c) (`[Vol. II, Thm 36]`):**  
   On every wall, $L_j + \mathrm{ov}_j \in \{\lfloor R_j\log_2 3\rfloor, \lfloor R_j\log_2 3\rfloor + 1\}$, proving **no super-polynomial outer tail exists**: $|\Sigma_{\mathrm{cand}}(L_0, w)| = O_w(L_0^{2w})$ ($O(L_0^{42})$ at $w = 21$), every prefix tuple $(H_1, \dots, H_r)$ admits $\le 1$ starting integer $x_0 \in S_{L_0}$, even-width $0$-hole intermediate walls ($R_j = L_{j-1}, 2 \mid L_{j-1}$) are Total GoE ($3 \mid (2^{L_{j-1}} - 1)$), and on **every** inhomogeneous stratum $\sigma \in \Sigma_{\mathrm{cand}}(L_0, w)$, $\mathrm{Main}_{\mathrm{big}}(\sigma) \le (1 + o(1)) 2^{(1 - 0.05004447 w) L_0 - \mathcal{X}(\sigma)}$ ($\mathcal{X}(\sigma) \ge 0$), so stretching/overshooting strictly widens the allowable $(C_{\mathrm{blk}} c_3^{\mathrm{big}})(\sigma)$ budget.
2. **$3^{2R}$-Injectivity & Multi-Wall Carry-Fiber Saturation Across `54.63M` Patterns / `41.4B` Pairs / `27.1B` Triples (`[Vol. II, Thm 37]`):**  
   $c_3(L, R) = 1$ for $R \ge L - 2$, $H \mapsto C_H \bmod 3^{2R}$ is $100\%$ injective along $R \ge \lceil L\log_3 2\rceil$, and exact carry-fiber recursion proves $c_3(2, L) \le c_3^{\mathrm{big}}(3, L) \le \dots \le c_3^{\mathrm{big}}(w, L) \le c_3(2, L)^{w-1}$. Because off-diagonal carries shift mod-$3^{(w-2)R}$ fibers by $\Delta \not\equiv 0 \pmod{3^R}$, $c_3^{\mathrm{big}}(w, L)$ **saturates near one single-wall factor** $c_3^{\mathrm{big}}(w, L) - c_3^{\mathrm{big}}(w-1, L) \approx (c_3(2, L) - 1)(\mathcal{H}_1/3^R)^{w-2}$ (`0.04%–0.34%` zero-parameter accuracy; $c_3^{\mathrm{big}}(3, 22) = 1.4459 \ll 2.0487 = c_3(2, 22)^2$), while $c_3(2, L)$ reaches only `1.8627` at $L = 30$ across `54.63M` patterns.
3. **Unweighted $(F_\ell * F_{K_V})$ Convolution & `1.46B`-Scale Post-IPR $C_{\mathrm{blk}}(B^*)$ Collapse (`[Vol. II, Thm 38]`):**  
   Exact physical-space integral and Dual-Fejér atom identities prove $\sup_{1 \le \ell \le B^*} \mathbb{E}_{\nu_{\mathrm{atom}}}[F_\ell] \le 2 B^* \sum_{j \ge 0} 2^{-j} \nu_{\mathrm{atom}}(\mathcal{S}_j(y_0))$ ($4 B^* \sum_{j \ge 1} 4^{-j} \nu_{\mathrm{atom}}(\mathcal{S}_j)$ at $\ell = B^*$ when $\mathcal{S}_0 = \emptyset$). Across $100\%$ of $w = 4$ shells up to $B^* = 1{,}458{,}524{,}193$, $C_{\mathrm{blk}}^*(B^*) \in [1.0000, 2.0257]$ and $\overline{E_{\mathrm{blk}}}(B^*)/E_{\mathrm{diag}}(K_0)$ collapses $5{,}900\times$ post-IPR to **`0.00024` ($\approx 1.80\,\mathrm{Main}_{\mathrm{big}}$)** at $w = 4, L = 8$.

---

### 5.3 Target 3 Breakthroughs: Closing Non-Monotone Ballot Excursions & Effectivizing Ridout (`[Vol. II, Thms 39–40]`)

1. **Target 3A Closed — Complete Non-Monotone Ballot-Excursion Theory (`[Vol. II, Thm 39]` — Zero Baker + LMN Positivity):**  
   On **any** non-monotone Ballot excursion $x_r \ge x_0$ ($1 \le r \le w$, allowing arbitrary intermediate climbs and dips $L_r < L_{r-1}$): $R_r \ge \lceil (L_r - 1 + \mathrm{ov}_r)\log_3 2\rceil \ge \lceil (L_0 - 1)\log_3 2\rceil$ holds on every wall; non-wrapping $3$-adic dual recovery $x_w = (2^{-S_{\mathrm{tot}}} C_{\mathrm{concat}}) \bmod 3^{R_{\mathrm{tot}}}$ holds **with Zero Baker for all $w \ge 2, L_0 \ge 2$**; Theorem 17(2) upgrades to **$100\%$ Zero Baker** with double irreversible round-trip penalties ($+0.05004447 E_{\mathrm{exc}}$ elevation tax + quadratic Jensen concavity tax $\mathcal{J}_{\mathrm{conc}} \ge \frac{2}{\ln 2}\sum_r (L_{r-1}-1)(q_r - \bar{q})^2$); and the **pooled sum over all non-monotone Ballot strata** obeys $\sum_{\mathcal{B} \in \mathfrak{B}_w(L_0)} \mathrm{Main}_{\mathrm{big}}(\mathcal{B}) = O_w(L_0^{-w/2} 2^{(1 - 0.05004447 w) L_0}) \to 0$ for all $w \ge 20$. Exhaustive $< 2^{32}$ census proves the only two $12$-wall Ballot excursions ($63{,}728{,}127 \in S_{26}$ and $95{,}592{,}191 = \frac{3x_0+1}{2} \in S_{27}$) weld at Wall 1 onto $x_1 = 11{,}822{,}895{,}163 \in S_{34}$ ($E_{\mathrm{exc}} = +76\text{b}$, $\mathcal{J}_{\mathrm{conc}} = 11.71\text{b}$).
2. **Target 3B Closed Across Sub-Exponential & Small-Slope Regimes — Effective $p$-Adic Two-Logarithm Thresholds (`[Vol. II, Thm 40]`):**  
   Passing to $v_3(h - 2^E Z)$ and $v_2(h - 3^N W)$ eliminates the exponential cofactor $m \asymp 2^{L_1}$, and principal-unit grouping ($\alpha_1 = 4 \equiv 1 \pmod 3$, $\alpha_1 = 9 \equiv 1 \pmod 8$) locks $g = 1$ in **Bugeaud & Laurent (1996), Corollaire 1** (`C_3 = 34.2594`, `C_2 = 456.8923`). This makes **Theorems 21(2.2), 22(3c), and short-shift 25(3) $100\%$ effective** across all $2^{o(L_1)}$ schedules and fixed slopes $\mu < \mu_3^* = 2.2005 \times 10^{-4}$ ($L_{\mathrm{crit}} = 7{,}202\text{--}14{,}268$) and $\mu < \mu_2^* = 2.9325 \times 10^{-5}$ ($L_{\mathrm{crit}} = 82{,}020$), proves Targets 1–3 never invoke 3-variable Schlickewei (`Theorem 21(2.3)`), and via `< 0.75s` Zero-Baker $\bmod\, 3^{25}$ / $\bmod\, 2^{40}$ sieving certifies **zero non-LTE collisions for all $L_1 \ge 19$ in $\mathbb{Z}$ ($< 2^{68}$ overlapped!)** across all tested adversary boxes.

---

### 5.4 Exact Remaining Asymptotic ($L \to \infty$) Analytic Frontier

> [!WARNING]
> **Transparent Separation Between Proved Theorems (`88` Total) and Universal Collatz Convergence:**
> Universal Collatz convergence for all $n \ge 1$ remains open. Across both renormalization routes, our 88 proved theorems compress the remaining gap to exact, self-contained asymptotic $L \to \infty$ analytic bounds:
> 1. **Fixed-Fuel Epoch Route (`[Vol. I, Thms 19.1, 22.2, 24.2, & 25.2]`):** Strengthening multi-epoch survivor contraction from all-$L$ per-epoch decay $< 0.4459\,|\mathcal{H}_L|$ (`> 1.165` bits in $6$ steps of Epoch 2, `[Vol. I, Thm 25.2]`) to distinct-pair extinction $N_L^{(+)}(N_L^{(+)} - 1) = 0$ (`[Vol. I, Thm 19.1]`) across $O(1)$ chained epochs.
> 2. **2-Wall Cross-Radix Equidistribution (`[Vol. II, Thms 25, 29, 34, & 35]` at $\eta = 0.23$):** Proving punctured 1D shifted-$L^4$ flatness + sparse cross-radix `HH` exclusion on $\Sigma_{\mathrm{HH}}^{(2)}(\Theta_2, \Theta_3)$, together with single-lag incomplete cross-radix saving $|S_{2,\mathrm{off}}(\ell_1, \ell_2)| \ll q_2^{-\theta}\,\text{avg}_{k_2}$ for any $\theta > \frac{\eta}{1-\eta} \approx 0.2987 < \frac{1}{2}$ (requiring zero cross-lag sign cancellation).
> 3. **$w = 21$ Ballot-Excursion Extinction (`[Vol. II, Thms 32, 36, 37, 38, & 39]` as $L_0 \to \infty$):** Proving $(C_{\mathrm{blk}} c_3^{\mathrm{big}})(\mathcal{B}) \ll 2^{0.050934 L_0 + \mathcal{X}(\mathcal{B})}$ on surviving 21-wall Ballot strata—specifically lowering the worst-case Zero-Baker collision cap toward Theorem 37's observed carry-saturated growth $c_3^{\mathrm{big}}(21, L_0) \approx c_3(2, L_0) \ll 2^{0.0509 L_0}$ and proving non-circular dyadic slit-shell atom separation $\sum_{j \ge 0} 2^{-j}\nu_{\mathrm{atom}}(\mathcal{S}_j(y_0)) \ll (B^*)^{-1} 2^{0.0509 L_0}$.

---

## 6. Master Cross-Reference Directory of All 88 Unconditional Theorems & Propositions

### 6.1 Volume I Directory (`48` Unconditional Theorems & Propositions — `EPAGOGE_Collatz_Carry_Horizon_Shtuka_Monograph_Dec2026.pdf`)

| Vol. I Ref | Page | Condensed Mathematical Result |
|---|---:|---|
| `Thm 2.1` | 6 | Zero-sum Shtuka gauge & exact $L^2$ transfer contraction $\frac{3^s}{2^{1+s}-1} < 1$ ($\min 0.946505$; $5n+1$ diverges at $1.0844$) |
| `Prop 2.3` | 7 | Negative-rational $2$-adic ghost cycles ($-1, -5, -19/11, -65/17$) force $\|\theta_k\|_\infty \gtrsim c k \to \infty$ |
| `Thm 3.1` | 8 | Exact $2$-adic parity phase, zero-truncation $O(S^2)$ MPS Fourier contraction, & $36.91\%$ free-halving spectral zeros |
| `Thm 4.1` | 10 | $B_S^{(3n-1)} \equiv -B_S^{(3n+1)} \pmod{2^S} \implies \|\widehat{\mathbf{1}_{B_S}}\|$ magnitude invariance (Fourier-magnitude no-go) |
| `Thm 5.1` | 12 | Exact Rademacher carry-spin Doob martingale decomposition $|[1, 2^L) \cap B_S| = \mathcal{E}_{\mathrm{base}} + \mathcal{M}_0$ |
| `Prop 5.2` | 13 | Fourier-free Doob-martingale telescoping & optional-stopping Chernoff bound $2^{-0.05004447 S}$ |
| `Thm 6.1` | 14 | Self-contained $2^{34}$ certificate & exponential-horizon Rhin–Ballot reduction bridge |
| `Thm 6.2` | 16 | Non-trivial cycle length exclusion & exact $2^{k-1} - |B_k|$ symbolic dominance |
| `Thm 7.3` | 18 | Machine proof of pointwise origin carry-spin decoupling (`Conj 7.1`) for $1 \le L \le 34$ (upgraded to $L \le 46$ in Sec 16) |
| `Thm 7.4` | 18 | Unconditional dyadic-block carry-spin decoupling & $40L/44L$ $L^2$ variance decay |
| `Thm 7.5` | 19 | Unconditional $\Theta(1)$ cosine–sine Plancherel non-decay barrier |
| `Thm 7.6` | 19 | Exact bidirectional $3$-adic short-arc dual equation |
| `Thm 8.1` | 23 | Global mixed-radix box law $0 \le T_{\mathrm{bit}}^S(x_0) \le 3^{r_S} - 1$ & $2\mathrm{D}$ chiral carry-lattice holography |
| `Thm 8.2` | 24 | Universal base-$3$ digit-sum coboundary $2 s_3(T_{\mathrm{bit}}(x)) - s_3(x) = 2 B(x) + 3\epsilon(x)$ & cycle quantization |
| `Thm 9.1` | 27 | Karp–Farkas modular loop duality & constant-horizon residue-budget no-go ($\ge \log_2(3/2) > 0$) |
| `Thm 9.2` | 27 | Exact ghost-valuation depletion & parameter-free coercive universal ghost potential ($c \ge 17$) |
| `Thm 10.1` | 28 | $2^{40}$ ($1.10\text{T}$) carry-decoupling proof & $> 99.5960\%$ unconditional single-shell horizon collapse |
| `Thm 10.2` | 31 | Post-horizon distinct-mantissa injectivity & cross-radix Weyl Parseval reduction on $\mathcal{H}_L$ |
| `Thm 11.1` | 32 | Zero-loss cushion-fibered Parseval–MPS identity, free-halving $L^q$ plateau law, & collision dispersion |
| `Thm 11.2` | 35 | Universal Hölder–Parseval endgame barrier ($\ge 1$ across all conjugate exponents) |
| `Thm 12.1` | 38 | Ballot carry bound, linear preimage diameter, & polynomial multiplicity on $\mathcal{H}_L$ |
| `Thm 12.2` | 39 | Sharp carry envelope, unconditional ghost-dwell cap, & $25L$ base-$3$ carry-charge surplus |
| `Thm 13.1` | 41 | Exact Dirichlet–MPS resolvent factorization of $\mathcal{W}_{L,m}^0(\xi; W)$ & logarithmic kernel bound |
| `Thm 13.2` | 42 | Chiral base-$3$ $3\times$ carry-charge asymmetry & exact rank-$1$ hyperbolic MGF |
| `Thm 14.1` | 45 | Universal mod-$3$ absorption, $\Theta(1)$ Weyl barrier, & $3$-adic carry-resonant ridge disjointness |
| `Thm 14.2` | 46 | Ultrametric–Archimedean cross-radix uncertainty law & valuation-shell annihilation |
| `Thm 15.1` | 47 | Exponential-horizon high-valuation shell annihilation ($\le 0.230\,S_{\max}$, $< 10^{-782}$) & $S_{\max}$ carry anomaly |

| Vol. I Ref | Page | Condensed Mathematical Result (Sections 16–25: $2^{46}$ Frontier, Endgame, & Epoch Operator $\Phi_+$) |
|---|---:|---|
| `Thm 16.1` | 51 | Asymmetric two-sided sub-Gaussian Doob-kernel bound, $3$-bit drift tube, & `#![forbid(unsafe_code)]` $2^{46}$ ($70.37\text{T}$) proof |
| `Thm 16.2` | 52 | Chiral post-horizon mirror identity, zero-borrow base-$3$ invariance, & deep-shell bilinear no-go |
| `Thm 16.3` | 53 | Pointwise deep-shell telescoping, exact scalar sub-Gaussian base-$3$ MGF ($\frac{8}{3}W_3 - \frac{29}{12}$), & one-sided adelic no-go |
| `Thm 17.1` | 54 | Shtuka finite-difference $\frac{1}{3}$-isometry, multi-step Riesz telescoping, & exact $2^d$ joint carry spectrum |
| `Thm 17.2` | 57 | Antithetic multi-step carry-charge cancellation & exact $2^V$-division base-$3$ transducer |
| `Thm 17.3` | 58 | Chiral fiber interferometry, half-integer sine quantization, & post-horizon chiral shattering |
| `Thm 18.1` | 61 | Mantissa-independent Ballot-tree splitting & exact $O(L^2 \cdot 3^b)$ two-phase $3$-adic automaton |
| `Thm 18.2` | 62 | Shared sparse-mantissa chiral reflection $3^m \pm \mathcal{Z}_{L,m}$ & $\{1, 5, 17\}$ three-cycle endgame pinning |
| `Thm 19.1` | 64 | Ordered distinct-pair extinction equivalence $N_L^{(+)}(N_L^{(+)} - 1) = 0$ & cubic $d = 3$ Walsh spin-cone shattering |
| `Thm 19.2` | 66 | $\mathrm{SL}_2(\mathbb{Z})$ $56.6\times$ cycle / $43.2\times$ horizon upgrade ($S_{\max}^{(46)} > 48{,}683.5 L$), global $1 \le m \le 51$ circuit exclusion, & Frey curve |
| `Thm 19.3` | 68 | Constant-horizon Lyapunov phase boundary, Moreau-necklace explosion, & Lagarias $\tau_1 = O(\log x)$ equivalence |
| `Thm 20.1` | 71 | Empty-sky vs. infinite-ceiling Walsh subcube duality & sharp $L \le 3 / L \ge 4$ continuous $4$-axiom carry-LP transition |
| `Thm 21.1` | 74 | Euler $2^{L-2}$ even-drain river-tree partition, ceiling pinball map, & sub-full trunk growth $\gamma_{\mathrm{box}} = 0.965384 < 1$ |
| `Thm 22.1` | 77 | Binary-fuel epoch map $\Phi_+$, $1$-tick ghost-lock vaporization ($\le 6\text{b}$), & exclusion of $1 \le R \le 26$ ($44$) epoch cycles |
| `Thm 22.2` | 78 | Base-$3 \to$ Base-$2$ radix-transmutation gate $\mathcal{R}_{3\to 2}$ & scale-invariant $O(1)$-epoch distinct-pair closure framework |
| `Thm 23.1` | 79 | Sparse-survivor multi-epoch Ballot containment, $O(1)$-bit/epoch Rhin reduction, & coercive $3^u$-gap monotonicity |
| `Thm 23.2` | 82 | Exact $1:1$ Entropy–KL resonance $H_2(\log_3 2) + D_{\mathrm{KL}} \equiv 1$ & $3n-1$ floor-of-$3$ survivor obstruction |
| `Thm 24.1` | 82 | Disjoint chiral cross-epoch Ballot windows, inductive MSB twin-branching, & dual $2$-adic Haar annihilation |
| `Thm 24.2` | 85 | Zero-float rational Sturmian all-$L$ subtree contraction & $> 91.49\%$ ($\le 0.08510|\mathcal{H}_L|$) annihilation across $L \in [47, 1{,}000]$ |
| `Thm 25.1` | 87 | Exact two-term Koopman Fourier renormalization & Lifting-the-Exponent $3^r$-mode progression resonance |
| `Thm 25.2` | 88 | Two-Stage $(q+s)$-step zero-float Sturmian–Cramér $< \mathbf{0.4459}|\mathcal{H}_L|$ ($> 1.165\text{b}$) contraction for **all $L \ge 47 \to \infty$** |

---

### 6.2 Volume II Directory (`40` Unconditional Theorems — `EPAGOGE_Cross_Radix_Torus_and_Squaring_Tower_Theorems_Dec2026.pdf`)

| Vol. II Ref | Part & Alias | Class | Condensed Mathematical Result |
|---|---|---|---|
| `Thms 1–4` | Part I (`T2, A1–A4, H2, T1/3/4`) | Zero Baker | Sharp squaring tradeoff $z(Y^2) + \binom{z(Y)+2}{2} \ge m + 1$, Sidon $\le 72.86\%$ cap, $\max(z(A^2), z(A^4)) \ge 2\sqrt{W}-3$, & two-rung $3^L$ zero bound |
| `Thm 5` | Part I (`T5`) | Zero Baker | $W \approx 650$ sublinear negative-borrow staircase $\min_{A \in S_W} z(A^{2^K}) \le (2^{K+3/2}+o(1))\sqrt{W\log_2 W} = o(W)$ ($99.595\%$ ones at $W = 3.93\text{M}$) |
| `Thms 6–8` | Part I (`N1, V1, S1, M2-Baker`) | ZB (`6–7`) / Rhin (`8`) | Reitwiesner-XOR NAF $w_{\pm}(X) = \operatorname{popcount}(X \oplus 3X)$, $w_{\pm}(3^M) \ge 4$ ($M \ge 5$), $M \le 10^8$ (`158.5M`-bit) exclusion, & $g_{\mathrm{top1}}(3^M) = O(\log W)$ |
| `Thms 9–11` | Part II (`B1–B4, M2`) | Zero Baker | Backward preimage bijection, $|T_{\mathrm{wall}}(S_L)|/|S_L| = O(L^{-0.356} 0.97629^L)$, & $1 - O(L^{-1/2} 0.96591^L) \to 100\%$ Climbing Garden-of-Eden |
| `Thms 12–14` | Part II (`T2.1–2.3, Neuralese`) | Zero Baker | $3^r$-suffix law, $L^2$ orthogonality ($\rho_{11}(30) = 0.99852$), **$9^{-m}$ Holographic Secret-Sharing Blackout**, & $0,1$-hole extinction |
| `Thms 15–17` | Part II (`M1, M3, T2.4`) | ZB (`16, 17(2)`) / Rhin† | Climber positivity, universal **$n \le 7$ Zero-Baker Sturmian rail ceiling**, & Vandermonde $+1.488\text{b}/\mathrm{ov}$, $+0.488\text{b}/\Delta L$ deficit |
| `Thms 18–21` | Part III (`U0–U3`) | ZB (`18–20`) / Subsp‡ | CRT torus bijection, $O(L \cdot R)$ bidiagonal DP, Depth Uncertainty, $4/3^b$ rigidity, $2^{+0.050045 L_1}$ Parseval $B=1$ barrier, & Ballot exclusion |
| `Thms 22–26` | Part IV (`S1–S3, S2.0–2.2`) | ZB (`23–26`) / Ridout‡ | Ultrametric shift locking, 4pt-to-2pt collapse, shifted-$L^4$ collapse ($6{,}582\times \to O(1)\times$), Dual-Fejér positivity, & **$1/\sqrt{K_0}$ shift-RMS law** |
| `Thms 27–30` | Part V (`X1.1–X1.4`) | Zero Baker | Zero-remainder $3^{R_1-a_0}$ & $2^{L_1-s_0}$ coset layer-freezing, Bilinear Coset Dispersion (`0.0416 E_diag`), & $39.5\times$ shifted-$L^8$ taming |
| `Thms 31–33` | Part V (`W1–W3`) | Zero Baker | Telescoped $w$-wall Big Torus ($O(w L^2)$ DP, $w_{\mathrm{crit}} = 19.9822$), Two-Term Discrete-Atom IPR law, & **$625\times$ Abel $< 1$-worm Vaaler bound** (`0.0024` at $w=4, L=8$) |
| `Thms 34–35` | Part VI (`T1.1–T1.2`) | Zero Baker | Pointwise $v_0$-wise coset Parseval, Punctured Dispersion (`0.0980 E_diag`, `c = +0.1201` at $\eta=0.25$), 1D `HH` barrier, & 4-sector $\mathbb{Z}/Q\mathbb{Z}$ completion |
| `Thms 36–38` | Part VI (`T2.1–T2.3`) | Zero Baker | 2-Value Sky Law ($|\Sigma_{\mathrm{cand}}| = O_w(L_0^{2w})$), inhomogeneous Big Torus, $3^{2R}$-injectivity, carry-fiber saturation $c_3^{\mathrm{big}} \approx c_3(2, L)$ (`41.4B` pairs / `27.1B` triples), & `1.46B` dyadic slit collapse |
| `Thm 39` | Part VI (`T3.1`) | ZB + LMN† | **Target 3A Closed:** Non-monotone Ballot excursions $x_r \ge x_0$, Zero-Baker $3$-adic dual recovery, Jensen concavity tax ($11.71\text{b}$), & pooled $w \ge 20$ extinction |
| `Thm 40` | Part VI (`T3.2`) | Bugeaud–Laurent‡ | **Target 3B Effectivized:** $p$-adic 2-logarithm replacement for Ridout (`Thms 21(2.2), 22(3c), 25(3)`), $\bmod\, 3^{25}/2^{40}$ overlap (all $L_1 \ge 19$ in $\mathbb{Z}$), & independence from 3-var Schlickewei |
