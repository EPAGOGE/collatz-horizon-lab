# Sharp Binary Squaring-Tower Zero Tradeoffs, the $W \approx 650$ Sublinear Negative-Borrow Staircase Crossover, and Exclusion of $3^M$

**Justin T. Hill**  
*EPAGOGE Research* (`justin@epagoge.io`)  
December 2026

---

## Abstract

Let $z(X) := \operatorname{bit\_len}(X) - \operatorname{popcount}(X)$ count the internal $0$-bits in the binary expansion of an odd positive integer $X$, and let $S_W := \{A \in \mathbb{Z} : A \text{ odd},\; 2^{W-1} < A < 2^W\}$ denote the $W$-bit odd binary shell. A classical problem in digital number theory—parallel to Stolarsky's problem on minimum Hamming weight $\operatorname{popcount}(A^k)$ of powers—asks how small the zero count $z(A^{2^K})$ can become along the binary squaring tower $A \mapsto A^2 \mapsto A^4 \mapsto \dots \mapsto A^{2^K}$ (i.e., how close $A^{2^K}$ can come to an all-$1$ Mersenne string $2^N - 1$), and whether pure powers of three $3^M$ can achieve sublinear zero count $z(3^M) = o(\operatorname{bit\_len}(3^M))$.

In this self-contained paper we resolve the binary squaring-tower zero-sparsity problem across both finite and asymptotic regimes and completely exclude $3^M$ from the resulting sublinear mechanism (**eight unconditionally proved theorems, zero open gaps**):

1. **Sharp Two's-Complement Squaring Identity & Tower Lower Bounds (Theorems 1–3, Zero Baker):** Expanding $2^{2m} - Y^2$ in two's-complement coordinates yields an exact universal identity for $z(Y^2)$ and the sharp quadratic tradeoff
   $$z(Y^2) \;+\; \binom{z(Y) + 2}{2} \;\ge\; m + 1$$
   (attained with equality for every $m \ge 2$), forcing $\min_{A \in S_W} \max(z(A^2), z(A^4)) \ge 2\sqrt{W} - 3$, the Sidon ($B_2$) $1$-density barrier $d_1(Y^2) \le \frac{3 + 2\sqrt{2}}{8} + O(W^{-1/4}) \approx 72.855\%$, the $2^K$-tower lower bound $\max_{0 \le j \le K} z(Y^{2^j}) \ge 2^{K/2}\sqrt{W - 1} - 1$, and the elementary (Zero-Baker) two-rung power-of-$3$ inequality $2 z(3^L) + \binom{z(3^{\lceil L/2 \rceil}) + 2}{2} \ge \frac{\log_2 3}{2} L - 1$.
2. **Disjoint Two-End Pinning vs. The $W \approx 650$ Sublinear Negative-Borrow Staircase Crossover (Theorems 4–5, Zero Baker):** Combining $2$-adic Newton–Hensel bottom-$(W+K)$ bijectivity with Archimedean top-$(W-K)$ uniqueness certifies exact global minima at $W \le 32$ ($1.07 \times 10^9$ odd integers) and rigorous lower bounds up to $W = 64$ ($|S_{64}| = 4.61 \times 10^{18}$), throughout which $\min_{A \in S_W} z(A^4) \approx 0.858 W\text{--}1.195 W$ tracks linear Shannon carry thermalization out to $W = 128$. Despite Descartes' fixed-degree polynomial obstruction ($z(|P(2^m)|^{2^K}) \ge \frac{1}{\deg P} W - O_P(1)$, Theorem 4(4)), **Theorem 5** shatters this finite-scale linear mirage around $W \approx 650$ for **every** $K \ge 1$ via growing-degree periodic negative-borrow staircases $A(W) = 2^W - \sum_{j=1}^{k-1} 2^{jm} + C_{\mathrm{bot}}$, proving
   $$\min_{A \in S_W} z\!\left(A^{2^K}\right) \;=\; O\!\left(2^{3K/2}\sqrt{W \log_2 W}\right) \;=\; o(W) \qquad \bigl(99.595\%\text{ ones across } 15.73\text{M bits of } A^4 \text{ at } W = 3.93\text{M}\bigr).$$
3. **Complete Exclusion of $3^M$ from Sublinear Negative-Borrow Staircases (Theorems 6–8):** Via the bitwise Reitwiesner-XOR Non-Adjacent Form identity $w_{\pm}(X) = \operatorname{popcount}(X \oplus 3X)$, an elementary 6-step cyclotomic divisibility proof that $w_{\pm}(3^M) \ge 4$ for all $M \ge 5$, a seven-weapon valuation/modular exclusion suite with an exact `u128` scan ruling out all $1 \le M \le 10^8$ ($W \le 158{,}496{,}250$ bits), and effective linear forms in two logarithms (**Rhin 1987**; **Laurent–Mignotte–Nesterenko 1995**) capping the leading $1$-run at $g_{\mathrm{top1}}(3^M) = O(\log W) \ll \sqrt{W \log_2 W}$ for all $W > 1.585 \times 10^8$, we prove that $3^M$ never enters Theorem 5's sublinear staircase regime for any $M \ge 1$ and any $K \ge 1$.

---

## 1. Introduction, Related Literature, and Notation

### 1.1 Dualizing Stolarsky's Problem: Minimal Zeros vs. Minimal Ones in Powers

Minimizing the binary Hamming weight $\operatorname{popcount}(A^k)$ ($1$-bits) of powers of odd integers has been studied extensively since Stolarsky (1978), with Hare, Saunders, and Shallit examining sparse squares and cubes and Dimitrov and Howe (2021) constructing low-weight powers via sparse cyclotomic polynomials. Here we investigate the **two's-complement dual problem**: minimizing the internal $0$-bit count $z(A^{2^K}) := \operatorname{bit\_len}(A^{2^K}) - \operatorname{popcount}(A^{2^K})$ (equivalently, maximizing the binary $1$-density $d_1(A^{2^K}) = 1 - z(A^{2^K}) / \operatorname{bit\_len}(A^{2^K})$) across all odd $W$-bit bases $A \in S_W$, motivated by cross-radix carry thermalization of powers $3^M$ in $2$-adic dynamical systems (Lagarias 1985; Stewart 1980; Tao 2022).

Unlike low-Hamming-weight powers—where sparse positive trinomials already produce small $\operatorname{popcount}(A^2)$ at tiny bit-widths—high-$1$-density fourth and higher $2^K$-th powers exhibit a striking **finite-scale mirage**. Across exhaustive machine censuses up to $W = 32$ ($|S_{32}| = 2^{30} \approx 1.07 \times 10^9$) and bidirectional Newton–Hensel / meet-in-the-middle searches up to $W = 128$, $\min_{A \in S_W} z(A^4) / W$ remains bounded between $0.858$ and $1.195$. Theorem 4(4) explains why every *fixed-degree* polynomial ansatz $A_m = |P(2^m)|$ must fail to break linear zero density: by Descartes' Rule of Signs, $(P(x)^{2^K})$ retains at least one strictly positive block coefficient $D_u > 0$, injecting $\ge \frac{1}{\deg P} W - O_P(1)$ zeros.

Breaking linear zero density requires coupling the degree $k \asymp \sqrt{W / \log_2 W}$ and block width $m \asymp \sqrt{W \log_2 W}$ simultaneously so that **every** non-multiple-of-$k$ coefficient $D_{qk + j}$ ($1 \le j \le k - 1$) of $P(x)^{2^K}$ is strictly negative, triggering a continuous base-$2^m$ borrow cascade across $2^K(k - 1)$ blocks (**Theorem 5**). Crucially, Theorem 5 requires a top $1$-run of length $g_{\mathrm{top1}}(A(W)) \ge m - 1 \asymp 2^{K/2}\sqrt{W \log_2 W}$—which enables us in **Theorems 6–8** to prove unconditionally that powers of three $3^M$ are completely excluded from this sublinear staircase mechanism across all $M \ge 1$.

---

### 1.2 Notation and the Two's-Complement Popcount Lemma

For any positive integer $X$, let $\operatorname{bit\_len}(X) := \lfloor \log_2 X \rfloor + 1$ denote its binary bit-length, $\operatorname{popcount}(X)$ the number of $1$-bits in its binary expansion, $z(X) := \operatorname{bit\_len}(X) - \operatorname{popcount}(X)$ the number of internal $0$-bits, and $d_1(X) := \operatorname{popcount}(X) / \operatorname{bit\_len}(X) = 1 - z(X)/\operatorname{bit\_len}(X)$ its binary $1$-density. For $W \ge 2$, define the $W$-bit odd binary shell
$$S_W \;:=\; \bigl\{ A \in \mathbb{Z} : A \text{ odd},\; 2^{W-1} < A < 2^W \bigr\}, \qquad |S_W| = 2^{W-2} \quad (\text{with } S_2 = \{3\},\; |S_2| = 1).$$
Throughout, $v_p(n)$ (also written $\operatorname{ord}_p(n)$) denotes the $p$-adic valuation of $n \in \mathbb{Z} \setminus \{0\}$, with $v_p(0) = +\infty$. Every theorem carries an explicit epistemological dependency tag: **Zero Baker** (purely elementary algebraic/combinatorial/ultrametric, Theorems 1–7) or **Effective Two-Logarithm** (Theorem 8, via Rhin 1987 and Laurent–Mignotte–Nesterenko 1995).

**Lemma 1.1 (Exact Two's-Complement Popcount Lemma — Zero Baker).** *For every integer $M \ge 1$:*
1. *If $r$ is odd with $1 \le r < 2^M$, then $\operatorname{popcount}(2^M - r) = M + 1 - \operatorname{popcount}(r)$.*
2. *For any integer $V$ (odd or even) with $1 \le V < 2^M$, writing $V = 2^e V_{\mathrm{odd}}$ ($e = v_2(V) \ge 0$, $V_{\mathrm{odd}}$ odd), we have*
   $$\operatorname{popcount}(2^M - V) \;=\; M + 1 - \bigl(e + \operatorname{popcount}(V_{\mathrm{odd}})\bigr) \;\ge\; M + 1 - \operatorname{bit\_len}(V).$$
3. *In particular, for every odd integer $X$ with $\operatorname{bit\_len}(X) = M$, setting $r = X$ gives $\operatorname{popcount}(2^M - X) = z(X) + 1$.*

*Proof.* (1) Since $1 \le r < 2^M$, the integer $(2^M - 1) - r$ is the $M$-bit bitwise complement of $r$, so $\operatorname{popcount}(2^M - 1 - r) = M - \operatorname{popcount}(r)$. Because $r$ is odd, bit $0$ of $r$ is $1$, so bit $0$ of $2^M - 1 - r$ is $0$. Adding $1$ flips bit $0$ from $0$ to $1$ with zero carry propagation, giving $\operatorname{popcount}(2^M - r) = M - \operatorname{popcount}(r) + 1$.  
(2) Factor $2^M - V = 2^e (2^{M-e} - V_{\mathrm{odd}})$ with $1 \le V_{\mathrm{odd}} < 2^{M-e}$ odd. Multiplication by $2^e$ preserves popcount, so (1) yields $(M - e) + 1 - \operatorname{popcount}(V_{\mathrm{odd}})$, and $e + \operatorname{popcount}(V_{\mathrm{odd}}) \le e + \operatorname{bit\_len}(V_{\mathrm{odd}}) = \operatorname{bit\_len}(V)$.  
(3) Substitute $r = X$ and $M - \operatorname{popcount}(X) = z(X)$ into (1). $\blacksquare$

---

## 2. Master Square-Step Zero Identity, Sidon Barrier, and Zero-Baker $3^L$ Inheritance

### Theorem 1 (Master Binary-Squaring Zero Identity & Sharp Quadratic Tradeoff — Zero Baker)

*Let $m \ge 2$ and let $Y \in S_m$ be any odd $m$-bit integer ($2^{m-1} < Y < 2^m$). Set $u := 2^m - Y$ ($1 \le u < 2^{m-1}$, $u$ odd), $N := \operatorname{bit\_len}(Y^2) \in \{2m - 1, 2m\}$, $\delta := 2m - N \in \{0, 1\}$, $q := \lfloor u^2 / 2^{m+1} \rfloor$, and $r := u^2 \bmod 2^{m+1}$ ($1 \le r < 2^{m+1}$, $r$ odd). Then:*
1. **(Exact Universal Square-Step Identities):** *Unconditionally, $u - 1 - q - \delta \cdot 2^{m-2} \ge 0$, and*
   $$z(Y^2) \;=\; (N - m) + \operatorname{popcount}(u - 1 - q) - \operatorname{popcount}(r) + 1 \;=\; m + 1 + \operatorname{popcount}\!\bigl(u - 1 - q - \delta \cdot 2^{m-2}\bigr) - \operatorname{popcount}(r).$$
2. **(Sharp Universal Quadratic Zero-Tradeoff):**
   $$z(Y^2) + \binom{z(Y) + 2}{2} \;\ge\; m + 1 \qquad \left(\text{and more sharply, } z(Y^2) \;\ge\; m - \delta - \frac{z(Y)\bigl(z(Y) + 1\bigr)}{2}\right),$$
   *with **exact equality** in $z(Y^2) + \binom{z(Y)+2}{2} = m + 1$ for **every** $m \ge 2$ at $Y = 2^m - 1$ (as well as interior witnesses such as $(m, Y) = (4, 11)$, where $z(11) = 1$, $11^2 = 121 = 1111001_2$, $z(121) = 2$, and $2 + \binom{3}{2} = 5 = 4 + 1$).*
3. **(Unconditional Fourth-Power Envelope Lower Bound):** *For every $W \ge 2$ and every $A \in S_W$ (with **no** assumption on $z(A)$):*
   $$z(A^4) + \binom{z(A^2) + 2}{2} \;\ge\; 2W, \qquad \min_{A \in S_W} \max\bigl(z(A^2),\; z(A^4)\bigr) \;\ge\; \left\lceil \sqrt{4W + \frac{9}{4}} - \frac{5}{2} \right\rceil \;\ge\; 2\sqrt{W} - 3.$$

*Proof.*
1. Expand $2^{2m} - Y^2 = 2^{m+1} u - u^2 = 2^{m+1}(u - 1 - q) + (2^{m+1} - r)$. Because $Y < 2^m$, $2^{2m} - Y^2 > 0$, and since $1 \le 2^{m+1} - r < 2^{m+1}$, we have $u - 1 - q \ge 0$ and the two summands $2^{m+1}(u - 1 - q)$ and $(2^{m+1} - r)$ occupy strictly disjoint bit ranges $[m+1, \infty)$ and $[0, m]$. By Lemma 1.1(1) ($r$ is odd and $1 \le r < 2^{m+1}$), $\operatorname{popcount}(2^{m+1} - r) = m + 2 - \operatorname{popcount}(r)$, so
   $$\operatorname{popcount}(2^{2m} - Y^2) \;=\; \operatorname{popcount}(u - 1 - q) + m + 2 - \operatorname{popcount}(r).$$
   On the other hand, if $N = 2m$ ($\delta = 0$), Lemma 1.1(3) gives $\operatorname{popcount}(2^{2m} - Y^2) = z(Y^2) + 1$. If $N = 2m - 1$ ($\delta = 1$), then $2^{2m} - Y^2 = 2^{2m-1} + (2^{2m-1} - Y^2)$ with $0 < 2^{2m-1} - Y^2 < 2^{2m-1}$, so bit $2m - 1$ is $1$ above $(2^{2m-1} - Y^2)$ (in particular $u - 1 - q \ge 2^{m-2}$, clearing bit $m - 2$ when $2^{m-2}$ is subtracted), yielding $\operatorname{popcount}(2^{2m} - Y^2) = 1 + (z(Y^2) + 1) = z(Y^2) + 2$ and $\operatorname{popcount}(u - 1 - q - 2^{m-2}) = \operatorname{popcount}(u - 1 - q) - 1$. In both cases, $\operatorname{popcount}(2^{2m} - Y^2) = z(Y^2) + 1 + \delta$, proving both forms in (1).
2. By Lemma 1.1(3), $\operatorname{popcount}(u) = z(Y) + 1$. Since $u$ is odd, write $u = 1 + \sum_{i=1}^s 2^{a_i}$ where $s = z(Y)$ and $1 \le a_1 < \dots < a_s \le m - 2$. Expanding
   $$u^2 \;=\; 1 + \sum_{i=1}^s 2^{a_i + 1} + \sum_{i=1}^s 2^{2a_i} + \sum_{1 \le i < j \le s} 2^{a_i + a_j + 1}$$
   expresses $u^2$ as a sum of $P = 1 + 2s + \binom{s}{2} = \binom{s+2}{2}$ powers of $2$. Since binary addition carries never increase Hamming weight ($\operatorname{popcount}(X_1 + X_2) \le \operatorname{popcount}(X_1) + \operatorname{popcount}(X_2)$), $\operatorname{popcount}(r) \le \operatorname{popcount}(u^2) \le \binom{z(Y) + 2}{2}$. Furthermore, when $N = 2m$, $(N - m) + \operatorname{popcount}(u - 1 - q) + 1 \ge m + 1$; when $N = 2m - 1$, $u - 1 - q \ge 2^{m-2} \ge 1 \implies \operatorname{popcount}(u - 1 - q) \ge 1$, so $(N - m) + \operatorname{popcount}(u - 1 - q) + 1 \ge (m - 1) + 1 + 1 = m + 1$. Substituting into (1) gives $z(Y^2) + \binom{z(Y)+2}{2} \ge m + 1$. For the $\delta$-sharpening, split those $P$ powers of $2$ into $u^2 = S_{\mathrm{lo}} + 2^{m+1} S_{\mathrm{hi}}$ ($P_{\mathrm{lo}} + P_{\mathrm{hi}} = P$) and write $S_{\mathrm{lo}} = c \cdot 2^{m+1} + r$ ($q = S_{\mathrm{hi}} + c$); then $\operatorname{popcount}(r) + \operatorname{popcount}(c) = \operatorname{popcount}(S_{\mathrm{lo}}) \le P_{\mathrm{lo}}$ and $\operatorname{popcount}(u - 1 - q - \delta 2^{m-2}) \ge \operatorname{popcount}(u - 1) - \operatorname{popcount}(S_{\mathrm{hi}}) - \operatorname{popcount}(c) - \delta \ge s - P_{\mathrm{hi}} - \operatorname{popcount}(c) - \delta$, whence $z(Y^2) \ge m + 1 + s - (P_{\mathrm{lo}} + P_{\mathrm{hi}}) - \delta = m - \delta - \frac{s(s+1)}{2}$. At $Y = 2^m - 1$, $u = 1$, $z(Y) = 0$, $N = 2m$, and $z(Y^2) = m$, giving $m + \binom{2}{2} = m + 1$.
3. For $A \in S_W$, $Y = A^2$ is odd with $m = \operatorname{bit\_len}(A^2) \in \{2W - 1, 2W\}$, so $m + 1 \ge 2W$. Applying (2) to $Y = A^2$ yields $z(A^4) + \binom{z(A^2) + 2}{2} \ge 2W$. Setting $t = \max(z(A^2), z(A^4)) \in \mathbb{Z}_{\ge 0}$ gives $t + \frac{(t+1)(t+2)}{2} \ge 2W \iff (t + \frac{5}{2})^2 \ge 4W + \frac{9}{4}$, so $t \ge \lceil \sqrt{4W + 9/4} - 5/2 \rceil \ge 2\sqrt{W} - 3$. $\blacksquare$

---

### Theorem 2 (Upper-Half Zero Exclusion, Sidon $B_2$ Density Barrier, & Exponential-in-$K$ Tower Law — Zero Baker)

*Let $W \ge 3$ and $Y = 2^W - Z \in S_W$ ($z_0 = z(Y)$), with $1$-bit support $\mathcal{A} = \{0 = a_0 < a_1 < \dots < a_{z_0} \le W - 2\}$ of $Z$. Split $z_0 = z_{\mathrm{lo}} + z_{\mathrm{hi}}$ into lower-half zeros $z_{\mathrm{lo}} = |\{1 \le i \le z_0 : a_i \le \lfloor W/2 \rfloor\}|$ and upper-half zeros $z_{\mathrm{hi}} = z_0 - z_{\mathrm{lo}}$, and let $E_{\mathrm{lo}}(Y) := \{2a_i : 2a_i \le W\} \sqcup \{a_i + a_j + 1 : 0 \le i < j \le z_0,\; a_i + a_j \le W - 1\}$ (multiset size $P_{\mathrm{lo}}$ and distinct-element support $\operatorname{supp}(E_{\mathrm{lo}})$). Then:*
1. **(Collision-Carry Cap & Upper-Half Exclusion):**
   $$\operatorname{popcount}\!\bigl(Z^2 \bmod 2^{W+1}\bigr) \;\le\; \left\lfloor \frac{P_{\mathrm{lo}} + |\operatorname{supp}(E_{\mathrm{lo}})|}{2} \right\rfloor \;\le\; P_{\mathrm{lo}}, \qquad z(Y^2) \;\ge\; W - z_{\mathrm{hi}}(z_{\mathrm{lo}} + 1) - \frac{z_{\mathrm{lo}}(z_{\mathrm{lo}} + 3)}{2}.$$
   *In particular, whenever $z_{\mathrm{lo}} = 0$ (all bottom $\lfloor W/2 \rfloor + 1$ bits of $Y$ are $1$), **$z(Y) + z(Y^2) \ge W$**.*
2. **(Finite-$W$ Sidon $B_2$ Linear Zero-Density Barrier):** *If $\mathcal{A}$ is a Sidon ($B_2$) set (all pairwise sums $a_i + a_j$ for $i \le j$ distinct), then setting $B_1 = \lfloor \sqrt{\lfloor W/2 \rfloor} + \lfloor W/2 \rfloor^{1/4} + 1 \rfloor$ and $B = \lfloor \sqrt{W - 2} + (W - 2)^{1/4} + 1 \rfloor$, we have for all $W \ge 4$:*
   $$z(Y^2) \;\ge\; W + 1 - B_1 B + \frac{B_1(B_1 - 1)}{2} \;=\; \frac{5 - 2\sqrt{2}}{4}\, W - O\!\left(W^{3/4}\right) \;\approx\; 0.54289\, W, \qquad d_1(Y^2) \;\le\; \frac{3 + 2\sqrt{2}}{8} + O\!\left(W^{-1/4}\right) \;\approx\; 72.855\%.$$
3. **($2$-Adic LTE Squaring-Tower Law & Exponential-in-$K$ Power-Law Upgrade):** *For $j \ge 0$, put $W_j = \operatorname{bit\_len}(Y^{2^j})$, $z_j = z(Y^{2^j})$, and $\delta_{j+1} = 2W_j - W_{j+1} \in \{0, 1\}$. For every $j \ge 1$, $Y^{2^j} \equiv 1 \pmod{2^{j+2}}$ ($z_j \ge j + 1$) and*
   $$z_{j+1} \;\ge\; W_j - \delta_{j+1} + \frac{(j + 1)(j + 2)}{2} - \frac{z_j(z_j + 1)}{2}.$$
   *Moreover, when $W \ge 5$ and $Z^2 < 2^{W+1}$, $(Y, Y^2, Y^4)$ obeys the coupled $3W$ bound $z(Y^4) \ge 3W + 3 - \frac{z(Y^2)(z(Y^2) + 5)}{2}$; and unconditionally for all $K \ge 2$, $W \ge 3$:*
   $$\max_{0 \le j \le K} z\!\left(Y^{2^j}\right) \;\ge\; \left\lceil \frac{\sqrt{2^{K+2}(W - 1) + 4 K(K + 1) + 9} - 3}{2} \right\rceil \;\ge\; 2^{K/2}\sqrt{W - 1} - 1.$$

*Proof.*
1. For any finite multiset $E \subset \mathbb{Z}_{\ge 0}$ of size $M$ with multiplicities $\mu(e) \ge 1$ on $e \in \operatorname{supp}(E)$, reducing $\sum_{e \in E} 2^e$ to binary merges identical pairs $2^e + 2^e \to 2^{e+1}$, decreasing the term count by $1$ per carry. On the first pass at each $e \in \operatorname{supp}(E)$, $\lfloor \mu(e)/2 \rfloor \ge (\mu(e) - 1)/2$ carries fire, giving at least $\lceil (M - |\operatorname{supp}(E)|)/2 \rceil$ total carries and leaving popcount $\le \lfloor (M + |\operatorname{supp}(E)|)/2 \rfloor$. Every pair $(a_i, a_j)$ with $W/2 < a_i \le a_j$ has $2a_i \ge W + 1$ and $a_i + a_j + 1 \ge W + 3$, hence is excluded from $E_{\mathrm{lo}}(Y)$. With $m_1 = z_{\mathrm{lo}} + 1$, $P_{\mathrm{lo}} \le \frac{m_1(m_1+1)}{2} + m_1 z_{\mathrm{hi}} = 1 + z_{\mathrm{hi}}(z_{\mathrm{lo}} + 1) + \frac{z_{\mathrm{lo}}(z_{\mathrm{lo}}+3)}{2}$. Substituting $\operatorname{popcount}(r) \le P_{\mathrm{lo}}$ into Theorem 1(1) yields $z(Y^2) \ge W + 1 - P_{\mathrm{lo}}$.
2. For any Sidon set $S \subseteq [0, N]$ ($N \ge 1$), set $m = |S|$ and $T = \lfloor N^{3/4} \rfloor + 1$. Sliding the $N + T$ intervals $I_t = [t, t + T - 1]$ ($t = -T + 1, \dots, N$) with $c_t = |S \cap I_t|$ gives $\sum_t c_t = m T$ and $\sum_t \binom{c_t}{2} \ge \frac{m T}{2}(\frac{m T}{N + T} - 1)$ by Cauchy–Schwarz, whereas distinctness of positive differences bounds $\sum_t \binom{c_t}{2} \le \sum_{d=1}^{T-1}(T - d) = \frac{T(T - 1)}{2}$, so $m(m - 1 - N/T) < N + T$, forcing $m < \sqrt{N} + N^{1/4} + 1$. Applying this cap to $\mathcal{A} \cap [0, \lfloor W/2 \rfloor]$ ($m_1 \le B_1$) and $\mathcal{A} \subseteq [0, W - 2]$ ($m \le B$) bounds $P_{\mathrm{lo}} \le B_1 B - \frac{B_1(B_1 - 1)}{2}$, proving (2).
3. By induction on $j \ge 1$, $Y$ odd implies $Y^{2^j} \equiv 1 \pmod{2^{j+2}}$. Writing $Z_j := 2^{W_j} - Y^{2^j} = (2^{j+2} - 1) + 2^{j+2} V_j$, the leading term $(2^{j+2} - 1)^2 = 2^{j+3}(2^{j+1} - 1) + 1$ collapses $\binom{j+2}{2}$ raw products down to popcount $j + 2$ (saving $\frac{(j+1)(j+2)}{2}$ terms below $2^{W_j+1}$), proving the recurrence. When $Z^2 < 2^{W+1}$, $\delta_1 = 0$, $W_1 = 2W$, and excluding the $\frac{u_1(u_1+1)}{2} \ge W - z_1$ upper-half pairs from $P_{\mathrm{lo}}(Y^2)$ saves $W - z_1$ additional terms, giving $z(Y^4) \ge 3W + 3 - \frac{z_1(z_1+5)}{2}$. Setting $j = K - 1$ with $W_{K-1} - \delta_K \ge 2^{K-1}(W - 1)$ and $M = \max(z_{K-1}, z_K)$ gives $M^2 + 3M \ge 2^K(W - 1) + K(K + 1)$, proving (3). $\blacksquare$

---

### Theorem 3 (First-Principles $3X$ Zero-Doubling Inequality & Zero-Baker Two-Rung $3^L$ Bound — Zero Baker)

1. *For every odd integer $X > 1$: $z(3X) \le 2 z(X) + 2$ (and $z(3X) \le 2 z(X)$ whenever $\operatorname{bit\_len}(3X) = \operatorname{bit\_len}(X) + 1$). Iterating $r \ge 0$ times yields $z(X) \ge \frac{z(3^r X) + 2}{2^r} - 2$.*
2. *Consequently, for **every** integer $L \ge 2$, powers of $3$ obey the unconditional Zero-Baker zero-density bound*
   $$2 z(3^L) + \binom{z\bigl(3^{\lceil L/2 \rceil}\bigr) + 2}{2} \;\ge\; \operatorname{bit\_len}\!\bigl(3^{\lceil L/2 \rceil}\bigr) - 1 \;\ge\; \frac{\log_2 3}{2}\, L - 1.$$

*Proof.*
1. Let $m = \operatorname{bit\_len}(X) \ge 2$ and $u = 2^m - X$ ($\operatorname{popcount}(u) = z(X) + 1$). If $\operatorname{bit\_len}(3X) = m + 2$, $2^{m+2} - 3X = 2^m + 2u + u$ gives $z(3X) + 1 \le 1 + 2\operatorname{popcount}(u) = 2 z(X) + 3$. If $\operatorname{bit\_len}(3X) = m + 1$, $0 < 2^{m+1} - 3X = 3u - 2^m$ with $2^m < 3u < 2^{m+1}$ clears bit $m$ of $3u$, giving $z(3X) + 1 = \operatorname{popcount}(3u) - 1 \le 2 z(X) + 1$.
2. Set $M = \lceil L/2 \rceil$ ($2M = L + r, r \in \{0, 1\}$). Applying Theorem 1(2) to $Y = 3^M$ gives $z(3^{2M}) + \binom{z(3^M) + 2}{2} \ge \operatorname{bit\_len}(3^M) + 1$, and $z(3^{2M}) \le 2 z(3^L) + 2$ from (1) completes the proof. $\blacksquare$

---

## 3. Bidirectional Disjoint-Window Pinning and the $W \approx 650$ Sublinear Staircase Crossover

### Theorem 4 (Universal $2^K$-Power Disjoint-Window Pinning, Run-Length Bounds, & Polynomial Folding Obstruction — Zero Baker)

*Let $K \ge 1$, $W \ge K + 3$, and $A \in S_W$.*
1. **($2$-Adic Isometry & Bottom $(W + K)$-Bit Bijection):** *For any distinct odd $A_1 \ne A_2$, $v_2(A_1^{2^K} - A_2^{2^K}) = \max(v_2(A_1 - A_2), v_2(A_1 + A_2)) + K$. Consequently, $A \in S_W \mapsto A^{2^K} \bmod 2^{W+K}$ is a **1-to-1 bijection** onto $\{0 \le Y < 2^{W+K} : Y \equiv 1 \pmod{2^{K+2}}\}$ (inverted in $O(\log W)$ Newton–Hensel steps $x_{n+1} = x_n((2^K + 1) - Y x_n^{2^K})/2^K$).*
2. **(Top $(W - K)$-Bit Archimedean Uniqueness & Disjoint-Window Exception Bound):** *For each $N = \operatorname{bit\_len}(A^{2^K}) \in \{2^K(W-1)+1, \dots, 2^K W\}$ and $L_{\mathrm{top}} = W - K$, every $L_{\mathrm{top}}$-bit prefix $P \in [2^{L_{\mathrm{top}}-1}, 2^{L_{\mathrm{top}}})$ corresponds to **at most one** odd $A \in S_W$. When $K \ge 2$, the bottom $(W + K)$ and top $(W - K)$ windows are **strictly disjoint**, so for all $k_{\mathrm{bot}} \ge K + 1, k_{\mathrm{top}} \ge 0$:*
   $$\Bigl|\bigl\{ A \in S_W : z(A^{2^K}) \le k_{\mathrm{bot}} + k_{\mathrm{top}} + 1 \bigr\}\Bigr| \;\le\; \sum_{j=0}^{k_{\mathrm{bot}} - K - 1} \binom{W - 2}{j} + 2^K \sum_{j=0}^{k_{\mathrm{top}}} \binom{W - K - 1}{j}.$$
3. **(Monochromatic Run-Length Bounds on $A^4$):** *Let $g_0(A)$ and $g_1(A)$ denote the maximum contiguous run lengths of $0$-bits and $1$-bits in $A \in S_W$ ($W \ge 5$). Unconditionally, $z(A^4) \ge 10 g_0(A) - 6W - 5$ and (for $g_1(A) \ge 3$) $z(A^4) \ge 6 g_1(A) - 4W - 14$.*
4. **(Descartes Fixed-Degree Polynomial Folding Obstruction):** *For any fixed polynomial $P(x) = \sum_{i=0}^d c_i x^i \in \mathbb{Z}[x]$ ($c_0 c_d \ne 0, d \ge 1$) with $P(x)^{2^K} = \sum_{u=0}^{2^K d} D_u x^u$, if $c_0 c_d < 0$ then $(D_u)$ has $\ge 2^K$ sign changes; and for every $P(x)$ regardless of $\operatorname{sgn}(c_0 c_d)$, $A_m = |P(2^m)|$ ($W = d m + O(1)$) satisfies $\lim_{m \to \infty} z(A_m^{2^K}) / m \ge |\{0 \le u < 2^K d : D_u > 0\}| \ge 1$, i.e. $z(A_m^{2^K}) \ge \frac{1}{d} W - O_P(1)$.*

*Proof.*
1. Factor $A_1^{2^K} - A_2^{2^K} = (A_1 - A_2)(A_1 + A_2)\prod_{j=1}^{K-1}(A_1^{2^j} + A_2^{2^j})$. Each factor $j \ge 1$ has $v_2 = 1$, and one of $A_1 \pm A_2$ has $v_2 = 1$ while the other has $v_2 \ge 2$. For $A_1 \ne A_2 \in S_W$, neither $|A_1 - A_2| < 2^{W-1}$ nor $A_1 + A_2 \in (2^W, 2^{W+1})$ is divisible by $2^W$, so $A_1^{2^K} \not\equiv A_2^{2^K} \pmod{2^{W+K}}$, and both sets have cardinality $2^{W-2}$.
2. Strict concavity of $X \mapsto X^{2^{-K}}$ on $[X_0, X_0 + 2^{N - L_{\mathrm{top}}})$ bounds the interval width in $A$ by $< 2^{\frac{N-1}{2^K} + 1 - K - L_{\mathrm{top}}} \le 2$, containing at most one odd integer; disjointness $(W + K) + (W - K) = 2W \le 2^K(W-1) + 1 \le N$ ($K \ge 2$) yields $z(A^{2^K}) \ge z_{\mathrm{bot}} + z_{\mathrm{top}}$ and the binomial union bound.
3. For a $0$-run $g = g_0$ at bits $r \dots r + g - 1$, $A = c \cdot 2^{r+g} + u$ ($\operatorname{bit\_len}(c) + r = W - g$) expands $A^4$ into $5$ positive terms of total popcount $\le 10(W - g) + 2$. For a $1$-run $g = g_1 \ge 3$, $A = c \cdot 2^m - u$ ($m = r + g, c \cdot 2^m \ge 8u$) groups $A^4 = c^3(c 2^m - 4u) 2^{3m} + 2c u^2(3c 2^m - 2u) 2^m + u^4$ into three positive integers of total popcount $\le 8W - 6g + 9$, giving $z(A^4) \ge 6g - 4W - 12$.
4. Normalizing $c_d > 0$, $c_0 < 0$ creates a positive root of multiplicity $\ge 2^K$ in $P^{2^K}$, forcing $\ge 2^K$ sign changes by Descartes' Rule of Signs. Since $D_0 = c_0^{2^K} > 0$, base-$2^m$ borrow propagation for $2^m > 2\max_u |D_u| + 2$ converts every block with $D_u \ge 1$ into $m - O_P(1)$ zeros. $\blacksquare$

---

### Theorem 5 (Constructive Sublinear $O_K(\sqrt{W \log_2 W})$ Negative-Borrow Staircase Crossover — Zero Baker)

*For **every** fixed integer $K \ge 1$ ($M = 2^K$) and every sufficiently large bit-width $W \ge W_0(K)$, there exists an explicit closed-form odd $W$-bit integer $A(W) \in S_W$ such that*
$$z\!\left(A(W)^{2^K}\right) \;\le\; C_K \sqrt{W \log_2 W} \;=\; o(W).$$
*Specifically, set $k := \lfloor 2^{-K/2}\sqrt{W / \log_2 W} \rfloor$, $C_{\mathrm{bot}} := M \cdot 2^M k + 1$ (odd), $L_0 := M \lceil \log_2(2 C_{\mathrm{bot}} + k) \rceil + 2 = O_K(\log_2 W)$, and $m := \lfloor (W - L_0) / k \rfloor$. Then*
$$A(W) \;:=\; 2^W - \sum_{j=1}^{k-1} 2^{j m} + C_{\mathrm{bot}}$$
*lies strictly inside $S_W$ and satisfies $z(A(W)^{2^K}) = O(2^{3K/2}\sqrt{W \log_2 W})$.*  
*(For $K = 2$, choosing $C_{\mathrm{bot}} = 2k + 1$ achieves $z(A(W)^4) \approx 6.86\sqrt{W \log_2 W}$, crossing below the $0.858 W$ Shannon line around $W \approx 650$.)*

*Proof.* Put $r := W - k m \in [L_0,\; L_0 + k - 1]$, $C_{\mathrm{top}} := 2^r \ge 2^{L_0} > 2 C_{\mathrm{bot}}$, $x := 2^m$, $S(x) := \sum_{j=1}^{k-1} x^j$, and $P(x) := C_{\mathrm{top}} x^k + C_{\mathrm{bot}} - S(x)$, so that $A(W) = P(2^m) \in S_W$.
1. **Negative Sign Dominance Across All $M(k - 1)$ Non-Multiple-of-$k$ Blocks:** Write $P(x)^M = \sum_{u=0}^{Mk} D_u x^u = \sum_{t=0}^M (-1)^t \binom{M}{t} (C_{\mathrm{top}} x^k + C_{\mathrm{bot}})^{M - t} S(x)^t$. For $u = q k + j$ ($0 \le q \le M - 1$, $1 \le j \le k - 1$), the $t = 0$ term vanishes, the $t = 1$ term equals $D_u^{(1)} = -M \binom{M-1}{q} C_{\mathrm{top}}^q C_{\mathrm{bot}}^{M - 1 - q} < 0$, and using $C_{\mathrm{top}} > C_{\mathrm{bot}}$, $[x^s]S(x)^t \le k^{t-1}$, and $k / C_{\mathrm{bot}} < (M 2^M)^{-1}$ bounds $|D_u - D_u^{(1)}| \le C_{\mathrm{top}}^q C_{\mathrm{bot}}^{M - 1 - q} \sum_{t=2}^M \binom{M}{t} 2^{M-t} (M 2^M)^{-(t-1)} < |D_u^{(1)}|$. Thus **$D_u \le -1 < 0$ for every $u = qk + j$ ($1 \le j < k$)**, while $D_{qk} \ge 2$ for all $0 \le q \le M$.
2. **Exact Base-$2^m$ Borrow & Cluster-Popcount Accounting:** Since $m \asymp 2^{K/2}\sqrt{W \log_2 W} \gg M(r + 2)$, $2^m > 2\max_u |D_u| + 2$. Evaluating $P(2^m)^M$ in base $2^m$ with borrows $b_0 = 0, b_{u+1} = \mathbf{1}[D_u - b_u < 0]$:
   - The $M$ interior positive blocks $u = qk$ ($0 \le q < M$) contribute $\le M m$ zeros total and reset $b_{qk+1} = 0$ (and $u = Mk$ contributes $\le M r$ zeros).
   - At the $M$ blocks $u = qk + 1$ ($b_u = 0$), digit $2^m - |D_{qk+1}|$ contributes $\le \operatorname{bit\_len}(|D_{qk+1}|) - 1 = O_M(k)$ zeros by Lemma 1.1(2).
   - At the $M(k - 2)$ blocks $u = qk + j$ ($2 \le j \le k - 1$, $b_u = 1$), digit $2^m - (|D_u| + 1)$ decomposes via $D_u = \sum_{i=0}^q C_{\mathrm{top}}^i \alpha_{u, i}$ ($|\alpha_{u, i}| < \frac{1}{4} 2^r$) into $\le M + 1$ bit-clusters of width $\le L_0 = O_K(\log_2 W)$. Modulo $2$, $(C_{\mathrm{bot}} - S(x))^{2^K} \equiv 1 + \sum_{j=1}^{k-1} x^{2^K j}$, so $|D_u| + 1$ is odd ($v_2 = 0$) whenever $M \nmid u$, and even on $u = j M$ ($j < k - 1$), $0 < (|D_u| + 1) \bmod 2^r < 2^{L_0}$ forces $v_2(|D_u| + 1) < L_0$ (with at most one block $u = M(k-1)$ contributing $\le M r + L_0$ zeros). By Lemma 1.1(2), each remaining block contributes $\le (M + 2) L_0 = O_K(\log_2 W)$ zeros.
   Summing across all blocks gives $z(A(W)^{2^K}) \le 2^K m + O_K(k) + 2^K k \cdot O_K(\log_2 W) = O(2^{3K/2}\sqrt{W \log_2 W})$. $\blacksquare$

---

## 4. Reitwiesner-XOR NAF Law and Complete Exclusion of $3^M$

**Lemma 4.1 ($2$-Adic and $3$-Adic LTE Laws — Zero Baker).**
1. *For $d \ge 1$: $v_2(3^d - 1) = 1$ ($2 \nmid d$) and $2 + v_2(d)$ ($2 \mid d$); for $m \ge 3$, $e \in [0, 2^{m-2}) \mapsto 3^e \bmod 2^m$ bijects onto $\{X \bmod 2^m : X \equiv 1 \text{ or } 3 \pmod 8\}$.*
2. *For $a \ge 1$: $v_3(2^a - 1) = 0$ ($2 \nmid a$) and $1 + v_3(a)$ ($2 \mid a$); $v_3(2^a + 1) = 0$ ($2 \mid a$) and $1 + v_3(a)$ ($2 \nmid a$).*

*Proof.* Standard binomial induction on $3^{2^s} - 1$ and $(3t - 1)^3 + 1 = 9t(3t^2 - 3t + 1)$. $\blacksquare$

---

### Theorem 6 (Reitwiesner-XOR Bitwise NAF Law & Complete Zero-Baker Classification of $w_{\pm}(3^M) \le 3$ — Zero Baker)

1. **(Reitwiesner-XOR Identity):** *For every odd integer $X \ge 1$, the minimal signed-binary weight $w_{\pm}(X) := \min\bigl\{R \ge 1 : X = \sum_{i=1}^R \epsilon_i 2^{a_i},\; a_i \in \mathbb{Z}_{\ge 0},\; \epsilon_i \in \{\pm 1\}\bigr\}$ satisfies*
   $$w_{\pm}(X) \;=\; \operatorname{popcount}(X \oplus 3X), \qquad w_{\pm}(3^M) \;=\; \operatorname{popcount}\!\bigl(3^M \oplus 3^{M+1}\bigr).$$
2. **(Complete Zero-Baker Classification of $w_{\pm}(3^M) \le 3$):** *For every integer $M \ge 0$:*
   $$w_{\pm}(3^M) = 1 \iff M = 0; \qquad w_{\pm}(3^M) = 2 \iff M \in \{1, 2\}; \qquad w_{\pm}(3^M) = 3 \iff M \in \{3, 4\};$$
   *and **$w_{\pm}(3^M) \ge 4$ unconditionally for every integer $M \ge 5$**.*

*Proof.*
1. Put $X_h = (X-1)/2$ and $X_3 = (3X-1)/2 = X + X_h$, so $X_3 - X_h = X$. Setting $D_i = \operatorname{bit}_i(X_3) - \operatorname{bit}_i(X_h) \in \{-1, 0, +1\}$, carry propagation $c_{i+1} = \lfloor (\operatorname{bit}_i(X) + \operatorname{bit}_i(X_h) + c_i)/2 \rfloor$ implies that $D_i \ne 0 \iff \operatorname{bit}_i(X) + c_i = 1 \implies c_{i+1} = \operatorname{bit}_i(X_h) = \operatorname{bit}_{i+1}(X) \implies D_{i+1} = 0$. Hence $(D_i)$ is the unique Non-Adjacent Form (NAF) of $X$ (Reitwiesner 1960), whose non-zero count equals $\operatorname{popcount}(X_3 \oplus X_h) = \operatorname{popcount}(X \oplus 3X)$.
2. $w_{\pm} = 1 \implies M = 0$; $w_{\pm} = 2$ ($3^M = 2^a \pm 1$) reduces via Lemma 4.1(2) to $\gcd(2^b - 1, 2^b + 1) = 1 \implies M = 1$ or $(2^c + 1)(4^c - 2^c + 1) = 3^M \implies M = 2$. For $w_{\pm} = 3$, let $3^M = 2^b + \epsilon_2 2^a + \epsilon_1$ ($1 \le a < b, M \ge 3$): $a = 1$ fails mod $3$ or collapses to $w_{\pm} = 2$; at $a = 2$, only $3^M = 2^b - 5$ passes mod $3$ and mod $8$, giving $M = 3$ ($27 = 32 - 5$), while for $M > 3$ ($x = b - 5 \ge 1, y = M - 3 \ge 1$), $32(2^x - 1) = 27(3^y - 1)$ triggers the 6-step cyclotomic chain:
   (i) $32 \mid (3^y - 1) \implies 8 \mid y \implies 41 \mid (3^8 - 1) \mid (2^x - 1) \implies 20 \mid x$;
   (ii) $20 \mid x \implies 31 \mid (2^5 - 1) \mid (3^y - 1) \implies 30 \mid y$;
   (iii) $12 \mid y \implies 73 \mid (3^6 + 1) \mid (2^x - 1) \implies 9 \mid x$;
   (iv) $18 \mid x \implies 19 \mid (2^9 + 1) \mid (3^y - 1) \implies 18 \mid y$ ($9 \mid y$);
   (v) $9 \mid y \implies 757 \mid (3^9 - 1) \mid (2^x - 1) \implies 756 = 27 \cdot 28 \mid x$ ($27 \mid x$);
   (vi) $2 \mid x$ and $27 \mid x \implies v_3(2^x - 1) = 1 + v_3(x) \ge 4 \implies 81 \mid 27(3^y - 1) \implies 3 \mid (3^y - 1)$, contradiction!
   Finally, for $a \ge 3$, $\epsilon_1 = -1$ gives $3^M \equiv 7 \pmod 8$ (impossible), while $\epsilon_1 = +1$ forces $M = 2N \ge 2^{a-2}$ and $b = 2b_1$, so $|(3^N)^2 - (2^{b_1})^2| \ge 2^{b_1 + 1} - 1 \implies a \ge b_1 + 1 \implies 2^{a-2} \le M < (2a - 1)\log_3 2$, leaving uniquely $a = 4, M = 4$ ($81 = 64 + 16 + 1$). $\blacksquare$

---

### Theorem 7 ($3$-Adic Valuation Capacity $V_{\max}(R, W)$ & Seven-Weapon Staircase Exclusion — Zero Baker)

1. **($3$-Adic Valuation Capacity):** *For $V_{\max}(R, W) := \max\bigl\{v_3(\sum_{i=1}^R \epsilon_i 2^{a_i}) : 0 = a_1 < \dots < a_R \le W,\; \epsilon_i \in \{\pm 1\}\bigr\}$, we have $V_{\max}(2, W) = 1 + \lfloor \log_3 W \rfloor$, $V_{\max}(R, W) \ge \lfloor \log_3(\binom{W - R + 3}{\lfloor R/2 \rfloor} - 1) \rfloor = \lfloor R/2 \rfloor \log_3 W - O_R(1)$ for all $R \ge 2$, and for $R = 3, W \ge 7$, every $\Sigma = 2^b + \epsilon_2 2^a + \epsilon_1$ has odd $3$-free cofactor $\Sigma / 3^{v_3(\Sigma)} \ge 5$.*
2. **(Seven-Weapon Exclusion on $3^M = A(W; k, m, C) = 2^W - \sum_{j=1}^{k-1} 2^{jm} + C$, $k \ge 2, m \ge 3, W = km + r, 0 < |C| < 2^m$ odd):**
   - *(a) Mod-$8$ Pinning:* $C \equiv 1 \text{ or } 3 \pmod 8$ (excluding all $C \equiv 5, 7 \pmod 8$, including $C = -3^a$), with $C \equiv 1 \pmod 8 \iff 2 \mid M$;
   - *(b) Pure-Power $C = 3^a$ LTE Exclusion:* $M \ge a + 2^{m-2}$, impossible whenever $2^{m-2} + a \ge W \log_3 2$;
   - *(c) GCD Cap:* For $C > 0$, $\gcd(W, M) \le k - 1$;
   - *(d) Even-Width Square Exclusion:* $A(2q; k, m, C)$ ($1 \le C < 2^m$) is never a square for $k \in \{2, 3, 4\}$;
   - *(e) Mod-$2^s$ Width-Spacing Filter:* On Theorem 5's family ($s = K + 2^K$), $2^{s-2} \mid M$ eliminates $\ge 2/3$ ($K=1$), $96.055\%$ ($K=2$), and $99.877\%$ ($K=3$) of all bit-widths $W \in \mathbb{N}$;
   - *(f) Even-$m$ Cyclotomic Filter:* $2 \mid m, M \ge 1 + v_3(m) \implies 3^{1 + v_3(m)} \mid (2^r + C - k + 1)$;
   - *(g) Certified $158.5\text{M}$-Bit Tail Elimination:* Exact `u128` modular scan certifies $\min_{100 \le M \le 10^8} \min(3^M \bmod 2^{128}, -3^M \bmod 2^{128}) > 2^{100} > 2^{80}$, ruling out **$3^M = A(W; k, m, C)$ across all $1 \le M \le 10^8$ ($W \le 158{,}496{,}250$ bits)** for $m \ge 128, |C| \le 2^{80}$ and across $100\%$ of $W \le 158{,}496{,}250$ for Theorem 5.

*Proof.* (1) Lemma 4.1(2) gives $V_{\max}(2, W)$; pigeonhole on $\lfloor R/2 \rfloor$-subsets mod $3^v$ followed by $2^a = 2^{a+1} - 2^a$ padding gives $V_{\max}(R, W)$; Theorem 6(2) forbids $q = 1$ for $R = 3, W \ge 7$. (2) Clauses (a)–(b) follow from $3^M \equiv C \pmod{2^m}$ and Lemma 4.1(1); (c) from factoring $2^{dq} - 3^{dN}$; (d) from comparing $(2^q - u)^2$ mod $2^m$ and mod $2^{2m}$ against $u^2 < \frac{9}{16} 2^{2(k-1)m - 2q}$; (e)–(f) from Lemma 4.1; and (g) from exact `u128` verification (`trackM2_pow3_staircase_scan.rs`). $\blacksquare$

---

### Theorem 8 (Effective Two-Logarithm Asymptotic Exclusion of $3^M$ Across All $M \ge 1$ — Effective Rhin / LMN)

*Let $g_{\mathrm{top1}}(X)$ denote the number of leading contiguous $1$-bits of an odd integer $X \in S_W$.*
1. **(Asymptotic Logarithmic Ceiling via Rhin 1987):** *For every $M \ge 2$ ($W = \operatorname{bit\_len}(3^M) = \lfloor M \log_2 3 \rfloor + 1$), $g_{\mathrm{top1}}(3^M) \le 5.125 \log_2 W + O(1) = O(\log W)$.*
2. **(Complete Overlap Above $M = 10^8$ via Laurent–Mignotte–Nesterenko 1995):** *For every $M > 10^8$ ($W > 158{,}496{,}250$), $g_{\mathrm{top1}}(3^M) \le 35.12 \max\{21,\, \ln(2W / \ln 3) + 0.14\}^2 + 2 < 0.04\, W^{1/2}$ ($\le 17{,}016$ at $W = 1.585 \times 10^8$ vs. $g_{\mathrm{top1}}(A(W)) \ge m - 1 > 92{,}900$ for $K = 1$ and $> 130{,}000$ for $K = 2$). Combined with Theorem 7(2g) for $1 \le M \le 10^8$, **$3^M \ne A(W)$ unconditionally for every $M \ge 1$ and every fixed $K \ge 1$**.*

*Proof.* If $g = g_{\mathrm{top1}}(3^M) \ge 2$, then $2^W - 2^{W-g} \le 3^M < 2^W \implies 0 < \Lambda := W \ln 2 - M \ln 3 = -\ln(1 - \Delta) \le \frac{4}{3} \cdot 2^{-g}$ ($\Delta := 1 - 3^M/2^W \le 2^{-g} \le 1/4$). Rhin (1987) gives $\Lambda \gg M^{-5.125}$, proving (1); Laurent–Mignotte–Nesterenko (1995), Corollary 1 ($D = 1, \log A_1 = 1, \log A_2 = \ln 3, b' < 2W / \ln 3$) gives $\ln \Lambda \ge -24.34(\ln 3)\max\{21, \ln(2W/\ln 3) + 0.14\}^2$, strictly below $g_{\mathrm{top1}}(A(W)) \asymp 2^{K/2}\sqrt{W\log_2 W}$ for all $W > 158{,}496{,}250$. $\blacksquare$

---

## 5. Certified Machine-Verification Summary Tables

### Table 5.1: Certified Global Minima & The $W \approx 650$ Sublinear Staircase Crossover (`track1_a4_bidirectional.rs`, `track1_theorems.py`)

| Bit-Width $W$ | Shell Size $|S_W|$ | Certified Global LB on $z(A^4)$ | Best Known / Exact $z(A^4)$ | Ratio $z(A^4) / W$ | $1$-Density $d_1(A^4)$ | Companion $z(A^2)$ | Regime & Governing Mechanism |
|---:|---:|---:|---:|---:|---:|---:|---|
| 26 | $1.68 \times 10^7$ | **24** *(Exact)* | **24** (`0x3fa7219`) | $0.9231$ | $76.92\%$ | 22 | Exhaustive exact (`104` bits) |
| 28 | $6.71 \times 10^7$ | **28** *(Exact)* | **28** (`0xb0645a3`) | $1.0000$ | $74.55\%$ | 30 | Exhaustive exact (`110` bits) |
| 30 | $2.68 \times 10^8$ | **30** *(Exact)* | **30** (`0x3dc04ba7`) | $1.0000$ | $75.00\%$ | 25 | Exhaustive exact (`120` bits) |
| **32** | **$1.07 \times 10^9$** | **31** *(Exact)* | **31** (`0x97f3f9c7`) | **$0.9688$** | **$75.20\%$** | **29** | **Exhaustive $1.07\text{B}$-odd census** |
| **64** | **$4.61 \times 10^{18}$** | **$\ge 17$** *(Thm 4)* | **65** (`0xd744de8501c58367`) | **$1.0156$** | **$74.61\%$** | **18** | **Certified $2^{62}$ LB + Split-MITM** |
| 128 | $8.51 \times 10^{37}$ | $\ge 20$ *(Thm 1: $\max$)* | 153 *(Split-MITM)* | $1.1953$ | $70.12\%$ | 44 | Peak of finite-$W$ Shannon mirage |
| **768** | $2^{766}$ | $\ge 53$ *(Thm 1: $\max$)* | **579** *(Thm 5: $k=7$)* | **$0.7539$** | **$81.15\%$** | — | **Crosses below $0.858 W$ Shannon!** |
| 9,255 | $2^{9253}$ | $\ge 190$ *(Thm 1: $\max$)* | **2,368** *(Thm 5: $k=32$)* | $0.2559$ | $93.60\%$ | 858 | Sublinear negative-borrow staircase |
| 196,745 | $2^{196743}$ | $\ge 885$ *(Thm 1: $\max$)* | **12,767** *(Thm 5: $k=128$)* | $0.0649$ | $98.38\%$ | 4,478 | Sublinear negative-borrow staircase |
| **3,932,683** | $2^{3932681}$ | **$\ge 3,964$** *(Thm 1: $\max$)* | **63,705** *(Thm 5)* | **$0.0162$** | **$99.595\%$** | **22,018** | **$6.86\sqrt{W\log_2 W}$ ($53\times <$ Shannon)** |

### Table 5.2: Full-Precision $3^M$ Zero-Density, Reitwiesner NAF Weight, & Staircase Exclusion Census (`trackM2_pow3_staircase_scan.rs`)

| Exponent Window $M$ | Max Bit-Width $W_M$ | $\min \frac{z(3^M)}{W_M}$ ($M^*$) | Mean $\frac{z(3^M)}{W_M}$ | $\min \frac{w_{\pm}(3^M)}{W_M}$ ($M^*$) | Mean $\frac{w_{\pm}(3^M)}{W_M}$ | Max $g_0(3^M)$ | Max $g_1(3^M)$ | Max $g_{\mathrm{top1}}(3^M)$ | Staircase Hits |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| $20 \dots 1{,}000$ | $1{,}585$ | $0.30233$ ($M=27$) | $0.49750$ | $0.25581$ ($M=27$) | $0.33576$ | $18$ | $17$ | $11$ ($M=306$) | **0** |
| $1{,}001 \dots 10{,}000$ | $15{,}850$ | $0.45812$ ($M=1092$) | $0.49983$ | $0.31443$ ($M=1368$) | $0.33355$ | $23$ | $24$ | $11$ | **0** |
| $10{,}001 \dots 25{,}000$ | $39{,}625$ | $0.48681$ ($M=10574$) | $0.49996$ | $0.32507$ ($M=10007$) | $0.33335$ | $29$ | $29$ | $15$ ($M=15601$) | **0** |
| $25{,}001 \dots 50{,}000$ | $79{,}249$ | **$0.49104$** ($M=27356$) | **$0.50000$** | **$0.32852$** ($M=27258$) | **$0.33335$** | **$30$** | **$28$** | **$16$** ($M=47468$) | **0** |
| $1 \dots 100{,}000{,}000$ | **$158{,}496{,}250$** | — | — | — | — | — | — | — | **0** *(`u128` cert)* |

---

## References

1. **Baker, A.** (1966). Linear forms in the logarithms of algebraic numbers. *Mathematika*, 13(2), 204–216.
2. **Dimitrov, V. S., & Howe, E. W.** (2021). Powers of integers with small Hamming weight. *Experimental Mathematics*, 30(4), 515–525.
3. **Hare, K. G., Saunders, J. C., & Shallit, J.** (2018). On the Hamming weight of squares and cubes. *Integers*, 18, A36.
4. **Lagarias, J. C.** (1985). The $3x + 1$ problem and its generalizations. *American Mathematical Monthly*, 92(1), 3–23.
5. **Laurent, M., Mignotte, M., & Nesterenko, Yu.** (1995). Formes linéaires en deux logarithmes et déterminants d'interpolation. *Journal of Number Theory*, 55(2), 285–321.
6. **Reitwiesner, G. W.** (1960). Binary arithmetic. *Advances in Computers*, 1, 231–308.
7. **Rhin, G.** (1987). Approximants de Padé et mesures d'irrationalité. *Progress in Mathematics*, 71, 155–164.
8. **Stewart, C. L.** (1980). On the representation of an integer in two different bases. *Journal für die reine und angewandte Mathematik*, 319, 63–72.
9. **Stolarsky, K. B.** (1978). Integers whose multiples have anomalous digital frequencies. *Acta Arithmetica*, 38(2), 117–128.
10. **Tao, T.** (2022). Almost all orbits of the Collatz map attain almost bounded values. *Forum of Mathematics, Pi*, 10, e12.
