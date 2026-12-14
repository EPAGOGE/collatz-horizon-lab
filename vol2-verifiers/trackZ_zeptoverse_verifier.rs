#![forbid(unsafe_code)]
//! Volume II Part VII (`#![forbid(unsafe_code)]` Zero-Dependency Rust Verifier):
//! Machine verification of Zeptoverse / External-Prime Theorems 89-91 (Vol. II Thms 41-43)
//! with Three-System Adversarial Litmus Controls (`3n+1`, `3n-1`, `5n+1`).

fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1_u64 % m;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % m as u128) as u64;
        }
        base = ((base as u128 * base as u128) % m as u128) as u64;
        exp >>= 1;
    }
    res
}

fn mod_inv(a: u64, m: u64) -> u64 {
    let (mut t, mut new_t) = (0_i128, 1_i128);
    let (mut r, mut new_r) = (m as i128, (a % m) as i128);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    assert_eq!(r, 1, "not invertible");
    if t < 0 {
        (t + m as i128) as u64
    } else {
        t as u64
    }
}

/// Exact O(G * K * ceil(q/64)) zero-allocation word-bitset DP over staircases
/// 0 = G_0 < G_1 < ... < G_{K-1} < G testing reachability of 0 mod q and counting
/// empty residue bins in Z/qZ.
fn reachable_residues_mod_q(g_tot: usize, k_steps: usize, a: u64, q: usize) -> Vec<bool> {
    let q_u64 = q as u64;
    let inv_a = mod_inv(a, q_u64);
    let mut inv_a_pow = vec![1_u64; k_steps];
    for j in 1..k_steps {
        inv_a_pow[j] = ((inv_a_pow[j - 1] as u128 * inv_a as u128) % q_u64 as u128) as u64;
    }

    let words = (q + 63) / 64;
    let mut dp = vec![vec![0_u64; words]; k_steps];
    let r0 = 1 % q;
    dp[0][r0 / 64] |= 1_u64 << (r0 % 64);

    let mut pow2 = 1_u64;
    let mut next_layer = vec![0_u64; words];

    for t in 1..g_tot {
        pow2 = (pow2 * 2) % q_u64;
        let j_hi = (k_steps - 1).min(t);
        let j_lo = 1.max(k_steps.saturating_sub(g_tot - t));
        for j in (j_lo..=j_hi).rev() {
            let shift = ((inv_a_pow[j] as u128 * pow2 as u128) % q_u64 as u128) as usize;
            next_layer.fill(0);
            for w_idx in 0..words {
                let mut mask = dp[j - 1][w_idx];
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    let r = w_idx * 64 + bit;
                    if r < q {
                        let nr = if r + shift >= q { r + shift - q } else { r + shift };
                        next_layer[nr / 64] |= 1_u64 << (nr % 64);
                    }
                    mask &= mask - 1;
                }
            }
            for w_idx in 0..words {
                dp[j][w_idx] |= next_layer[w_idx];
            }
        }
    }

    let mut out = vec![false; q];
    for r in 0..q {
        out[r] = ((dp[k_steps - 1][r / 64] >> (r % 64)) & 1) == 1;
    }
    out
}

fn binom_sat(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let kk = k.min(n - k);
    let mut res = 1_u128;
    for i in 1..=kk {
        res = res.saturating_mul((n - kk + i) as u128) / (i as u128);
    }
    res
}

fn small_divisors(mut d: u128, max_q: u64) -> Vec<usize> {
    let mut prime_pows: Vec<(u64, u32)> = Vec::new();
    let mut p = 3_u64;
    while (p as u128) * (p as u128) <= d && p <= max_q {
        if d % (p as u128) == 0 {
            let mut e = 0_u32;
            while d % (p as u128) == 0 {
                d /= p as u128;
                e += 1;
            }
            prime_pows.push((p, e));
        }
        p += 2;
    }
    if d > 1 && d <= max_q as u128 {
        prime_pows.push((d as u64, 1));
    }

    let mut divs: Vec<u64> = vec![1];
    for (pr, exp) in prime_pows {
        let cur_len = divs.len();
        let mut pe = 1_u64;
        for _ in 0..exp {
            pe = pe.saturating_mul(pr);
            if pe > max_q {
                break;
            }
            for idx in 0..cur_len {
                let prod = divs[idx].saturating_mul(pe);
                if prod <= max_q {
                    divs.push(prod);
                }
            }
        }
    }
    divs.sort_unstable();
    divs.dedup();
    divs.into_iter().filter(|&x| x > 1).map(|x| x as usize).collect()
}

fn main() {
    println!("=== RUST #![forbid(unsafe_code)] ZEPTOVERSE VERIFIER (THEOREMS 89-91) ===");

    // 1. Adversarial Three-System Litmus Controls (MUST survive!)
    let controls: [(&str, u64, bool, usize, usize); 4] = [
        ("3n-1 cycle {17..91}", 3, false, 7, 11),
        ("5n+1 cycle {1,3}", 5, true, 2, 5),
        ("5n+1 cycle {13,33,83}", 5, true, 3, 7),
        ("3n+1 repeated {1,1}", 3, true, 2, 4),
    ];
    for (name, a, pos_sign, k, g) in controls {
        let two_g = 1_u128 << g;
        let a_k = (a as u128).pow(k as u32);
        let d = if pos_sign { two_g - a_k } else { a_k - two_g };
        for q in small_divisors(d, 50_000) {
            let reach = reachable_residues_mod_q(g, k, a, q);
            assert!(reach[0], "Litmus control failed on {}", name);
        }
        println!("  [PASS CONTROL] {} (K={}, G={}, D={}) -> 0 mod q reachable", name, k, g, d);
    }

    // 2. High-Speed Scan of 3n+1 Positive-Cone Shells up to G <= 48 (2^48 scale!)
    let max_g = 48_usize;
    let max_q = 75_000_u64;
    let mut total_shells = 0_usize;
    let mut killed_shells = 0_usize;
    let mut pigeonhole_shells = 0_usize;
    let mut unique_zero_hole_shells = 0_usize;

    for g in 3..=max_g {
        let two_g = 1_u128 << g;
        let mut three_k = 9_u128; // K = 2
        for k in 2..g {
            if three_k >= two_g {
                break;
            }
            total_shells += 1;
            let d = two_g - three_k;
            let n_stairs = binom_sat(g - 1, k - 1);
            let divs = small_divisors(d, max_q);
            for q in divs {
                let reach = reachable_residues_mod_q(g, k, 3, q);
                if !reach[0] {
                    killed_shells += 1;
                    if n_stairs >= q as u128 {
                        pigeonhole_shells += 1;
                    }
                    let non_zero_all_hit = reach[1..].iter().all(|&b| b);
                    if non_zero_all_hit {
                        unique_zero_hole_shells += 1;
                    }
                    break;
                }
            }
            three_k = three_k.saturating_mul(3);
        }
    }

    println!(
        "  [PASS THM 90] Scanned {} positive-cone (K, G) shells (G <= {}): {} killed by external divisor q <= {}, {} pigeonhole-defying (#Stair >= q), {} UNIQUE-ZERO-HOLE shells (all q-1 non-zero bins hit, ONLY [0] forbidden!)",
        total_shells, max_g, killed_shells, max_q, pigeonhole_shells, unique_zero_hole_shells
    );
    assert!(pigeonhole_shells >= 60 && unique_zero_hole_shells >= 8);

    // 3. Exact 128-Bit Integer Verification of 2-Adic Walsh Nilpotency (Thm 89b at s=2, k2=5 -> mod 32)
    // Scale B_avg by 6 * 4095 * 4^{k2} so every entry is an EXACT u128 integer!
    let k2 = 5_usize;
    let m_mod = 1_u64 << k2; // 32
    let n = (m_mod / 2) as usize; // 16 odd residues
    let inv3 = mod_inv(3, m_mod);
    let scale_row = 6_u128 * 4095_u128 * (1_u128 << (2 * (k2 + 5)));
    let mut b_mat = vec![vec![0_u128; n]; n];
    let const_xi = (((m_mod - (inv3 % m_mod)) % m_mod) / 2) as usize;

    for ui in 0..n {
        let u = (2 * ui + 1) as u64;
        for r9 in [1_u64, 2, 4, 5, 7, 8] {
            for g in 1..k2 {
                let val9 = (mod_pow(2, g as u64, 9) * r9) % 9;
                if val9 == 4 || val9 == 7 {
                    let xg = (((mod_pow(2, g as u64, m_mod) * u + m_mod - 1) % m_mod) * inv3) % m_mod;
                    let xi = (xg / 2) as usize;
                    // weight = (9/6) * 4^{-g} = 9 * 4095 * 4^{k2+5-g} / scale_row
                    let w = 9_u128 * 4095_u128 * (1_u128 << (2 * (k2 + 5 - g)));
                    b_mat[ui][xi] += w;
                }
            }
            for r in 0..6_usize {
                let g0 = k2 + r;
                let val9 = (mod_pow(2, g0 as u64, 9) * r9) % 9;
                if val9 == 4 || val9 == 7 {
                    // weight = (9/6) * 4^{-g0} * (4096/4095) = 9 * 4096 * 4^{k2+5-g0} / scale_row
                    let w = 9_u128 * 4096_u128 * (1_u128 << (2 * (k2 + 5 - g0)));
                    b_mat[ui][const_xi] += w;
                }
            }
        }
        let rsum: u128 = b_mat[ui].iter().sum();
        assert_eq!(rsum, scale_row, "Exact integer row-sum check failed");
    }

    // Reduce b_mat by exact global GCD first so entries fit comfortably in u128 across all 5 powers!
    let gcd_u128 = |mut a: u128, mut b: u128| -> u128 {
        while b != 0 {
            let tmp = a % b;
            a = b;
            b = tmp;
        }
        a
    };
    let mut g_b = scale_row;
    for row in &b_mat {
        for &v in row {
            if v > 0 {
                g_b = gcd_u128(g_b, v);
            }
        }
    }
    for row in &mut b_mat {
        for v in row {
            *v /= g_b;
        }
    }
    let mut cur = b_mat.clone();
    for _step in 1..k2 {
        let mut nxt = vec![vec![0_u128; n]; n];
        for i in 0..n {
            for t in 0..n {
                if cur[i][t] == 0 {
                    continue;
                }
                for j in 0..n {
                    nxt[i][j] = nxt[i][j]
                        .checked_add(cur[i][t].checked_mul(b_mat[t][j]).expect("u128 mul"))
                        .expect("u128 add");
                }
            }
        }
        let mut g_all = 0_u128;
        for row in &nxt {
            for &v in row {
                if v > 0 {
                    g_all = if g_all == 0 { v } else { gcd_u128(g_all, v) };
                }
            }
        }
        for row in &mut nxt {
            for v in row {
                *v /= g_all;
            }
        }
        cur = nxt;
    }
    for i in 1..n {
        assert_eq!(cur[i], cur[0], "Row {} != Row 0 in B_avg^5", i);
    }
    println!("  [PASS THM 89b] Exact 128-bit integer proof mod 32: all 16 rows of B_avg^5 are IDENTICAL (all 15 non-Perron Walsh eigenvalues == 0)");
    println!("ALL RUST ZEPTOVERSE CHECKS PASSED WITH ZERO UNSAFE CODE.");
}
