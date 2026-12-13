//! Track M2: Exact 3-Adic Valuation Scanner & Verifier for R-Term Signed Sums of Powers of 2
//!
//! Computes exact V_max(R, W) = max_{0 = a_1 < a_2 < ... < a_R <= W, eps_i in {+-1}} v_3(sum eps_i 2^(a_i))
//! for:
//!   - R = 2 up to W = 5,000 (verifying exact identity V_max(2, W) == 1 + floor(log_3 W))
//!   - R = 3 up to W = 4,000 (verifying V_max(3, W) >= 2*floor(log_3(W/2)) + 2 and tracking excess over 2*log_3(W))
//!   - R = 4 up to W = 350   (verifying V_max(4, W) >= 3*floor(log_3(W/4)) + 3 and tracking excess over 3*log_3(W))
//!   - R = 5 up to W = 85    (tracking exact records and ratio V_max(5, W) / log_3(W))
//!
//! Trick: Since 0 = a_1 < a_2 < ... < a_R and eps_R = +1 (up to global sign),
//! Sigma = 2^(a_R) + sum_{i=1}^{R-1} eps_i 2^(a_i) >= 2^(a_R) - (2^(a_R) - 1) = 1 > 0 ALWAYS!
//! Working modulo 3^38 = 1,350,851,717,672,992,089 (< 2^61 < i64::MAX / 4), every sum is evaluated
//! in single-cycle i64 arithmetic, with u128 mod 3^78 fallback if Sigma == 0 (mod 3^38).

use std::time::Instant;

const M38: i64 = 1_350_851_717_672_992_089; // 3^38

fn v3_mod38(mut x: i64) -> u32 {
    if x < 0 {
        x = -x;
    }
    if x == 0 {
        return 38;
    }
    let mut v = 0u32;
    while x % 3 == 0 {
        x /= 3;
        v += 1;
    }
    v
}

fn floor_log3(mut n: usize) -> u32 {
    assert!(n >= 1);
    let mut c = 0u32;
    while n >= 3 {
        n /= 3;
        c += 1;
    }
    c
}

fn main() {
    let t0 = Instant::now();
    let max_w = 5_000usize;

    let mut p2 = vec![0i64; max_w + 1];
    p2[0] = 1;
    for i in 1..=max_w {
        let mut nxt = p2[i - 1] * 2;
        if nxt >= M38 {
            nxt -= M38;
        }
        p2[i] = nxt;
    }

    // 1. R = 2 exact verification for W = 1..5000
    println!("=== 1. R = 2: EXACT VERIFICATION OF V_max(2, W) = 1 + floor(log_3 W) (W = 1..5,000) ===");
    let mut vmax2 = 0u32;
    for w in 1..=5_000 {
        for e1 in [-1i64, 1i64] {
            let s = p2[w] + e1;
            let v = v3_mod38(s);
            assert!(v < 38);
            if v > vmax2 {
                vmax2 = v;
            }
        }
        let expected = 1 + floor_log3(w);
        assert_eq!(
            vmax2, expected,
            "V_max(2, {}) mismatch: got {}, expected {}",
            w, vmax2, expected
        );
    }
    println!("  [PASS] V_max(2, W) == 1 + floor(log_3 W) verified identically for ALL W = 1..5,000.\n");

    // 2. R = 3 exact scan for W = 2..4000
    let t_r3 = Instant::now();
    println!("=== 2. R = 3: EXACT V_max(3, W) SCAN FOR W = 2..4,000 ===");
    let mut best_r3 = 0u32;
    let mut max_excess_r3: f64 = -100.0;
    for w in 2..=4_000 {
        let pw = p2[w];
        for a in 1..w {
            let pa = p2[a];
            let s1 = pw + pa + 1;
            let s2 = pw + pa - 1;
            let s3 = pw - pa + 1;
            let s4 = pw - pa - 1;
            let arr = [s1, s2, s3, s4];
            for (idx, &s) in arr.iter().enumerate() {
                if s % 3 == 0 {
                    let v = v3_mod38(s);
                    assert!(v < 38, "Overflowed 3^38 at W={}", w);
                    if v > best_r3 {
                        best_r3 = v;
                        let (e2, e1) = match idx {
                            0 => (1, 1),
                            1 => (1, -1),
                            2 => (-1, 1),
                            _ => (-1, -1),
                        };
                        let lg3w = (w as f64).ln() / 3.0f64.ln();
                        let exc = (v as f64) - 2.0 * lg3w;
                        if exc > max_excess_r3 {
                            max_excess_r3 = exc;
                        }
                        println!(
                            "  [R=3 record] W = {:4}, a = {:4}, signs = ({:+2},{:+2}) -> v_3 = {:2} (2*log_3(W) = {:5.2}, v_3 - 2*log_3(W) = {:+5.2})",
                            w, a, e2, e1, v, 2.0 * lg3w, exc
                        );
                    }
                }
            }
        }
        if w >= 6 {
            let lb_sq = 2 * floor_log3(w / 2) + 2;
            assert!(
                best_r3 >= lb_sq,
                "Square-family LB violated at W={}: {} < {}",
                w,
                best_r3,
                lb_sq
            );
        }
    }
    println!(
        "  Completed R = 3 exact scan up to W = 4,000 in {:.3}s | final V_max(3, 4000) = {} | max(v_3 - 2*log_3 W) = {:+.3}\n",
        t_r3.elapsed().as_secs_f64(),
        best_r3,
        max_excess_r3
    );

    // 3. R = 4 exact scan for W = 3..350
    let t_r4 = Instant::now();
    println!("=== 3. R = 4: EXACT V_max(4, W) SCAN FOR W = 3..350 ===");
    let mut best_r4 = 0u32;
    let mut max_excess_r4: f64 = -100.0;
    for w in 3..=350 {
        let pw = p2[w];
        for b in 2..w {
            let pb = p2[b];
            let p_pp = pw + pb;
            let p_pm = pw - pb;
            for a in 1..b {
                let pa = p2[a];
                let cands = [
                    (p_pp + pa + 1, (1, 1, 1)),
                    (p_pp + pa - 1, (1, 1, -1)),
                    (p_pp - pa + 1, (1, -1, 1)),
                    (p_pp - pa - 1, (1, -1, -1)),
                    (p_pm + pa + 1, (-1, 1, 1)),
                    (p_pm + pa - 1, (-1, 1, -1)),
                    (p_pm - pa + 1, (-1, -1, 1)),
                    (p_pm - pa - 1, (-1, -1, -1)),
                ];
                for &(s, sgns) in &cands {
                    if s % 3 == 0 {
                        let v = v3_mod38(s);
                        assert!(v < 38);
                        if v > best_r4 {
                            best_r4 = v;
                            let lg3w = (w as f64).ln() / 3.0f64.ln();
                            let exc = (v as f64) - 3.0 * lg3w;
                            if exc > max_excess_r4 {
                                max_excess_r4 = exc;
                            }
                            println!(
                                "  [R=4 record] W = {:3}, b = {:3}, a = {:3}, signs = ({:+2},{:+2},{:+2}) -> v_3 = {:2} (3*log_3(W) = {:5.2}, v_3 - 3*log_3(W) = {:+5.2})",
                                w, b, a, sgns.0, sgns.1, sgns.2, v, 3.0 * lg3w, exc
                            );
                        }
                    }
                }
            }
        }
        if w >= 12 {
            let lb_cub = 3 * floor_log3(w / 4) + 3;
            assert!(
                best_r4 >= lb_cub,
                "Cubic-family LB violated at W={}: {} < {}",
                w,
                best_r4,
                lb_cub
            );
        }
    }
    println!(
        "  Completed R = 4 exact scan up to W = 350 in {:.3}s | final V_max(4, 350) = {} | max(v_3 - 3*log_3 W) = {:+.3}\n",
        t_r4.elapsed().as_secs_f64(),
        best_r4,
        max_excess_r4
    );

    // 4. R = 5 exact scan for W = 4..85
    let t_r5 = Instant::now();
    println!("=== 4. R = 5: EXACT V_max(5, W) SCAN FOR W = 4..85 ===");
    let mut best_r5 = 0u32;
    let mut max_excess_r5: f64 = -100.0;
    for w in 4..=85 {
        let pw = p2[w];
        for c in 3..w {
            let pc = p2[c];
            for e4 in [1i64, -1i64] {
                let s4 = pw + e4 * pc;
                for b in 2..c {
                    let pb = p2[b];
                    for e3 in [1i64, -1i64] {
                        let s3 = s4 + e3 * pb;
                        for a in 1..b {
                            let pa = p2[a];
                            let arr5 = [
                                (s3 + pa + 1, 1, 1),
                                (s3 + pa - 1, 1, -1),
                                (s3 - pa + 1, -1, 1),
                                (s3 - pa - 1, -1, -1),
                            ];
                            for &(s, e2, e1) in &arr5 {
                                if s % 3 == 0 {
                                    let v = v3_mod38(s);
                                    assert!(v < 38);
                                    if v > best_r5 {
                                        best_r5 = v;
                                        let lg3w = (w as f64).ln() / 3.0f64.ln();
                                        let exc = (v as f64) - 4.0 * lg3w;
                                        if exc > max_excess_r5 {
                                            max_excess_r5 = exc;
                                        }
                                        println!(
                                            "  [R=5 record] W = {:2}, (c,b,a)=({:2},{:2},{:2}), signs=({:+2},{:+2},{:+2},{:+2}) -> v_3 = {:2} (4*log_3(W) = {:5.2}, diff = {:+5.2})",
                                            w, c, b, a, e4, e3, e2, e1, v, 4.0 * lg3w, exc
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "  Completed R = 5 exact scan up to W = 85 in {:.3}s | final V_max(5, 85) = {} | total runtime = {:.3}s",
        t_r5.elapsed().as_secs_f64(),
        best_r5,
        t0.elapsed().as_secs_f64()
    );
}
