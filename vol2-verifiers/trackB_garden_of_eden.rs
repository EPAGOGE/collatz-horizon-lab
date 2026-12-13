use std::time::Instant;

#[inline(always)]
fn t_wall_full(x0: u128) -> (u128, u128, u32, u32) {
    if x0 <= 1 {
        return (1, 1, 0, 0);
    }
    let l = 128 - x0.leading_zeros();
    let mut x = x0;
    let mut tail: u32 = 0;
    let mut r: u32 = 0;
    loop {
        let y = 3 * x + 1;
        let g = y.trailing_zeros();
        x = y >> g;
        tail += g;
        r += 1;
        if tail >= l {
            let ov = tail - l;
            let sky = x << ov;
            return (x, sky, r, ov);
        }
    }
}

fn count_distinct_u64(v: &mut [u64]) -> usize {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    let mut d = 1usize;
    for i in 1..v.len() {
        if v[i] != v[i - 1] {
            d += 1;
        }
    }
    d
}

// Verify Theorem B1 backward preimage formula exhaustively for small L <= 13
fn verify_theorem_b1() {
    println!("=== VERIFYING THEOREM B1 (Exact Backward Preimage Congruence) for L = 2..13 ===");
    let mut pow3 = [1u128; 30];
    for i in 1..30 {
        pow3[i] = pow3[i - 1] * 3;
    }

    let mut forward_count = 0usize;
    let mut backward_count = 0usize;

    for l in 2..=13u32 {
        let start = (1u128 << (l - 1)) | 1;
        let end = 1u128 << l;
        let mut fwd_triples: Vec<(u128, u32, u128)> = Vec::new();
        let mut x = start;
        while x < end {
            let (y, sky, r, ov) = t_wall_full(x);
            assert!(2 * sky > pow3[r as usize] && sky < pow3[r as usize]);
            assert!(sky % 3 != 0);
            fwd_triples.push((y, ov, x));
            x += 2;
        }
        fwd_triples.sort_unstable();
        forward_count += fwd_triples.len();

        let mut bwd_triples: Vec<(u128, u32, u128)> = Vec::new();
        for mask in 0u32..(1u32 << (l - 1)) {
            let r = mask.count_ones() + 1;
            let mut s_pos = Vec::with_capacity(r as usize);
            s_pos.push(0u32);
            for bit in 0..(l - 1) {
                if (mask >> bit) & 1 == 1 {
                    s_pos.push(bit + 1);
                }
            }
            let mut c_h = 0u128;
            for (j, &sj) in s_pos.iter().enumerate() {
                c_h += pow3[(r as usize) - 1 - j] * (1u128 << sj);
            }
            let p3r = pow3[r as usize];
            let a = (1u128 << l) % p3r;
            let inv_a = mod_inv(a as i128, p3r as i128) as u128;
            let sky_mod = (c_h % p3r) * inv_a % p3r;
            if 2 * sky_mod > p3r && sky_mod < p3r {
                let sky = sky_mod;
                let ov = sky.trailing_zeros();
                let y = sky >> ov;
                let num = (sky << l) - c_h;
                assert!(num % p3r == 0);
                let x0 = num / p3r;
                assert!(x0 % 2 == 1, "x0 not odd!");
                assert!(x0 >= (1u128 << (l - 1)) && x0 < (1u128 << l), "x0={} not in S_{}!", x0, l);
                bwd_triples.push((y, ov, x0));
            }
        }
        bwd_triples.sort_unstable();
        backward_count += bwd_triples.len();
        assert_eq!(fwd_triples, bwd_triples, "Mismatch at L={}!", l);
    }
    println!(
        "SUCCESS: 100% exact bijection verified across L = 2..13 ({} == {} trajectories, 0 mismatches)!\n",
        forward_count, backward_count
    );
}

fn mod_inv(mut a: i128, m: i128) -> i128 {
    let mut m0 = m;
    let mut x0 = 0i128;
    let mut x1 = 1i128;
    if m == 1 {
        return 0;
    }
    while a > 1 {
        let q = a / m0;
        let t = m0;
        m0 = a % m0;
        a = t;
        let t2 = x0;
        x0 = x1 - q * x0;
        x1 = t2;
    }
    if x1 < 0 {
        x1 += m;
    }
    x1
}

fn main() {
    let t0 = Instant::now();
    verify_theorem_b1();

    println!("=== PART 2A: Decomposing 1-Wall Climber A_1(L) Collisions (Same-sky vs Diff-ov) ===");
    println!("L  | |S_L|     | |A_1(L)| | |sky(A_1)| | sky_coll | |T_wall(A_1)| | tot_coll | sky_share_of_coll");
    for l in (10..=26u32).step_by(2) {
        let n_odd = 1usize << (l - 2);
        let start = (1u128 << (l - 1)) | 1;
        let end = 1u128 << l;
        let mut a_skies: Vec<u64> = Vec::new();
        let mut a_tws: Vec<u64> = Vec::new();
        let mut x = start;
        while x < end {
            let (nx, sky, _r, _ov) = t_wall_full(x);
            if nx >= x {
                a_skies.push(sky as u64);
                a_tws.push(nx as u64);
            }
            x += 2;
        }
        let a_len = a_tws.len();
        let d_sky = count_distinct_u64(&mut a_skies);
        let d_tw = count_distinct_u64(&mut a_tws);
        let sky_coll = a_len - d_sky;
        let tot_coll = a_len - d_tw;
        let share = if tot_coll > 0 {
            sky_coll as f64 / tot_coll as f64
        } else {
            0.0
        };
        println!(
            "{:2} | {:9} | {:8} | {:10} | {:8} | {:13} | {:8} | {:.4}",
            l, n_odd, a_len, d_sky, sky_coll, d_tw, tot_coll, share
        );
    }

    println!("\n=== PART 2B: Exact Climbing In-Degree & Climbing Garden-of-Eden Density (L_y = 8..26) ===");
    let max_l: u32 = 26;
    let max_odd_idx = 1usize << (max_l - 1);
    let mut climb_indeg = vec![0u16; max_odd_idx];
    let mut bounded26_indeg = vec![0u16; max_odd_idx];
    let mut strict_smaller_shell_indeg = vec![0u16; max_odd_idx];

    let limit = 1u128 << max_l;
    let mut x = 3u128;
    while x < limit {
        let lx = 128 - x.leading_zeros();
        let (y, _sky, _r, _ov) = t_wall_full(x);
        if y < limit {
            let idx = (y >> 1) as usize;
            bounded26_indeg[idx] = bounded26_indeg[idx].saturating_add(1);
            if x <= y {
                climb_indeg[idx] = climb_indeg[idx].saturating_add(1);
                let ly = 128 - y.leading_zeros();
                if lx < ly {
                    strict_smaller_shell_indeg[idx] = strict_smaller_shell_indeg[idx].saturating_add(1);
                }
            }
        }
        x += 2;
    }

    println!("L_y | |S_Ly|   | non3_cnt | climb_GoE(deg=0) | GoE_of_all | GoE_of_non3 | mean_deg(non3) | max_deg (argmax_y) | deg=1   | deg=2   | deg>=3");
    for ly in (8..=26u32).step_by(2) {
        let start = (1u128 << (ly - 1)) | 1;
        let end = 1u128 << ly;
        let mut tot = 0usize;
        let mut non3 = 0usize;
        let mut deg0_all = 0usize;
        let mut deg0_non3 = 0usize;
        let mut sum_deg = 0usize;
        let mut max_deg = 0u16;
        let mut argmax_y = 0u128;
        let mut d1 = 0usize;
        let mut d2 = 0usize;
        let mut d3p = 0usize;

        let mut y = start;
        while y < end {
            tot += 1;
            let idx = (y >> 1) as usize;
            let d = climb_indeg[idx];
            if y % 3 == 0 {
                assert_eq!(d, 0);
                deg0_all += 1;
            } else {
                non3 += 1;
                sum_deg += d as usize;
                if d == 0 {
                    deg0_all += 1;
                    deg0_non3 += 1;
                } else if d == 1 {
                    d1 += 1;
                } else if d == 2 {
                    d2 += 1;
                } else {
                    d3p += 1;
                }
                if d > max_deg {
                    max_deg = d;
                    argmax_y = y;
                }
            }
            y += 2;
        }
        println!(
            "{:3} | {:8} | {:8} | {:16} | {:.6}   | {:.6}    | {:.6}       | {:7} ({:8}) | {:7} | {:7} | {:6}",
            ly,
            tot,
            non3,
            deg0_all,
            deg0_all as f64 / tot as f64,
            deg0_non3 as f64 / non3 as f64,
            sum_deg as f64 / non3 as f64,
            max_deg,
            argmax_y,
            d1,
            d2,
            d3p
        );
    }

    println!("\n=== PART 2C: Full Climbing In-Degree Histogram for S_16, S_18, S_20, S_24, S_26 (among 3 \\nmid y) ===");
    for &ly in &[16u32, 18, 20, 24, 26] {
        let start = (1u128 << (ly - 1)) | 1;
        let end = 1u128 << ly;
        let mut hist = [0usize; 32];
        let mut non3 = 0usize;
        let mut same_shell_sum = 0usize;
        let mut smaller_shell_sum = 0usize;
        let mut y = start;
        while y < end {
            if y % 3 != 0 {
                non3 += 1;
                let idx = (y >> 1) as usize;
                let d = climb_indeg[idx] as usize;
                let sm = strict_smaller_shell_indeg[idx] as usize;
                smaller_shell_sum += sm;
                same_shell_sum += d - sm;
                let bin = if d < 31 { d } else { 31 };
                hist[bin] += 1;
            }
            y += 2;
        }
        print!("S_{:2} (non3={:8}, from_L<Ly={}, from_L=Ly={}):", ly, non3, smaller_shell_sum, same_shell_sum);
        for k in 0..32 {
            if hist[k] > 0 {
                print!(" d{}={}({:.4})", k, hist[k], hist[k] as f64 / non3 as f64);
            }
        }
        println!();
    }

    println!("\n=== PART 2D: Reachability of S_{{L'}} from x < 2^26 (1-wall image density vs 2/3 ceiling) ===");
    for ly in (4..=24u32).step_by(2) {
        let start = (1u128 << (ly - 1)) | 1;
        let end = 1u128 << ly;
        let mut tot = 0usize;
        let mut non3 = 0usize;
        let mut hit = 0usize;
        let mut y = start;
        while y < end {
            tot += 1;
            if y % 3 != 0 {
                non3 += 1;
            }
            if bounded26_indeg[(y >> 1) as usize] > 0 {
                hit += 1;
            }
            y += 2;
        }
        println!(
            "S_{:2}: total={:7}, non3={:7}, hit_from_(x<2^26)={:7} (of_all={:.6}, of_non3={:.6})",
            ly,
            tot,
            non3,
            hit,
            hit as f64 / tot as f64,
            hit as f64 / non3 as f64
        );
    }

    println!("\n=== PART 2E: Base-3 Horizon-Window (y, ov) Garden-of-Eden Rate ===");
    let mut pow3 = [1u128; 60];
    for i in 1..60 {
        pow3[i] = pow3[i - 1] * 3;
    }
    for &ly in &[16u32, 18, 20] {
        let start = (1u128 << (ly - 1)) | 1;
        let end = 1u128 << ly;
        let mut tot_pairs = 0usize;
        let mut blocked_pairs = 0usize;
        let mut consec_blocked = 0usize;
        let mut y = start;
        while y < end {
            if y % 3 != 0 {
                let mut prev_blocked = false;
                for ov in 0..16u32 {
                    tot_pairs += 1;
                    let sky = y << ov;
                    let mut r = 1usize;
                    while pow3[r] <= sky {
                        r += 1;
                    }
                    let in_window = 2 * sky > pow3[r];
                    if !in_window {
                        blocked_pairs += 1;
                        if prev_blocked {
                            consec_blocked += 1;
                        }
                        prev_blocked = true;
                    } else {
                        prev_blocked = false;
                    }
                }
            }
            y += 2;
        }
        println!(
            "S_{:2} (ov=0..15): blocked {}/{} = {:.7} (theory 1 - log_3(2) = {:.7}), consec_blocked = {}",
            ly,
            blocked_pairs,
            tot_pairs,
            blocked_pairs as f64 / tot_pairs as f64,
            1.0 - (2.0f64.ln() / 3.0f64.ln()),
            consec_blocked
        );
    }

    println!("\nElapsed: {:.2?}", t0.elapsed());
}
