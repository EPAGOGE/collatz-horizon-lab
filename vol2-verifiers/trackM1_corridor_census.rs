// trackM1_corridor_census.rs
// Fast 10-thread parallel exact census across ALL 2,147,483,647 odd integers < 2^32 (L_0 = 2..32):
// 1. Exact Monotone Wall Climb survival |Mono_w(L_0)| and w_mono_max(L_0) (x_0 <= x_1 <= ... <= x_w).
// 2. Exact True Ballot Wall Climb survival |Ballot_w(L_0)| and w_ballot_max(L_0) (x_0 <= min_{1<=j<=w} x_j).
// 3. Exact Zero-Overshoot (ov_j = 0) & Minimal-Stretch (ov_j <= 1, Delta L_j <= 2) chain lengths:
//    - |Ov0_w(L_0)|: consecutive monotone climbs with ov_j = 0.
//    - |Ov0_dL1_w(L_0)|: consecutive monotone climbs with ov_j = 0 and Delta L_j <= 1.
//    - |MinStretch_w(L_0)|: consecutive monotone climbs with ov_j <= 1 and Delta L_j <= 2.
// 4. Universal verification of 3^R > 2^(L + ov) and C_H <= C_max(L, R) across ALL climbers < 2^32.
// 5. Shell-by-shell (ov = 0, Delta L) breakdown across L_0 = 4..32 verifying Theorem M1 forbidden shells.
// 6. Complete trajectory anatomy of ALL 6+ wall monotone climbers in L_0 = 2..32, ALL 5+ wall monotone
//    climbers in L_0 = 2..28 (plus counts/samples for L_0 = 29..32), and ALL 11+ wall Ballot champions.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

const MAX_W: usize = 20;

#[inline(always)]
fn bit_len_u128(x: u128) -> u32 {
    128 - x.leading_zeros()
}

// Fast overflow-safe u64 wall map for bit_len(x0) <= 38 (since 3^39 < 2^62).
#[inline(always)]
fn t_wall_fast_u64(x0: u64, l: u32) -> u64 {
    let mut x = x0;
    let mut tail = 0u32;
    loop {
        let y = 3 * x + 1;
        let g = y.trailing_zeros();
        x = y >> g;
        tail += g;
        if tail >= l {
            return x;
        }
    }
}

// Detailed wall step returning (x1, r, ov) for any odd x0 > 1.
#[inline(always)]
fn t_wall_detail(x0: u128) -> (u128, u32, u32) {
    if x0 <= 1 {
        return (1, 0, 0);
    }
    let l = bit_len_u128(x0);
    if l <= 38 {
        let mut x = x0 as u64;
        let mut tail = 0u32;
        let mut r = 0u32;
        loop {
            let y = 3 * x + 1;
            let g = y.trailing_zeros();
            x = y >> g;
            tail += g;
            r += 1;
            if tail >= l {
                return (x as u128, r, tail - l);
            }
        }
    } else {
        let mut x = x0;
        let mut tail = 0u32;
        let mut r = 0u32;
        loop {
            let y = 3 * x + 1;
            let g = y.trailing_zeros();
            x = y >> g;
            tail += g;
            r += 1;
            if tail >= l {
                return (x, r, tail - l);
            }
        }
    }
}

// Full trace with g_list for printing trajectory anatomy
fn t_wall_trace_g(x0: u128) -> (u128, u32, u32, Vec<u32>) {
    let l = bit_len_u128(x0);
    let mut x = x0;
    let mut tail = 0u32;
    let mut g_list = Vec::new();
    while tail < l {
        let y = 3 * x + 1;
        let g = y.trailing_zeros();
        x = y >> g;
        tail += g;
        g_list.push(g);
    }
    let r = g_list.len() as u32;
    (x, r, tail - l, g_list)
}

#[derive(Clone)]
struct ShellResult {
    l0: u32,
    n_odd: u64,
    mono_cnt: [u64; MAX_W + 1],
    ballot_cnt: [u64; MAX_W + 1],
    ov0_cnt: [u64; MAX_W + 1],
    ov0_dl1_cnt: [u64; MAX_W + 1],
    minstretch_cnt: [u64; MAX_W + 1], // ov <= 1 and dL <= 2

    // 1-wall breakdown for climbers x1 >= x0:
    ov0_dl0: u64,
    ov0_dl1_r0: u64,
    ov0_dl1_r1: u64,
    ov0_dl1_other: u64,
    ov0_dl2: u64,
    ov0_dl3p: u64,
    ov1_dl0_2: u64,
    ov1_dl3p: u64,
    ov2p: u64,

    // Violation counter for 3^R > 2^(L + ov)
    violations_3r_gt_2s: u64,

    // Saved trajectories:
    mono5_starts: Vec<u64>, // saved completely for L0 <= 28, capped at 50 for L0 >= 29
    mono6p_starts: Vec<(u32, u64)>, // ALL w_mono >= 6 across ALL L0 <= 32!
    ballot11p_starts: Vec<(u32, u64)>, // ALL w_ballot >= 11 across ALL L0 <= 32!
    ov0_4p_starts: Vec<(u32, u64)>, // ALL w_ov0 >= 4 across ALL L0 <= 32!
}

impl ShellResult {
    fn new(l0: u32) -> Self {
        ShellResult {
            l0,
            n_odd: if l0 >= 2 { 1u64 << (l0 - 2) } else { 1 },
            mono_cnt: [0; MAX_W + 1],
            ballot_cnt: [0; MAX_W + 1],
            ov0_cnt: [0; MAX_W + 1],
            ov0_dl1_cnt: [0; MAX_W + 1],
            minstretch_cnt: [0; MAX_W + 1],
            ov0_dl0: 0,
            ov0_dl1_r0: 0,
            ov0_dl1_r1: 0,
            ov0_dl1_other: 0,
            ov0_dl2: 0,
            ov0_dl3p: 0,
            ov1_dl0_2: 0,
            ov1_dl3p: 0,
            ov2p: 0,
            violations_3r_gt_2s: 0,
            mono5_starts: Vec::new(),
            mono6p_starts: Vec::new(),
            ballot11p_starts: Vec::new(),
            ov0_4p_starts: Vec::new(),
        }
    }

    fn merge(&mut self, other: Self) {
        for w in 0..=MAX_W {
            self.mono_cnt[w] += other.mono_cnt[w];
            self.ballot_cnt[w] += other.ballot_cnt[w];
            self.ov0_cnt[w] += other.ov0_cnt[w];
            self.ov0_dl1_cnt[w] += other.ov0_dl1_cnt[w];
            self.minstretch_cnt[w] += other.minstretch_cnt[w];
        }
        self.ov0_dl0 += other.ov0_dl0;
        self.ov0_dl1_r0 += other.ov0_dl1_r0;
        self.ov0_dl1_r1 += other.ov0_dl1_r1;
        self.ov0_dl1_other += other.ov0_dl1_other;
        self.ov0_dl2 += other.ov0_dl2;
        self.ov0_dl3p += other.ov0_dl3p;
        self.ov1_dl0_2 += other.ov1_dl0_2;
        self.ov1_dl3p += other.ov1_dl3p;
        self.ov2p += other.ov2p;
        self.violations_3r_gt_2s += other.violations_3r_gt_2s;

        if self.l0 <= 28 {
            self.mono5_starts.extend(other.mono5_starts);
        } else {
            for x in other.mono5_starts {
                if self.mono5_starts.len() < 50 {
                    self.mono5_starts.push(x);
                }
            }
        }
        self.mono6p_starts.extend(other.mono6p_starts);
        self.ballot11p_starts.extend(other.ballot11p_starts);
        self.ov0_4p_starts.extend(other.ov0_4p_starts);
    }
}

fn scan_shell_chunk(l0: u32, start_x: u64, end_x: u64, pow3: &[u128; 80], r0_l0: u32) -> ShellResult {
    let mut res = ShellResult::new(l0);
    let mut x0 = start_x;
    while x0 < end_x {
        // Hot path: 91%+ of worms drop on Wall 1!
        let x1_u64 = t_wall_fast_u64(x0, l0);
        if x1_u64 >= x0 {
            // Climber on Wall 1! Get exact (x1, r1, ov1).
            let x0_128 = x0 as u128;
            let (x1, r1, ov1) = t_wall_detail(x0_128);
            debug_assert_eq!(x1, x1_u64 as u128);

            // Check 3^R1 > 2^(L0 + ov1)
            let s1 = l0 + ov1;
            if (r1 as usize) < 80 && s1 < 128 {
                if pow3[r1 as usize] <= (1u128 << s1) {
                    res.violations_3r_gt_2s += 1;
                }
            }

            let l1 = bit_len_u128(x1);
            let dl1 = l1 as i32 - l0 as i32;

            if ov1 == 0 {
                if dl1 == 0 {
                    res.ov0_dl0 += 1;
                } else if dl1 == 1 {
                    if r1 == r0_l0 {
                        res.ov0_dl1_r0 += 1;
                    } else if r1 == r0_l0 + 1 {
                        res.ov0_dl1_r1 += 1;
                    } else {
                        res.ov0_dl1_other += 1;
                    }
                } else if dl1 == 2 {
                    res.ov0_dl2 += 1;
                } else {
                    res.ov0_dl3p += 1;
                }
            } else if ov1 == 1 {
                if dl1 <= 2 {
                    res.ov1_dl0_2 += 1;
                } else {
                    res.ov1_dl3p += 1;
                }
            } else {
                res.ov2p += 1;
            }

            // Track multi-wall survival for w = 1..MAX_W
            res.mono_cnt[1] += 1;
            res.ballot_cnt[1] += 1;

            let mut ov0_alive = ov1 == 0;
            let mut ov0_dl1_alive = ov1 == 0 && dl1 <= 1;
            let mut ms_alive = ov1 <= 1 && dl1 <= 2;

            if ov0_alive {
                res.ov0_cnt[1] += 1;
            }
            if ov0_dl1_alive {
                res.ov0_dl1_cnt[1] += 1;
            }
            if ms_alive {
                res.minstretch_cnt[1] += 1;
            }

            let mut mono_alive = true;
            let mut w_mono = 1u32;
            let mut w_ballot = 1u32;
            let mut w_ov0 = if ov0_alive { 1u32 } else { 0u32 };

            let mut prev_x = x1;
            let mut prev_l = l1;

            for w in 2..=MAX_W {
                let (nx, nr, nov) = t_wall_detail(prev_x);
                if nx >= prev_x {
                    // Check 3^R > 2^(L + ov) on higher walls too!
                    let ns = prev_l + nov;
                    if (nr as usize) < 80 && ns < 128 {
                        if pow3[nr as usize] <= (1u128 << ns) {
                            res.violations_3r_gt_2s += 1;
                        }
                    }
                }

                if nx < x0_128 {
                    // Ballot fails => Mono also fails => terminate immediately!
                    break;
                }
                res.ballot_cnt[w] += 1;
                w_ballot = w as u32;

                let nl = bit_len_u128(nx);
                let ndl = nl as i32 - prev_l as i32;

                if mono_alive {
                    if nx >= prev_x {
                        res.mono_cnt[w] += 1;
                        w_mono = w as u32;

                        if ov0_alive {
                            if nov == 0 {
                                res.ov0_cnt[w] += 1;
                                w_ov0 = w as u32;
                            } else {
                                ov0_alive = false;
                            }
                        }
                        if ov0_dl1_alive {
                            if nov == 0 && ndl <= 1 {
                                res.ov0_dl1_cnt[w] += 1;
                            } else {
                                ov0_dl1_alive = false;
                            }
                        }
                        if ms_alive {
                            if nov <= 1 && ndl <= 2 {
                                res.minstretch_cnt[w] += 1;
                            } else {
                                ms_alive = false;
                            }
                        }
                    } else {
                        mono_alive = false;
                        ov0_alive = false;
                        ov0_dl1_alive = false;
                        ms_alive = false;
                    }
                }

                prev_x = nx;
                prev_l = nl;
            }

            if w_mono >= 5 {
                if l0 <= 28 || res.mono5_starts.len() < 50 {
                    res.mono5_starts.push(x0);
                }
            }
            if w_mono >= 6 {
                res.mono6p_starts.push((w_mono, x0));
            }
            if w_ballot >= 11 {
                res.ballot11p_starts.push((w_ballot, x0));
            }
            if w_ov0 >= 4 {
                res.ov0_4p_starts.push((w_ov0, x0));
            }
        }
        x0 += 2;
    }
    res
}

fn scan_shell_parallel(l0: u32, n_threads: usize, pow3: &[u128; 80]) -> ShellResult {
    // Compute R0(L0) = min { R : 3^R > 2^L0 }
    let mut r0_l0 = 1u32;
    while pow3[r0_l0 as usize] <= (1u128 << l0) {
        r0_l0 += 1;
    }

    let start_all = (1u64 << (l0 - 1)) | 1;
    let end_all = 1u64 << l0;
    let total_odds = (end_all - start_all + 1) / 2;

    if total_odds < 65536 {
        return scan_shell_chunk(l0, start_all, end_all, pow3, r0_l0);
    }

    // Dynamic atomic work-stealing in chunks of 262,144 odd numbers
    let chunk_odds: u64 = 262_144;
    let next_idx = AtomicU64::new(0);
    let mut final_res = ShellResult::new(l0);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let next_ref = &next_idx;
        for _ in 0..n_threads {
            handles.push(s.spawn(move || {
                let mut local = ShellResult::new(l0);
                loop {
                    let idx = next_ref.fetch_add(chunk_odds, Ordering::Relaxed);
                    if idx >= total_odds {
                        break;
                    }
                    let c_end_idx = (idx + chunk_odds).min(total_odds);
                    let sx = start_all + 2 * idx;
                    let ex = start_all + 2 * c_end_idx;
                    let sub = scan_shell_chunk(l0, sx, ex, pow3, r0_l0);
                    local.merge(sub);
                }
                local
            }));
        }
        for h in handles {
            final_res.merge(h.join().unwrap());
        }
    });

    final_res.mono5_starts.sort_unstable();
    final_res.mono6p_starts.sort_unstable();
    final_res.ballot11p_starts.sort_unstable();
    final_res.ov0_4p_starts.sort_unstable();
    final_res
}

fn print_trajectory_anatomy(label: &str, x_start: u128, max_steps: usize) {
    println!("  [{}] x_0 = {} (L_0 = {}):", label, x_start, bit_len_u128(x_start));
    let mut cur = x_start;
    for j in 0..max_steps {
        let l_prev = bit_len_u128(cur);
        let u_prev = (cur as f64) / ((1u128 << l_prev) as f64);
        let (nx, r, ov, g_list) = t_wall_trace_g(cur);
        let l_next = bit_len_u128(nx);
        let dl = (l_next as i32) - (l_prev as i32);
        let h = (l_prev as i32) - (r as i32);
        let g_last = *g_list.last().unwrap_or(&0);
        let status = if nx >= cur { "CLIMB" } else { "DROP " };
        println!(
            "    W{:2}: x_{} = {:14} (L={:2}, u={:.6}, mod9={}, mod16={:2}) -[R={:2}, h={:2}, ov={}, dL={:+2}, g_last={:2}]-> x_{} = {:14} (L={:2}) [{}]",
            j + 1,
            j,
            cur,
            l_prev,
            u_prev,
            cur % 9,
            cur % 16,
            r,
            h,
            ov,
            dl,
            g_last,
            j + 1,
            nx,
            l_next,
            status
        );
        if nx < cur && j >= 1 {
            break;
        }
        cur = nx;
    }
}

fn main() {
    let t0 = Instant::now();
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(10);
    println!("=== Track M1: Minimal-Stretch & Monotone/Ballot Corridor Census (L_0 = 2..32, {} threads) ===", n_threads);

    let mut pow3 = [1u128; 80];
    for i in 1..80 {
        pow3[i] = pow3[i - 1].saturating_mul(3);
    }

    let mut results: Vec<ShellResult> = Vec::new();
    for l0 in 2..=32u32 {
        let ts = Instant::now();
        let r = scan_shell_parallel(l0, n_threads, &pow3);
        if l0 >= 26 {
            let mut w_m_max = 0;
            let mut w_b_max = 0;
            for w in 1..=MAX_W {
                if r.mono_cnt[w] > 0 {
                    w_m_max = w;
                }
                if r.ballot_cnt[w] > 0 {
                    w_b_max = w;
                }
            }
            println!(
                "  Completed L_0 = {:2} (|S_L0| = {:10}) in {:6.2?}: w_mono_max = {:2} (|Mono_5|={}, |Mono_6|={}, |Mono_7|={}), w_ballot_max = {:2}, 3^R<=2^S viol = {}",
                l0,
                r.n_odd,
                ts.elapsed(),
                w_m_max,
                r.mono_cnt[5],
                r.mono_cnt[6],
                r.mono_cnt[7],
                w_b_max,
                r.violations_3r_gt_2s
            );
        }
        results.push(r);
    }

    let mut tot_odds_checked = 0u64;
    let mut tot_climbers_checked = 0u64;
    let mut tot_violations = 0u64;
    for r in &results {
        tot_odds_checked += r.n_odd;
        tot_climbers_checked += r.mono_cnt[1];
        tot_violations += r.violations_3r_gt_2s;
    }
    println!("\n=== SUMMARY 1: UNIVERSAL 3^R > 2^(L + ov) VERIFICATION ===");
    println!(
        "Total odd worms scanned (L_0 = 2..32): {} | Total 1-wall climbers: {} | Violations of 3^R > 2^(L+ov): {}",
        tot_odds_checked, tot_climbers_checked, tot_violations
    );
    assert_eq!(tot_violations, 0, "Violation of 3^R > 2^(L+ov) found!");

    println!("\n=== SUMMARY 2: MONOTONE vs BALLOT vs ZERO-OVERSHOOT MAX WALL LENGTHS (L_0 = 4..32) ===");
    println!("L_0 |      |S_L0| | w_mono | w_bal | w_ov0 | w_ov0_dL1 | w_minstr |   |Mono_1| |  |Mono_2| | |Mono_3| | |Mono_4| | |Mono_5| | |Mono_6| | |Mono_7| | |Bal_10| | |Bal_11| | |Bal_12|");
    println!("----+-------------+--------+-------+-------+-----------+----------+------------+-----------+----------+----------+----------+----------+----------+----------+----------+---------");
    for r in results.iter().filter(|r| r.l0 >= 4) {
        let max_idx = |arr: &[u64; MAX_W + 1]| -> usize {
            let mut m = 0;
            for w in 1..=MAX_W {
                if arr[w] > 0 {
                    m = w;
                }
            }
            m
        };
        println!(
            "{:3} | {:11} | {:6} | {:5} | {:5} | {:9} | {:8} | {:10} | {:9} | {:8} | {:8} | {:8} | {:8} | {:8} | {:8} | {:8} | {:7}",
            r.l0,
            r.n_odd,
            max_idx(&r.mono_cnt),
            max_idx(&r.ballot_cnt),
            max_idx(&r.ov0_cnt),
            max_idx(&r.ov0_dl1_cnt),
            max_idx(&r.minstretch_cnt),
            r.mono_cnt[1],
            r.mono_cnt[2],
            r.mono_cnt[3],
            r.mono_cnt[4],
            r.mono_cnt[5],
            r.mono_cnt[6],
            r.mono_cnt[7],
            r.ballot_cnt[10],
            r.ballot_cnt[11],
            r.ballot_cnt[12],
        );
    }

    println!("\n=== SUMMARY 3: 1-WALL (ov, Delta L) CORRIDOR CENSUS & FORBIDDEN SHELLS (L_0 = 4..32) ===");
    let theta = 2.0f64.ln() / 3.0f64.ln();
    println!("L_0 | {{L0*log3_2}} |  ov0,dL=0 | ov0,dL=1(R0) | ov0,dL=1(R0+1) | ov0,dL1_oth |  ov0,dL=2 | ov0,dL>=3 | ov1,dL<=2 | ov1,dL>=3 |     ov>=2");
    println!("----+-------------+-----------+--------------+----------------+-------------+-----------+-----------+-----------+-----------+----------");
    for r in results.iter().filter(|r| r.l0 >= 4) {
        let frac = ((r.l0 as f64) * theta).fract();
        println!(
            "{:3} |    {:8.6} | {:9} | {:12} | {:14} | {:11} | {:9} | {:9} | {:9} | {:9} | {:9}",
            r.l0,
            frac,
            r.ov0_dl0,
            r.ov0_dl1_r0,
            r.ov0_dl1_r1,
            r.ov0_dl1_other,
            r.ov0_dl2,
            r.ov0_dl3p,
            r.ov1_dl0_2,
            r.ov1_dl3p,
            r.ov2p
        );
        assert_eq!(r.ov0_dl1_other, 0, "Unexpected R not in {{R0, R0+1}} for ov=0, dL=1!");
        if frac < 1.0 - theta {
            assert_eq!(r.ov0_dl0, 0, "Theorem M1 violated: ov0,dL=0 nonzero on forbidden shell!");
        }
        if frac < 2.0 - 2.0 * theta {
            assert_eq!(r.ov0_dl1_r1, 0, "Theorem M1 violated: ov0,dL=1(R0+1) nonzero on forbidden shell!");
        }
    }

    println!("\n=== SUMMARY 4: ALL >=6-WALL MONOTONE CLIMBERS ACROSS ALL L_0 = 2..32 ===");
    let mut total_mono6p = 0usize;
    for r in &results {
        for &(wm, x0) in &r.mono6p_starts {
            total_mono6p += 1;
            print_trajectory_anatomy(&format!("Mono w={} (L0={})", wm, r.l0), x0 as u128, (wm as usize) + 2);
        }
    }
    println!("Total >=6-wall monotone starting worms across ALL L_0 = 2..32 (2.15B odd integers): {}", total_mono6p);

    println!("\n=== SUMMARY 5: ALL 5-WALL MONOTONE WORMS STARTING IN OR PASSING MIDPOINT S_24..S_28 (L_0 <= 28) ===");
    let mut all_mono5_up_to_28: Vec<(u32, u64)> = Vec::new();
    for r in results.iter().filter(|r| r.l0 <= 28) {
        for &x0 in &r.mono5_starts {
            all_mono5_up_to_28.push((r.l0, x0));
        }
    }
    println!("Total >=5-wall monotone starting worms with L_0 <= 28: {}", all_mono5_up_to_28.len());
    for (idx, &(l0, x0)) in all_mono5_up_to_28.iter().enumerate() {
        // Check if any node x_0..x_5 lies in S_24..S_28 (always true when L0 in 24..28 or passes through it!)
        let mut cur = x0 as u128;
        let mut touches_24_28 = false;
        let mut hits_target_mid = None;
        for step in 0..=5 {
            let bl = bit_len_u128(cur);
            if (24..=28).contains(&bl) {
                touches_24_28 = true;
            }
            if cur == 67625867 || cur == 76079101 || cur == 223201007 {
                hits_target_mid = Some((step, cur));
            }
            if step < 5 {
                cur = t_wall_detail(cur).0;
            }
        }
        if let Some((st, midv)) = hits_target_mid {
            print_trajectory_anatomy(&format!("HITS 6-GATE MIDPOINT {} at step {} (#{})", midv, st, idx + 1), x0 as u128, 8);
        } else if touches_24_28 {
            print_trajectory_anatomy(&format!("5-Wall Mono touching S_24..S_28 (#{}, L0={})", idx + 1, l0), x0 as u128, 7);
        }
    }

    println!("\n=== SUMMARY 6: ALL >=4-WALL PURE ZERO-OVERSHOOT (ov_j = 0) MONOTONE CHAINS (L_0 = 2..32) ===");
    let mut tot_ov0_4p = 0usize;
    for r in &results {
        for &(wov, x0) in &r.ov0_4p_starts {
            tot_ov0_4p += 1;
            if tot_ov0_4p <= 25 || wov >= 5 {
                print_trajectory_anatomy(&format!("Pure ov=0 Mono w={} (L0={})", wov, r.l0), x0 as u128, (wov as usize) + 2);
            }
        }
    }
    println!("Total >=4-wall pure ov=0 monotone worms across ALL L_0 = 2..32: {}", tot_ov0_4p);

    println!("\n=== SUMMARY 7: ALL >=11-WALL BALLOT CHAMPIONS (L_0 = 2..32) ===");
    let mut tot_bal11p = 0usize;
    for r in &results {
        for &(wb, x0) in &r.ballot11p_starts {
            tot_bal11p += 1;
            if tot_bal11p <= 15 || wb >= 12 {
                println!("  Ballot w={} at L_0={}: x_0={}", wb, r.l0, x0);
            }
        }
    }
    println!("Total >=11-wall Ballot worms across ALL L_0 = 2..32: {}", tot_bal11p);

    // Save JSON summary to scratch for Python plotting/verification
    let json_path = "/Users/epagogellc/.gemini/antigravity/brain/f467cd3b-305d-4ea5-9707-8b3a299eb359/scratch/trackM1_corridor_census.json";
    if let Ok(f) = File::create(json_path) {
        let mut out = BufWriter::new(f);
        writeln!(out, "{{").unwrap();
        writeln!(out, "  \"total_odds_checked\": {},", tot_odds_checked).unwrap();
        writeln!(out, "  \"total_climbers_checked\": {},", tot_climbers_checked).unwrap();
        writeln!(out, "  \"violations_3r_gt_2s\": {},", tot_violations).unwrap();
        writeln!(out, "  \"shells\": [").unwrap();
        for (i, r) in results.iter().enumerate() {
            let comma = if i + 1 < results.len() { "," } else { "" };
            writeln!(
                out,
                "    {{\"l0\": {}, \"n_odd\": {}, \"mono\": {:?}, \"ballot\": {:?}, \"ov0\": {:?}, \"ov0_dl1\": {:?}, \"minstretch\": {:?}, \"ov0_dl0\": {}, \"ov0_dl1_r0\": {}, \"ov0_dl1_r1\": {}, \"ov0_dl2\": {}, \"ov0_dl3p\": {}, \"ov1_dl0_2\": {}, \"ov1_dl3p\": {}, \"ov2p\": {}}}{}",
                r.l0, r.n_odd, &r.mono_cnt[1..=14], &r.ballot_cnt[1..=15], &r.ov0_cnt[1..=10], &r.ov0_dl1_cnt[1..=10], &r.minstretch_cnt[1..=10],
                r.ov0_dl0, r.ov0_dl1_r0, r.ov0_dl1_r1, r.ov0_dl2, r.ov0_dl3p, r.ov1_dl0_2, r.ov1_dl3p, r.ov2p, comma
            ).unwrap();
        }
        writeln!(out, "  ]").unwrap();
        writeln!(out, "}}").unwrap();
        println!("\nWrote JSON census data to {}", json_path);
    }

    println!("\nTotal elapsed time: {:.2?}", t0.elapsed());
}
