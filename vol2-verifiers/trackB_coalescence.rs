use std::collections::HashMap;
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

#[inline(always)]
fn t_wall(x0: u128) -> u128 {
    if x0 <= 1 {
        return 1;
    }
    let l = 128 - x0.leading_zeros();
    let mut x = x0;
    let mut tail: u32 = 0;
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

fn count_distinct_u64(v: &mut [u64]) -> (usize, usize, u64) {
    if v.is_empty() {
        return (0, 0, 0);
    }
    v.sort_unstable();
    let mut distinct = 1usize;
    let mut max_mult = 1usize;
    let mut max_val = v[0];
    let mut cur_mult = 1usize;
    for i in 1..v.len() {
        if v[i] != v[i - 1] {
            if cur_mult > max_mult {
                max_mult = cur_mult;
                max_val = v[i - 1];
            }
            distinct += 1;
            cur_mult = 1;
        } else {
            cur_mult += 1;
        }
    }
    if cur_mult > max_mult {
        max_mult = cur_mult;
        max_val = v[v.len() - 1];
    }
    (distinct, max_mult, max_val)
}

fn count_distinct_u128(v: &mut [u128]) -> (usize, usize, u128) {
    if v.is_empty() {
        return (0, 0, 0);
    }
    v.sort_unstable();
    let mut distinct = 1usize;
    let mut max_mult = 1usize;
    let mut max_val = v[0];
    let mut cur_mult = 1usize;
    for i in 1..v.len() {
        if v[i] != v[i - 1] {
            if cur_mult > max_mult {
                max_mult = cur_mult;
                max_val = v[i - 1];
            }
            distinct += 1;
            cur_mult = 1;
        } else {
            cur_mult += 1;
        }
    }
    if cur_mult > max_mult {
        max_mult = cur_mult;
        max_val = v[v.len() - 1];
    }
    (distinct, max_mult, max_val)
}

fn main() {
    let t0 = Instant::now();
    println!("=== PART 1A: Small L sky(x) injectivity scan (L = 2..11) ===");
    for l in 2..=11u32 {
        let start = 1u128 << (l - 1);
        let end = 1u128 << l;
        let mut sky_map: HashMap<u128, Vec<(u128, u32)>> = HashMap::new();
        let mut tw_vec = Vec::new();
        let mut n_odd = 0usize;
        let mut x = start | 1;
        while x < end {
            n_odd += 1;
            let (nx, sky, r, _ov) = t_wall_full(x);
            sky_map.entry(sky).or_default().push((x, r));
            tw_vec.push(nx as u64);
            x += 2;
        }
        let (tw_dist, tw_maxm, _) = count_distinct_u64(&mut tw_vec);
        println!(
            "L={:2}: |S_L|={:4}, |sky(S_L)|={:4} (collisions={:3}, ratio={:.6}), |T_wall(S_L)|={:4} (ratio={:.6}), max_tw_fiber={}",
            l,
            n_odd,
            sky_map.len(),
            n_odd - sky_map.len(),
            sky_map.len() as f64 / n_odd as f64,
            tw_dist,
            tw_dist as f64 / n_odd as f64,
            tw_maxm
        );
    }

    println!("\n=== PART 1B: Whole-Shell sky & T_wall Coalescence (L = 10, 12, ..., 26) ===");
    println!("Note: S_L = {{x odd : 2^(L-1) <= x < 2^L}} has |S_L| = 2^(L-2) odd integers.");
    println!("L  | |S_L|     | |sky(S_L)| | sky_ratio | |T_wall(S_L)| | tw_ratio | max_sky_fib(sky) | max_tw_fib(y) | hit_1");
    for l in (10..=26u32).step_by(2) {
        let n_odd = 1usize << (l - 2);
        let start = (1u128 << (l - 1)) | 1;
        let end = 1u128 << l;
        let mut skies = Vec::with_capacity(n_odd);
        let mut tws = Vec::with_capacity(n_odd);
        let mut hit_1 = 0usize;
        let mut x = start;
        while x < end {
            let (nx, sky, _r, _ov) = t_wall_full(x);
            skies.push(sky as u64);
            tws.push(nx as u64);
            if nx == 1 {
                hit_1 += 1;
            }
            x += 2;
        }
        assert_eq!(skies.len(), n_odd);
        let (sky_dist, sky_maxm, sky_arg) = count_distinct_u64(&mut skies);
        drop(skies);
        let (tw_dist, tw_maxm, tw_arg) = count_distinct_u64(&mut tws);
        drop(tws);
        println!(
            "{:2} | {:9} | {:10} | {:.7} | {:13} | {:.6} | {:5} ({:8}) | {:5} ({:5}) | {}",
            l,
            n_odd,
            sky_dist,
            sky_dist as f64 / n_odd as f64,
            tw_dist,
            tw_dist as f64 / n_odd as f64,
            sky_maxm,
            sky_arg,
            tw_maxm,
            tw_arg,
            hit_1
        );
    }

    println!("\n=== PART 1C: Ballot-Surviving Climbers A_w(L) Coalescence (L = 10..26, w = 1..10) ===");
    for l in (10..=26u32).step_by(2) {
        let n_odd = 1usize << (l - 2);
        let start = (1u128 << (l - 1)) | 1;
        let end = 1u128 << l;
        let mut surv: Vec<(u128, u128)> = Vec::new();
        let mut x = start;
        while x < end {
            let nx = t_wall(x);
            if nx >= x {
                surv.push((x, nx));
            }
            x += 2;
        }
        println!("\n--- Shell L = {} (|S_L| = {}) ---", l, n_odd);
        println!("w  | |A_w(L)|   | |T_wall^w(A_w)| | ratio     | collisions | max_fib | argmax_y");
        for w in 1..=10u32 {
            let mut imgs: Vec<u128> = surv.iter().map(|&(_, cx)| cx).collect();
            let (dist, maxm, argy) = count_distinct_u128(&mut imgs);
            let a_cnt = surv.len();
            let ratio = if a_cnt > 0 {
                dist as f64 / a_cnt as f64
            } else {
                0.0
            };
            println!(
                "{:2} | {:10} | {:15} | {:.7} | {:10} | {:7} | {}",
                w,
                a_cnt,
                dist,
                ratio,
                a_cnt - dist,
                maxm,
                argy
            );
            if w < 10 && !surv.is_empty() {
                let mut next_surv = Vec::with_capacity(surv.len() / 2 + 1);
                for (x0, cx) in surv {
                    let nx = t_wall(cx);
                    if nx >= x0 {
                        next_surv.push((x0, nx));
                    }
                }
                surv = next_surv;
            }
        }
    }
    println!("\nElapsed: {:.2?}", t0.elapsed());
}
