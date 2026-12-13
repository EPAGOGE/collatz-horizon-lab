import math


def h2(p: float) -> float:
  return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


# 1. Solve H_2(p*) = p* log2(3) on (0.5, 1.0)
log2_3 = math.log2(3.0)
lo, hi = 0.5, 0.999999
for _ in range(100):
  mid = 0.5 * (lo + hi)
  if h2(mid) > mid * log2_3:
    lo = mid
  else:
    hi = mid
p_star = 0.5 * (lo + hi)
gamma_sky = 3.0**p_star
print(f"p* = {p_star:.12f}")
print(f"H_2(p*) = {h2(p_star):.12f}, p* log2(3) = {p_star * log2_3:.12f}")
print(
    f"gamma_sky = 3^(p*) = {gamma_sky:.12f}, compression base gamma_sky/2 ="
    f" {gamma_sky/2:.12f}"
)

# 2. Climbing threshold p_climb = log_3(2)
p_climb = math.log(2.0) / math.log(3.0)
h2_climb = h2(p_climb)
gap_climb = 1.0 - h2_climb
base_climb = 2.0 ** (-gap_climb)
print(f"\np_climb = log_3(2) = {p_climb:.12f}")
print(f"1 - log_3(2) (Horizon-Window GoE fraction) = {1.0 - p_climb:.12f}")
print(f"H_2(log_3(2)) = {h2_climb:.12f}")
print(f"1 - H_2(log_3(2)) = {gap_climb:.12f}")
print(f"2^(-(1 - H_2(log_3(2)))) = {base_climb:.12f}")

# 3. Verify R=2 sky collision construction for ALL L >= 10
for l_mod_6 in range(6):
  inv2l = pow(2, 6 - l_mod_6, 9)
  good_s1 = []
  for s1 in range(1, 7):
    sky_mod = ((3 + pow(2, s1, 9)) * inv2l) % 9
    if sky_mod in (5, 7, 8):
      good_s1.append((s1, sky_mod))
  print(f"L ≡ {l_mod_6} (mod 6): valid (S_1, sky) pairs in 1..6 -> {good_s1}")
  assert len(good_s1) == 3

# 4. Compare actual sum of climbing in-degrees in S_{L_y} vs Hockey-Stick bound
actual_sum_deg = {
    8: 6,
    10: 23,
    12: 68,
    14: 423,
    16: 1051,
    18: 4113,
    20: 10890,
    22: 71910,
    24: 164672,
    26: 443892,
}

print("\nL_y | |S_Ly|   | R_min | Actual sum deg_climb | Hockey-Stick Bound | Bound / |S_Ly|")
for ly in range(8, 27, 2):
  s_ly = 1 << (ly - 2)
  r_min = 1
  while 3**r_min <= (1 << (ly - 1)):
    r_min += 1
  hs_bound = sum(math.comb(ly, r) for r in range(r_min, ly + 1))
  print(
      f"{ly:3d} | {s_ly:8d} | {r_min:5d} | {actual_sum_deg[ly]:20d} |"
      f" {hs_bound:18d} | {hs_bound / s_ly:.6f}"
  )
