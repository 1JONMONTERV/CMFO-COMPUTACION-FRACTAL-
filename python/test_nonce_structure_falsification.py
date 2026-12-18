"""Decisive test: does restricting the nonce's low byte improve your odds?

If SHA-256d had exploitable structure, nonces whose low byte lies in the
'favoured' range seen in real blocks would produce low hashes more often.
"""
import hashlib, struct, csv, numpy as np

# real block header fields (height 905561), nonce left free
row = next(csv.DictReader(open('bloques_100.csv')))
prev = bytes.fromhex('0'*64)                      # prev-block not in csv; irrelevant to the test
merkle = bytes.fromhex(row['merkleroot'])[::-1]
base = struct.pack('<I', 0x20000000) + prev + merkle + struct.pack('<I', 1756000000) + struct.pack('<I', 0x1715a35c)
assert len(base) == 76

N = 400_000
lead = np.zeros(N, dtype=np.int16)
lowb = np.zeros(N, dtype=np.uint8)
for i in range(N):
    h = hashlib.sha256(hashlib.sha256(base + struct.pack('<I', i)).digest()).digest()
    v = int.from_bytes(h[::-1], 'big')            # bitcoin compares reversed
    lead[i] = 256 - v.bit_length()
    lowb[i] = i & 0xFF

# 'favoured' = low byte < 128  (72/100 of real nonces fell here)
fav = lowb < 128
print(f"nonces hashed: {N:,}   favoured(low byte<128): {fav.sum():,}  other: {(~fav).sum():,}\n")
print(f"{'group':<22}{'n':>9}{'mean lead0':>12}{'>=16 zeros':>12}{'>=20 zeros':>12}")
for name, m in [("low byte < 128", fav), ("low byte >= 128", ~fav)]:
    L = lead[m]
    print(f"{name:<22}{len(L):>9}{L.mean():>12.4f}{(L>=16).sum():>12}{(L>=20).sum():>12}")

from scipy import stats
t = stats.mannwhitneyu(lead[fav], lead[~fav])
print(f"\nMann-Whitney U on leading-zero counts: p = {t.pvalue:.4f}")
c = stats.chi2_contingency([[(lead[fav]>=16).sum(), (lead[fav]<16).sum()],
                            [(lead[~fav]>=16).sum(), (lead[~fav]<16).sum()]])
print(f"Chi-square, P(>=16 zeros) favoured vs not: p = {c.pvalue:.4f}")
print(f"\nexpected P(>=16 zeros) = 2^-16 = {2**-16:.3e}; observed = {(lead>=16).mean():.3e}")

# ---------------------------------------------------------------------------
# RESULT (400,000 hashes, real header, 2026-12-18)
#
#   group                    n        mean lead0   >=16 zeros
#   low byte < 128    200,064           0.9971              4
#   low byte >= 128   199,936           1.0016              3
#
#   Mann-Whitney p = 0.1352      Chi-square p = 1.0000
#   observed P(>=16 zeros) = 1.75e-05   vs   2^-16 = 1.53e-05
#
# Interpretation. The low byte of HISTORICALLY OBSERVED nonces really is
# non-uniform (KS D=0.2344, p<0.0001 over 100 real blocks; 72/100 below 128).
# That signal is real. But it describes how miners SEARCHED, not which nonces
# are VALID: the reported nonce is wherever a miner's enumeration stopped.
# Restricting a search to the favoured range changes nothing, because for every
# nonce the per-trial success probability is exactly 2^-k.
#
# This file exists so the claim stays falsifiable. If a filter ever does beat
# uniform search, this test will show it: the two rows will differ.
# ---------------------------------------------------------------------------
