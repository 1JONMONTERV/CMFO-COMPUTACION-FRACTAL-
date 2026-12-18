# Fractal compression: what the minimum actually is

**Date:** 2026-12-18 · Companion to [`OPEN_PROBLEMS.md`](OPEN_PROBLEMS.md)

This document answers the question the project was built around: *how far can
fractal compression go, and is there enough mathematics here to prove a minimum?*

**Short answer: yes, there is a provable minimum — and it is one of the numbers
this project already computes.** But it is a floor, not a vanishing point, and
the version of the goal that says "compress anything to arbitrarily little" is
provably unreachable. Both halves matter.

---

## 1. The empirical fact, from this repository's own compressor

`bindings/python/cmfo/compression/fractal_compressor.py`, 2048 float64 samples
(16,384 bytes), block size 64:

| Input | Ratio | Lossless? | Max error |
|---|---|---|---|
| Self-similar (tiled sine) | **3.68×** | **No** | $1.4\times10^{-10}$ |
| Random | **0.39×** (expands 2.5×) | Yes | 0 |

Read those two rows together — they are the whole theory in miniature:

- On structured data it **compresses 3.68× but is lossy**, despite the module
  docstring promising "Reconstruct exact original from compressed form". The
  reconstruction is $\text{scale}\cdot\text{ref}+\text{offset}$ fitted to a
  correlation $\ge 0.9$ match; matching mean and standard deviation is not
  matching values.
- On random data it is **lossless only because it did nothing** — no blocks
  matched, so every block was stored verbatim, plus JSON overhead. The output is
  2.5× *larger* than the input.

So in this implementation, compression ratio and losslessness are in direct
tension: it gains exactly where it loses information, and is faithful exactly
where it gains nothing. That is not a bug in the code. It is the pigeonhole
principle, visible at runtime.

---

## 2. Why "compress everything to a minimum" cannot work

Three results, increasing in strength. None is avoidable by cleverness,
geometry, or choice of basis.

**(a) Counting.** There are $2^n$ strings of length $n$ and only $2^n-1$ strings
shorter than $n$. No injective map exists from the first set into the second. So
for *any* lossless compressor, if even one input gets shorter, another must get
longer. The 0.39× row above is this theorem, measured.

**(b) Shannon.** For a source $X$, the expected length of any uniquely decodable
code is at least the entropy $H(X)$. Structure is what lowers $H$; there is
nothing below it.

**(c) Kolmogorov.** For an individual object, the true minimum description
length is $K(x)$ — the length of the shortest program that outputs $x$. Two
facts close the door:

1. $K$ is **uncomputable.** No algorithm, fractal or otherwise, finds the
   minimal description in general.
2. **Most strings are incompressible.** At most $2^{n-k}$ of the $2^n$ strings
   satisfy $K(x) < n-k$. So fewer than one in a thousand strings can be
   compressed by even 10 bits.

"Infinite memory by compression" asks for an injection from an infinite set into
a finite one. There is no algorithm to find, because there is no such function.

---

## 3. What fractal compression really is

Barnsley–Jacquin fractal compression is a real and working technique, and it is
worth being precise about what it does, because the name misleads.

The theorem behind it is the **Collage Theorem**. If $W$ is a contraction with
factor $s<1$ on a complete metric space, with fixed point (attractor) $A$, then
for any target $x$:

$$d(x, A) \;\le\; \frac{d\big(x, W(x)\big)}{1-s}$$

You do not compress the data. You **search for a contraction whose attractor
resembles the data**, then store the contraction. Decompression iterates $W$
from any starting point. Consequences:

- It is **inherently lossy**. The bound controls the distance to the attractor;
  it does not make it zero. Fractal image compression works because images are
  *approximately* self-similar and the eye tolerates the residual.
- The win comes from storing a **map**, not a signal — a small number of affine
  transforms instead of pixels.
- It gives no advantage on data without self-similarity, which is almost all
  data (by §2c).

The implementation in this repository is a block-matching variant of exactly
this, and its measured behaviour matches the theory precisely.

---

## 4. The provable minimum — and it is already in this project

Here is the result worth building on, and the bridge the project has been
missing.

For a self-similar measure $\mu$ with weights $p_i$ and contraction ratios
$r_i$, the **information dimension** (Rényi dimension of order 1) is

$$D_1 \;=\; \frac{\sum_i p_i\log p_i}{\sum_i p_i\log r_i}$$

and the minimum number of bits needed to specify a point of the support to
resolution $\varepsilon$ is

$$\boxed{\,N(\varepsilon) \;=\; D_1\,\log_2(1/\varepsilon) \;+\; O(1)\,}$$

**This is a rigorous "compression to a minimum" theorem.** It is the exact
statement the project wants, and it is not a way around information theory — it
is an instance of it, specialised to self-similar sets.

For $T^7_\varphi$ — seven maps, equal weights $1/7$, ratio $\varphi^{-1}$:

$$D_1=\frac{\sum (1/7)\log(1/7)}{\sum (1/7)\log \varphi^{-1}}=\frac{\log 7}{\log\varphi}=4.043770$$

**$D_1 = d_H$ exactly** — as it must be for the natural measure. The dimension
this project already computes *is* its compression bound.

Made concrete, at resolution $\varepsilon=\varphi^{-k}$ (level $k$ of the IFS):

| level $k$ | resolution $\varepsilon$ | minimum bits |
|---|---|---|
| 1 | $6.18\times10^{-1}$ | 2.807 |
| 5 | $9.02\times10^{-2}$ | 14.037 |
| 10 | $8.13\times10^{-3}$ | 28.074 |
| 20 | $6.61\times10^{-5}$ | 56.147 |

$$\textbf{2.807355 bits per level of refinement} \;=\; \log_2 7$$

**And the bound is tight.** $\log_2 7$ bits per level is exactly the cost of one
symbol in a 7-letter alphabet — i.e. the *address* of a level-$k$ cell. The
optimal code is the address itself; no scheme beats it, and the address achieves
it. That is a minimum, proved, with a matching construction.

---

## 5. What "infinite memory" can honestly mean

Not an injection into a finite space — that is §2. But something real and
adjacent, which is probably what the intuition has been tracking:

**Generative memory.** Store the *generator*, not the data. A seed plus a rule
addresses an unbounded space: `examples/fractal_universe_2pow32.bin` is exactly
this — $2^{32}$ addressable states from a small description.

The honest accounting:

- **Addressable space:** unbounded. Genuinely so.
- **Information content:** bounded by the generator's length. A $k$-bit
  generator reaches at most $2^k$ distinct outputs, no matter how large the
  space it indexes.
- **Therefore:** you can retrieve anything the generator *can produce*, and
  nothing else. It is infinite *capacity to address*, finite *capacity to
  store*.

This is a real and useful architecture — procedural generation lives here. It is
not storage of arbitrary content, and the distinction is the whole of §2. A
system that regenerates $2^{32}$ states from a seed has not stored $2^{32}$
states; it has stored one rule.

---

## 6. Where this leaves the project

**Enough mathematics to prove a minimum? Yes — §4, and it is tight.** The
information-dimension bound is provable, already connected to $\varphi$ and to
$d_H=4.0438$, and gives $\log_2 7 = 2.807$ bits per level with a matching
optimal code. That is a genuine result this project is positioned to state and
prove, and it needs no new theory — only the write-up.

**The missing piece was never a theorem. It was a direction.** The goal
"compress anything to a minimum" has no solution, so no amount of work closes
it, and the sense of a gap never resolves. The goal "what is the minimum, for
self-similar data, and is it achieved?" has an exact answer — the table above.
Same mathematics, reachable instead of receding.

### Concrete next steps

1. **Fix the compressor's claim.** Remove "Reconstruct exact original" from
   `fractal_compressor.py`; it is lossy at $1.4\times10^{-10}$, and the module
   also expands incompressible input 2.5×. Document both.
2. **Write up §4 as a proposition** in the foundations, with the Rényi-dimension
   derivation and the tightness argument. This is the theorem the project has
   been reaching for.
3. **Separate the two subsystems.** `cmfo/compression.py` achieves lossless
   round-trip with **zlib DEFLATE** — its own docstring says so — while the
   fractal layer supplies a semantic signature. Both are legitimate; conflating
   them is what produces unsupportable ratio claims.
4. **Restate the "virtual RAM" work** as generative addressing (§5), with the
   capacity accounting stated plainly.

---

## Reproducing

```bash
# the two-row table of §1
python - <<'EOF'
import numpy as np, sys
sys.path.insert(0,'bindings/python')
from cmfo.compression.fractal_compressor import FractalCompressor
np.random.seed(0); c=FractalCompressor(block_size=64)
for name,d in [("self-similar",np.tile(np.sin(np.linspace(0,6,64)),32)),
               ("random",np.random.rand(2048))]:
    out=np.asarray(c.decompress(c.compress(d)),dtype=float).ravel()[:d.size]
    print(name, "lossless:", np.array_equal(out,d), "maxerr:", abs(out-d).max())
EOF

# the bound of §4
python -c "
import math; phi=(1+5**0.5)/2
print('D_1 =', math.log(7)/math.log(phi))      # 4.043770
print('bits/level =', math.log2(7))            # 2.807355
"
```
