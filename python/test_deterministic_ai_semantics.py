"""Replicates demo_deterministic_ai.semantic_encode exactly, then asks:
   is the deterministic output related to the input's MEANING?"""
import hashlib, math

def semantic_encode(text):                      # verbatim logic from the demo
    h = hashlib.sha256(text.encode()).hexdigest()
    hash_int = int(h[:16], 16)
    angle = (hash_int % 10000) / 10000 * 2 * math.pi
    return complex(math.cos(angle), math.sin(angle))   # phi_cos/phi_sin -> cos/sin

kb = {'positive': complex(math.cos(0.0), math.sin(0.0)),
      'negative': complex(math.cos(math.pi), math.sin(math.pi)),
      'neutral':  complex(math.cos(math.pi/2), math.sin(math.pi/2))}

def predict(t):
    v = semantic_encode(t)
    best, bd = None, 1e9
    for c, cv in sorted(kb.items()):
        d = abs(v - cv)
        if d < bd: bd, best = d, c
    return best, bd

print("A. Is it deterministic?  (same input, 5 runs)")
print("   ", [predict("Este producto es excelente")[0] for _ in range(5)])

print("\nB. Do SEMANTICALLY IDENTICAL inputs agree?")
for t in ["Este producto es excelente", "Este producto es excelentes",
          "Este producto es excelente.", "este producto es excelente"]:
    print(f"   {predict(t)[0]:>9}  <- {t!r}")

print("\nC. Do OPPOSITE inputs differ?")
for t in ["excelente", "terrible", "maravilloso", "horrible", "perfecto", "pésimo"]:
    print(f"   {predict(t)[0]:>9}  <- {t!r}")

print("\nD. Distribution over 3000 random-ish phrases:")
from collections import Counter
c = Counter(predict(f"frase numero {i}")[0] for i in range(3000))
print("   ", dict(c), " <- a fixed random partition, not sentiment")

# ---------------------------------------------------------------------------
# RESULT (2026-12-18)
#
#   A. deterministic?        YES - 5/5 identical. The claim is true.
#   B. semantics preserved?  NO  - "Este producto es excelente" -> neutral
#                                  "este producto es excelente" -> positive
#                                  (one capital letter flips the answer)
#   C. opposites separated?  NO  - excelente -> negative, terrible -> neutral,
#                                  perfecto -> positive, pesimo -> neutral
#   D. 3000 phrases          {neutral: 752, positive: 1114, negative: 1134}
#                            i.e. a fixed random partition, not sentiment
#
# Why. semantic_encode is SHA-256(text) -> angle -> nearest of 3 fixed points.
# SHA-256 is designed to destroy input structure, so the output is perfectly
# reproducible and unrelated to meaning. The system is a stable random labeller.
#
# The general point: determinism is FREE. A lookup table is 100% deterministic;
# so is print("positive"). Determinism is the default for any fixed computation
# - you have to add sampling to lose it. So a determinism demo says nothing
# about capability, which is the only hard part. The question that separates
# them is "what can it do that a stochastic system cannot, and how is that
# measured?"
# ---------------------------------------------------------------------------
