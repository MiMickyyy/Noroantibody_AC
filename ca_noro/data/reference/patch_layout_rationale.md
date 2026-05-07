# Patch Layout Rationale

This first-pass layout is a hand-built 2D abstraction of the antigen binding face.
It is intentionally coarse and is meant to preserve the local epitope logic from the
existing Stage 1-9 Norovirus design results rather than any atomistic geometry.

Design choices:
- The WT-preferred patch family is placed as one coherent zone with a core and support shell.
- The alternative-pose patch family is placed as a separate zone with a compact core,
  a support basin, and an upper rim-support strip.
- The two binding families are close enough to be comparable on the same surface,
  but distinct enough that the CA can express different local occupancy strategies.
- Background fills the rest of the grid and remains non-binding.

This makes the first-pass simulator interpretable in a BIEN225 context while staying
faithful to the real Norovirus nanobody optimization logic.
