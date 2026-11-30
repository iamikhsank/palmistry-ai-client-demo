# Fixed-slice image validation

This compares the tracker at commit `27d20f4b8436b84d3dfa5539a14639f17d5f9891` against the competing-path tracker with the shared-track ordering fix, shipped as pipeline `segment-evidence-v6`.

The same 24 client photos were selected by sorting all 124 source filenames and taking offset 12, limit 24. Both versions received the same detected landmarks per image. These are previously used evaluation photos, not an independent new test set. Subject independence is not established. Source photos and detailed evidence are private and excluded from this repository.

| Observation | Baseline | Updated |
| --- | ---: | ---: |
| Images | 24 | 24 |
| Hands detected | 24 | 24 |
| Runtime errors | 0 | 0 |
| Photos with any candidate | 21 | 20 |
| Heart-zone candidates | 19 | 15 |
| Head-zone candidates | 11 | 11 |
| Life-zone candidates | 6 | 5 |

These values measure availability, not semantic accuracy. Lower coverage alone does not prove higher precision. No labelled reference establishes correct line identity, complete length or branches. Partial tracing and crease switching remain limitations.

## Ordering defect found on real photos

Rejecting an ambiguous candidate before checking overlap removed evidence needed to reject another colliding label. The updated implementation checks overlap across all candidates first, then removes ambiguous candidates. A regression test verifies that dropping an ambiguous candidate cannot release its colliding label, including reversed dictionary order.

The private comparison bundle contains before/after overlays, source hashes, cached landmarks, per-path measurements, narratives and rejection reasons. It also retains the pre-fix experiment separately to make the defect inspectable.

## Runtime compatibility

An unconstrained Streamlit upgrade selected a Protobuf requirement incompatible with MediaPipe 0.10.21. A newer Arrow build also failed with the required NumPy 1.26.4 during table rendering. The experiment pins Streamlit 1.60.0, Protobuf 4.25.9 and PyArrow 24.0.0, matching the versions successfully imported and exercised by the local tests. Other dependency ranges remain as before.

All 85 local tests passed with the compatible environment, including the actual Streamlit report rendering tests. This test count is software validation, not an accuracy score. A fresh remote CI run is still required for the final commit.
