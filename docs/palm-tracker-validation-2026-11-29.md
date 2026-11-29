# Palm tracing experiment — 29 November 2026

Branch: experiment/stable-line-narrative. Production Streamlit has not been changed.

## Observed comparison

Same first 12 alphabetically sorted source photos from the existing client sample folder; no manual line annotations.

| Method | Photos with any candidate path | Heart-zone candidates | Head-zone candidates | Life-zone candidates | Runtime errors |
|---|---:|---:|---:|---:|---:|
| Original component tracing | 2/12 | Not aggregated | Not aggregated | Not aggregated | 0 |
| Palm ROI component tracing | 1/12 | Not aggregated | Not aggregated | Not aggregated | 0 |
| Smooth tracing, first iteration | 11/12 | 11 | 0 | 7 | 0 |
| Curvature penalty and masked margin trimming | 12/12 | 12 | 4 | 9 | 0 |

These are candidate coverage counts, not precision, recall, or accuracy. The same images guided development, so these counts do not measure generalization. Original tracing and ROI were evaluated at a different intermediate sampling resolution than canonical smooth tracing. This is a pipeline comparison, not an isolated controlled test of cropping alone.

## Changes

- Normalize orientation in a landmark-based palm coordinate grid, including mirrored hands.
- Use separate search bands for head and heart hypotheses, avoiding the old overlapping zone thresholds.
- Trace image response with slope and curvature penalties rather than taking the longest path through an entire connected skeleton.
- Reject insufficient signal, long unsupported gaps, disconnected mask paths, and paths inconsistent across three ridge filter radii.
- Trim only masked boundary columns while retaining coordinates in the source image.
- Preserve polylines, partial-path length in palm-width units, start/end coordinates, and image-signal support for inspection.

33 local unit tests passed. Tests cover geometry round trips, mirror transforms, blank inputs, long gaps, invalid masks, signal tracing, and the previous regression suite. Unit test success does not establish semantic accuracy.

## Current limits

Visual inspection still shows partial paths and possible switching between nearby creases. Named zones remain hypotheses; the system has not been trained to segment the life/head/heart lines. Measured lengths refer to the traced segment, not necessarily the complete palm line. Image-signal support is not model confidence. Branch counts, age positions, and physical lengths are not provided.

Do not promote these hypotheses into definitive client narratives or report 100% accuracy from 12/12 coverage. Next evaluation needs images not used for tuning, and a small independently checked set of line paths to measure identification and length error.

Executed notebook: https://colab.research.google.com/drive/1BO1dRO3yIwGCuGIoXyeGmSFpCFvGXWvx#scrollTo=VDP9iTV50baS

Private overlays and per-photo results remain in the user's Drive benchmark folder; they are not embedded in this repository.
