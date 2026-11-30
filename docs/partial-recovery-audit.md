# Partial-segment recovery audit

Local audit, 2026-11-30. Three existing private photos were retraced using cached landmarks (no new hand-detector evaluation). Current v10 produced five zone paths; opt-in recovery produced six. The added path still had poor agreement with its provisional reference. Existing paths also showed substantial disagreement. More paths are not evidence of better semantic accuracy.

All nine reference zone entries remain excluded from strict evaluation: none has independent verification. Exploratory AI references are non-blind and are not suitable training truth. No accuracy figure is claimed. Private photographs, labels and coordinates are excluded from GitHub.

The new `recover_partial=True` option is disabled by default; the Streamlit call retains default behavior. It searches a shared longitudinal window across three response scales when full tracing fails or diverges. A window must cover at least 35% of the original band, with at least 80% support, mean response at least 0.45, and cross-scale agreement. Ambiguity and cross-zone overlap checks still apply. Long blank gaps are never joined. Returned paths expose `partial_recovery` and `search_band_fraction`.

121 local tests passed. New cases cover long-gap separation, tiny-fragment rejection, signal absent at one scale, localization of cross-scale agreement, and explicit opt-in. Existing random-texture, mirroring, coordinate, narrative and UI tests remain passing.

Promotion requires independently reviewed line identity on a small reference subset and a separate holdout. The current candidate was not enabled in the live application because this audit did not demonstrate semantic improvement. Branch topology and whole-line length remain unresolved.
