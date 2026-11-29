# Reference-based geometry evaluation

Run after producing `results.json` with `benchmark_line_tracker.py`:

```bash
python -m modules.line_reference_evaluation --references references.json --predictions results.json --output evaluation.json
```

The reference document has a `references` list. Each entry contains `file`, `sha256`, `coordinate_space`, `palm_width_px` and a `lines` map keyed by `kehidupan`, `kepala` or `asmara`. Each line carries `status` and, when assessable, a pixel polyline in `xy`.

Statuses:

- `provisional_ai`: excluded by default. `--include-provisional` enables debugging only and labels every comparison accordingly.
- `unassessable`: always excluded; never treated as a missing or absent anatomical line.
- `verified`: requires `reviewer` and `reviewed_at`. Use only after actual independent review. Adding those strings does not validate a trace; this tool cannot authenticate reviewer expertise.

Source hashes and coordinate-frame descriptions must match. Duplicate source names are rejected. Missing predictions, untraced zones and excluded references are separate outcomes. Zones not annotated are unknown, not negative examples.

Metrics describe bidirectional mean/p95 point-to-polyline distance, covered reference span, predicted span near the reference, endpoint error and length ratio. Distances use palm width units. The default 0.03 tolerance is an explicit debugging setting, not a validated acceptance threshold. Point-to-segment distances avoid dependence on reference vertex density; arc-length sampling remains an approximation.

The initial private reference bundle contains three previously used evaluation photos, six approximate AI traces and three unassessable zones. The annotator had previously seen model overlays, so the set is neither blinded nor independently verified. Strict evaluation excludes all nine entries. Exploratory comparison can compare only three of the six provisional traces because the other zones have no retained prediction. Several geometric mismatches require further investigation; these numbers cannot establish semantic accuracy.

Do not train on these provisional annotations as authoritative targets. No branch labels, age estimates, physical measurements or final accuracy scores have been produced. Private coordinates, photographs and overlays must remain outside the public repository.
