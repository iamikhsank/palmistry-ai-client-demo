# Additional-photo validation and descriptive reports

Evaluated the frozen tracker on the next 24 alphabetically sorted image files after the 12 tuning photos. No tracker parameters were changed during this evaluation. Different files do not establish subject-independent testing: left/right hands or repeated people may occur across slices.

| Observation | Count |
|---|---:|
| Photos evaluated | 24 |
| Hands detected | 24 |
| Photos with at least one candidate path | 21 |
| Heart-zone candidates | 19 |
| Head-zone candidates | 13 |
| Life-zone candidates | 8 |
| Processing errors | 0 |

Coverage is not accuracy. No ground-truth line annotations are available. Per-zone counts may overlap within a photo; they are not counts of correctly identified lines.

Added modules/experimental_path_report.py: reports now include observed segment start/end positions, curve departure, shape, and relative segment length. Reports omit missing lines instead of filling them, do not infer age or branch count, and explicitly separate named reference zones from validated line identities. The selected left/right heading is user-supplied, not inferred by this formatter.

Added benchmark_line_tracker.py with explicit source/output/offset/limit arguments, per-photo errors, incremental JSON results, private overlays, and descriptive outputs for explicitly selected hand sides. Reusing an output directory fails to protect previous results.

39 local unit tests passed. The live Colab benchmark exited successfully. Two examples with the most candidate zones were rendered and inspected; this presentation selection is biased toward coverage and does not validate the whole set. Visual inspection still shows partial paths and possible switching at crease crossings. Complete-line length accuracy remains unmeasured.

Results and paragraphs are saved in the experiment notebook:
https://colab.research.google.com/drive/1BO1dRO3yIwGCuGIoXyeGmSFpCFvGXWvx#scrollTo=WHpwMW8r2C5W

Production Streamlit has not been changed. Private source photos, measurements, and overlays were not published into this repository.
