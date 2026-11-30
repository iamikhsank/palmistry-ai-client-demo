# Standalone palm-line experiment

Entry point: `experimental_line_app.py`, on branch `experiment/stable-line-narrative`.

This is an isolated research interface, not the production client app. It includes camera/upload, an explicit hand-side selection, hand detection before tracing, source-image path overlays, copyable paragraphs, TXT download and JSON evidence download. Inputs over 15 MB or 30 megapixels are refused. A changed or removed input invalidates the previous report.

## Run

Use Python 3.12; the pinned MediaPipe 0.10.21 package does not support the default Python 3.13 Colab runtime used in this session. Install the repository requirements, then:

```sh
python -m streamlit run experimental_line_app.py
```

For the 24-photo comparison:

```sh
python benchmark_line_tracker.py --source PATH_TO_PRIVATE_PHOTOS --output NEW_OUTPUT_DIRECTORY --offset 12 --limit 24
```

Do not reuse an existing benchmark output directory. Camera permission is required in the browser. A visible camera control was tested through Streamlit AppTest; an actual device capture was not performed in this iteration.

## New quality gate

Different named hypotheses sharing more than 18% of either uniformly arc-length sampled path within 2.5% of palm width are both excluded. The threshold is an experimental rule, not learned or validated accuracy. A short geometric crossing remains allowed. Rejection reasons are included in tracker output and benchmark JSON. This addresses duplicate-track ambiguity, not every possible switch at a crossing.

On the same 24 additional image files as the previous run:

| Observation | Before overlap rejection | After overlap rejection |
|---|---:|---:|
| Photos with at least one candidate | 21 | 21 |
| Heart-zone candidates | 19 | 19 |
| Head-zone candidates | 13 | 11 |
| Life-zone candidates | 8 | 6 |
| Photos with rejected shared paths | not checked | 2 |
| Errors | 0 | 0 |

Coverage is not semantic accuracy. Line identities, full-line length and branch counts remain unvalidated. The two photos removed head/life hypotheses which shared a long trace; removal does not prove the remaining hypotheses correct.

48 local tests passed, including genuine Streamlit AppTest execution. UI-only tests inject explicit image/landmark/path fixtures to check non-hand blocking, copyable evidence text, downloads and stale-result clearing; these fixture tests are not ML accuracy tests. The Colab run used real client photo inputs and no mocked detector.

Executed comparison and paragraphs:
https://colab.research.google.com/drive/1BO1dRO3yIwGCuGIoXyeGmSFpCFvGXWvx#scrollTo=WHpwMW8r2C5W

No private source photos or overlays are published in the repository. No production deployment or model retraining was performed in this iteration.
