# Visualization and download verification

Local verification on 2026-11-30 for segment-evidence-v9:

- 111 experimental application, geometry, visualization and reporting tests passed.
- A private cached-input replay passed 24 combinations: four views, three enhancement strengths (25, 65, 100), and palm focus on/off.
- Each PNG decoded successfully, matched the displayed preview dimensions, and had mean RGB difference below 8 compared with the JPEG preview (lossy encoding is expected).
- Narrative text stayed unchanged and the tracker was called only once while changing presentation controls.
- A public synthetic AppTest regression now checks view/focus download routing without private photographs.

The replay reused cached landmarks and tracker results. It is an application presentation/export check, not fresh inference, live Streamlit camera verification, or evidence of semantic line-label accuracy. Private photographs and derived coordinates are excluded from this repository. Full line identity, length and branch accuracy still require independently verified reference annotations.
