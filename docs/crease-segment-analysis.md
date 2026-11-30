# Whole-palm crease fragments (v10)

The experimental application now traces additional dark-structure fragments across the canonical palm, independent of the three named-zone paths. Cyan overlays, copyable descriptions and a table expose each retained fragment's relative length, position and direction. Additional overlays can be hidden without recomputing analysis; PNG export follows the selected overlay state.

Fragments require a response across three spatial scales and a minimum length of 0.12 palm widths; at most 40 longest fragments are retained. Thinning produces a graph split at junctions, with no gap closing or assumed continuation through intersections. This does not establish semantic line identity, branch counts, full-line length or age; skin texture, shadow and creases can still produce responses. Main-zone filters are unchanged.

Validation: 116 local tests passed, including blank-image rejection, distinct synthetic creases, separated paths, junction splitting and Streamlit narrative/toggle behavior. A local replay of one existing private photo, using cached landmarks/main paths and freshly computed additional fragments, found four additional fragments. All 24 view/strength/focus combinations passed display/export checks. This is not a semantic-accuracy evaluation or a live camera test. Private photos and coordinates are excluded from GitHub.
