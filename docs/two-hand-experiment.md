# Two-hand descriptive report experiment

Use `experimental_line_app.py` and select **Dua tangan**. Supply separate left/right photos through upload or camera slots. Hand side is declared by the slot, not inferred. A single **Analisis foto** action runs the two inputs separately and creates one copyable report and one TXT download with both headings. JSON evidence stays separated by hand.

Changing either photo, input mode or hand selection clears the previous report. Removing one photo blocks a combined result. Identical bytes in both slots are rejected. If either detector or tracing call raises an error, no partial combined report is presented as complete. Missing paths in a successfully processed hand remain explicitly unmeasured; the app does not fill them from the other hand.

52 local tests passed, including actual Streamlit AppTest execution. New tests cover two reports with distinct headings, non-hand failure on one side, duplicate inputs and removal of a previously analyzed hand. UI fixture tests use injected detection/path evidence and do not prove ML accuracy or physical camera operation. Prior Colab tests cover actual client photos individually; this iteration did not retrain the model or rerun those unchanged detector/tracker functions.

Line identities, complete-line lengths and branches remain unvalidated. The app continues to describe traced segments in named reference zones. This standalone entry point has not been deployed to the client Streamlit app.
