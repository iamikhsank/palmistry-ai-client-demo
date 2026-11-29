import unittest
import io
from unittest.mock import patch
from PIL import Image
import numpy as np
from pathlib import Path
from streamlit.testing.v1 import AppTest


APP=Path(__file__).resolve().parents[1]/'experimental_line_app.py'


class LineAppTests(unittest.TestCase):
    def photo(self):
        content=io.BytesIO()
        Image.new('RGB',(512,512),(180,150,130)).save(content,format='PNG')
        return content

    def test_initial_screen_has_no_result_or_runtime_error(self):
        app=AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.text_area),0)
        self.assertEqual(app.sidebar.radio[0].value,'kiri')

    def test_camera_mode_opens_without_running_inference(self):
        app=AppTest.from_file(str(APP)).run()
        app.sidebar.radio[1].set_value('Kamera').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('camera_input')),1)

    def test_removing_photo_discards_old_narrative(self):
        app=AppTest.from_file(str(APP))
        app.session_state['line_result']={'report':'STALE RESULT'}
        app.run()
        self.assertFalse(app.exception)
        self.assertNotIn('line_result',app.session_state)
        self.assertFalse(any('STALE RESULT' in item.value for item in app.markdown))

    def test_no_hand_blocks_report_generation(self):
        # UI behavior fixture only; not a hand-detector accuracy test.
        with patch('streamlit.file_uploader',return_value=self.photo()), \
             patch('modules.line_geometry.detect_palm_landmarks',return_value=None), \
             patch('modules.experimental_line_tracker.track_main_lines') as tracker:
            app=AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn('Input harus berupa foto tangan',app.error[0].value)
            self.assertEqual(len(app.text_area),0)
            tracker.assert_not_called()

    def test_valid_evidence_produces_copyable_report(self):
        marks=np.full((21,2),.5); marks[5]=[.2,.2]; marks[17]=[.8,.2]
        evidence={'paths':{'kepala':{'source_xy':np.array([[200.,400.],[400.,420.],[600.,450.]]),
            'length_palm_widths':.66,'start_palm':[.2,.4],'end_palm':[.7,.5]}},
            'status':'candidates_found','rejected_paths':{}}
        with patch('streamlit.file_uploader',return_value=self.photo()), \
             patch('modules.line_geometry.detect_palm_landmarks',return_value=marks), \
             patch('modules.experimental_line_tracker.track_main_lines',return_value=evidence):
            app=AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn('Zona garis kepala:',app.text_area[0].value)
            self.assertIn('0.66',app.text_area[0].value)
            self.assertEqual(len(app.get('download_button')),2)
