import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


APP=Path(__file__).resolve().parents[1]/'experimental_line_app.py'


class LineAppTests(unittest.TestCase):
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
