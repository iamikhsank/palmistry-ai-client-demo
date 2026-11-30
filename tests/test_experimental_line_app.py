import unittest
import io
import copy
import hashlib
import json
import base64
import re
from unittest.mock import patch
from PIL import Image
import numpy as np
from pathlib import Path
from streamlit.testing.v1 import AppTest


APP=Path(__file__).resolve().parents[1]/'experimental_line_app.py'


class LineAppTests(unittest.TestCase):
    def test_additional_segments_are_reported_and_toggle_without_retracing(self):
        segments=[{'id':'S01','source_xy':np.array([[220.,250.],[350.,260.],[470.,270.]]),
                   'length_palm_widths':.41,'position_palm':[.5,.3],
                   'region':'atas telapak, bagian tengah','direction':'melintang'}]
        with patch('streamlit.file_uploader',return_value=self.photo()), \
             patch('modules.line_geometry.detect_palm_landmarks',return_value=self.marks()), \
             patch('modules.experimental_line_tracker.track_main_lines',return_value=self.evidence()) as tracker, \
             patch('modules.experimental_crease_segments.trace_crease_segments',return_value=segments) as creases:
            app=AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            report=app.text_area[0].value
            self.assertIn('S01: posisi atas telapak',report)
            self.assertIn('panjang segmen 0.41',report)
            self.assertEqual(len(app.dataframe),2)
            app.checkbox[1].uncheck().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_area[0].value,report)
            tracker.assert_called_once()
            creases.assert_called_once()

    def test_download_matches_selected_view_and_focus(self):
        import streamlit as st
        original_download=st.download_button
        with patch('streamlit.file_uploader',return_value=self.photo()), \
             patch('modules.line_geometry.detect_palm_landmarks',return_value=self.marks()), \
             patch('modules.experimental_line_tracker.track_main_lines',return_value=self.evidence()) as tracker, \
             patch('streamlit.download_button',wraps=original_download) as downloads:
            app=AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            original_report=app.text_area[0].value
            for focus in (True,False):
                for mode in ('Hitam-putih + penanda','Hitam-putih','Foto + penanda','Peta garis'):
                    with self.subTest(mode=mode,focus=focus):
                        downloads.reset_mock()
                        app.radio[-1].set_value(mode)
                        app.checkbox[0].set_value(focus)
                        app.run()
                        self.assertFalse(app.exception)
                        calls=[c for c in downloads.call_args_list if str(c.args[0]).startswith('Unduh gambar analisis')]
                        self.assertEqual(len(calls),1)
                        call=calls[0]
                        png=Image.open(io.BytesIO(call.args[1]))
                        self.assertEqual(png.format,'PNG')
                        self.assertEqual(png.mode,'L' if mode in ('Hitam-putih','Peta garis') else 'RGB')
                        self.assertIn('_65_'+('fokus' if focus else 'penuh')+'_',call.kwargs['file_name'])
                        markup=next(m.value for m in app.markdown if 'Jalur analisis · Tangan kiri' in m.value)
                        jpeg=Image.open(io.BytesIO(base64.b64decode(re.search('base64,([^\"]+)',markup).group(1))))
                        self.assertEqual(png.size,jpeg.size)
                        difference=np.abs(np.asarray(png.convert('RGB'),float)-np.asarray(jpeg.convert('RGB'),float)).mean()
                        self.assertLess(difference,8)
                        self.assertEqual(app.text_area[0].value,original_report)
            tracker.assert_called_once()

    def test_switching_monochrome_view_keeps_same_prediction(self):
        with patch('streamlit.file_uploader',return_value=self.photo()), \
             patch('modules.line_geometry.detect_palm_landmarks',return_value=self.marks()), \
             patch('modules.experimental_line_tracker.track_main_lines',return_value=self.evidence()) as tracker:
            app=AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            report=app.text_area[0].value
            self.assertEqual(app.radio[-1].value,'Hitam-putih + penanda')
            app.radio[-1].set_value('Peta garis').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_area[0].value,report)
            app.slider[0].set_value(95).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state['line_result']['hands']['kiri']['visual_strength'],95)
            app.checkbox[0].uncheck().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_area[0].value,report)
            tracker.assert_called_once()

    def test_first_photo_visible_even_before_second_is_uploaded(self):
        with patch('streamlit.file_uploader',side_effect=lambda label,**kw:
                   self.photo() if 'kiri' in label else None):
            app=AppTest.from_file(str(APP)).run()
            app.selectbox[0].set_value('Dua tangan').run()
            self.assertFalse(app.exception)
            self.assertTrue(any('Foto asli · Tangan kiri' in item.value and
                                'data:image/jpeg;base64,' in item.value for item in app.markdown))
            self.assertTrue(any('Lengkapi foto tangan kanan' in item.value for item in app.warning))
            self.assertEqual(len(app.text_area),0)

    def test_pipeline_upgrade_discards_previous_cached_report(self):
        photo=self.photo()
        legacy_signature=hashlib.sha256(json.dumps({'mode':'Upload gambar',
            'sides':['kiri'],'images':{'kiri':hashlib.sha256(photo.getvalue()).hexdigest()}},
            sort_keys=True).encode()).hexdigest()
        with patch('streamlit.file_uploader',return_value=photo):
            app=AppTest.from_file(str(APP))
            app.session_state['line_signature']=legacy_signature
            app.session_state['line_result']={'report':'STALE REPORT FROM PREVIOUS PIPELINE'}
            app.run()
            self.assertFalse(app.exception)
            self.assertNotIn('line_result',app.session_state)
            self.assertEqual(len(app.text_area),0)
            self.assertNotEqual(app.session_state['line_signature'],legacy_signature)

    def test_overlay_does_not_bridge_unsupported_samples(self):
        marks=self.marks()
        evidence={'paths':{'kepala':{'source_xy':np.array([[200.,400.],[400.,420.],[600.,450.]]),
            'length_palm_widths':.66,'start_palm':[.2,.4],'end_palm':[.7,.5],
            'supported_samples':[True,False,True],'unsupported_samples':1}},
            'status':'candidates_found','rejected_paths':{}}
        with patch('streamlit.file_uploader',return_value=self.photo()), \
             patch('modules.line_geometry.detect_palm_landmarks',return_value=marks), \
             patch('modules.experimental_line_tracker.track_main_lines',return_value=evidence):
            app=AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            saved=app.session_state['line_result']
            self.assertEqual(saved['hands']['kiri']['overlay'].getpixel((400,420)),(180,150,130))
            self.assertIn('segment-evidence-v10',saved['evidence'])

    def photo(self,color=(180,150,130)):
        content=io.BytesIO()
        Image.new('RGB',(512,512),color).save(content,format='PNG')
        return content

    def test_initial_screen_has_no_result_or_runtime_error(self):
        app=AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.text_area),0)
        self.assertEqual(app.radio[0].value,'kiri')

    def test_camera_mode_opens_without_running_inference(self):
        app=AppTest.from_file(str(APP)).run()
        app.radio[1].set_value('Kamera').run()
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
        marks=self.marks()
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
            self.assertEqual(len(app.get('download_button')),3)
            self.assertEqual([tab.label for tab in app.tabs],
                ['Narasi siap salin','Detail pengukuran','Pembesaran garis'])
            self.assertEqual([metric.value for metric in app.metric],['1','1','0'])
            self.assertEqual(len(app.dataframe),1)
            markup=[item.value for item in app.markdown]
            self.assertTrue(any('Jalur analisis · Tangan kiri' in text and
                                'data:image/jpeg;base64,' in text for text in markup))
            self.assertTrue(any('foto tanpa penanda' in text for text in markup))

    def pair_uploads(self,label,**kwargs):
        return self.photo((180,150,130) if 'kiri' in label else (181,150,130))

    def evidence(self):
        return {'paths':{'kepala':{'source_xy':np.array([[200.,400.],[400.,420.],[600.,450.]]),
            'length_palm_widths':.66,'start_palm':[.2,.4],'end_palm':[.7,.5]}},
            'status':'candidates_found','rejected_paths':{}}

    def marks(self):
        marks=np.full((21,2),.5)
        marks[[0,1,5,9,13,17]]=[[.5,.9],[.2,.65],[.2,.2],[.4,.2],[.6,.2],[.8,.2]]
        return marks

    def test_pair_report_has_both_sides_and_separate_evidence(self):
        with patch('streamlit.file_uploader',side_effect=self.pair_uploads), \
             patch('modules.line_geometry.detect_palm_landmarks',side_effect=lambda image:self.marks()), \
             patch('modules.experimental_line_tracker.track_main_lines',side_effect=lambda *args:copy.deepcopy(self.evidence())):
            app=AppTest.from_file(str(APP)).run()
            app.selectbox[0].set_value('Dua tangan').run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            report=app.text_area[0].value
            self.assertEqual(report.count('KETERANGAN TELAPAK TANGAN KIRI'),1)
            self.assertEqual(report.count('KETERANGAN TELAPAK TANGAN KANAN'),1)
            self.assertEqual(set(app.session_state['line_result']['hands']),{'kiri','kanan'})
            self.assertEqual([metric.value for metric in app.metric],['2','2','0'])
            self.assertEqual(len(app.dataframe[0].value),6)

    def test_pair_failure_does_not_present_partial_report_as_complete(self):
        with patch('streamlit.file_uploader',side_effect=self.pair_uploads), \
             patch('modules.line_geometry.detect_palm_landmarks',side_effect=[self.marks(),None]), \
             patch('modules.experimental_line_tracker.track_main_lines',return_value=self.evidence()):
            app=AppTest.from_file(str(APP)).run()
            app.selectbox[0].set_value('Dua tangan').run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.text_area),0)
            self.assertNotIn('line_result',app.session_state)
            self.assertTrue(any('Laporan gabungan belum dibuat' in w.value for w in app.warning))

    def test_duplicate_photo_not_treated_as_two_hands(self):
        with patch('streamlit.file_uploader',return_value=self.photo()):
            app=AppTest.from_file(str(APP)).run()
            app.selectbox[0].set_value('Dua tangan').run()
            self.assertFalse(app.exception)
            self.assertIn('Gunakan foto berbeda',app.error[0].value)
            self.assertEqual(len(app.button),0)

    def test_missing_right_photo_clears_previous_pair_report(self):
        available={'right':True}
        def uploaded(label,**kwargs):
            if 'kanan' in label and not available['right']:
                return None
            return self.pair_uploads(label,**kwargs)
        with patch('streamlit.file_uploader',side_effect=uploaded), \
             patch('modules.line_geometry.detect_palm_landmarks',side_effect=lambda image:self.marks()), \
             patch('modules.experimental_line_tracker.track_main_lines',side_effect=lambda *args:copy.deepcopy(self.evidence())):
            app=AppTest.from_file(str(APP)).run()
            app.selectbox[0].set_value('Dua tangan').run()
            app.button[0].click().run()
            self.assertIn('line_result',app.session_state)
            available['right']=False
            app.run()
            self.assertFalse(app.exception)
            self.assertNotIn('line_result',app.session_state)
            self.assertIn('Lengkapi foto tangan kanan',app.warning[0].value)



