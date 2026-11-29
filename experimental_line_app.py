"""Standalone experiment: streamlit run experimental_line_app.py.

Kept separate from the client deployment until semantic accuracy is validated.
"""
import hashlib
import io
import json
import numpy as np
from PIL import Image,ImageOps,ImageDraw,UnidentifiedImageError
import streamlit as st
from modules.line_geometry import detect_palm_landmarks
from modules.experimental_line_tracker import track_main_lines
from modules.experimental_path_report import segment_measurements,describe_tracked_paths

st.set_page_config(page_title='Analisis Segmen Telapak',page_icon='✋',layout='wide')
st.title('Analisis Segmen Telapak')
st.caption('Foto → validasi tangan → pelacakan segmen → uraian siap salin')
st.info('Versi eksperimen. Nama zona belum menjadi identifikasi garis yang tervalidasi. '
        'Pengukuran berlaku untuk segmen terlacak pada foto.')

with st.sidebar:
    st.header('Masukkan foto')
    side=st.radio('Sisi tangan',['kiri','kanan'],format_func=str.capitalize)
    mode=st.radio('Sumber foto',['Upload gambar','Kamera'])
    st.caption('Telapak terbuka, jari terlihat, cahaya merata, dan kamera sejajar telapak.')
    uploaded=(st.file_uploader('Foto telapak tangan',type=['jpg','jpeg','png'])
              if mode=='Upload gambar' else st.camera_input('Ambil foto telapak tangan'))

if uploaded is None:
    st.session_state.pop('line_result',None)
    st.write('Unggah foto atau ambil gambar lewat kamera untuk memulai.')
    st.stop()

raw=uploaded.getvalue()
signature=hashlib.sha256(raw+side.encode()+mode.encode()).hexdigest()
if st.session_state.get('line_signature')!=signature:
    st.session_state.pop('line_result',None)
    st.session_state['line_signature']=signature
if len(raw)>15*1024*1024:
    st.error('Ukuran foto maksimal 15 MB.')
    st.stop()
try:
    with Image.open(io.BytesIO(raw)) as opened:
        if opened.width*opened.height>30_000_000:
            raise ValueError('Resolusi terlalu besar. Gunakan foto maksimal 30 megapiksel.')
        image=ImageOps.pad(ImageOps.exif_transpose(opened).convert('RGB'),
                           (1024,1024),color=(245,245,245))
except (UnidentifiedImageError,OSError,ValueError) as error:
    st.error(f'Foto tidak dapat dibaca: {error}')
    st.stop()

preview,description=st.columns([1,1])
with preview:
    st.image(image,caption='Foto yang dianalisis',use_container_width=True)
with description:
    st.subheader(f'Tangan {side}')
    st.write('Uraian berisi posisi, arah, bentuk lintasan, dan panjang relatif segmen. '
             'Sisi tangan mengikuti pilihan Anda.')
    run=st.button('Analisis foto',type='primary',use_container_width=True)

if run:
    st.session_state.pop('line_result',None)
    try:
        with st.spinner('Memeriksa telapak dan menelusuri garis…'):
            rgb=np.asarray(image)
            marks=detect_palm_landmarks(rgb)
            if marks is None:
                st.error('Input harus berupa foto tangan dengan telapak terbuka. '
                         'Pastikan jari dan telapak terlihat jelas.')
            else:
                result=track_main_lines(rgb,marks)
                width=float(np.linalg.norm((marks[17]-marks[5])*1023))
                overlay=image.copy()
                drawing=ImageDraw.Draw(overlay)
                for name,item in result['paths'].items():
                    item['measurements']=segment_measurements(item['source_xy'],width)
                    drawing.line([tuple(p) for p in item['source_xy']],width=4,
                                 fill={'asmara':'#facc15','kepala':'#2563eb','kehidupan':'#ef4444'}[name])
                report=describe_tracked_paths(side,result['paths'])
                evidence=json.dumps(result,ensure_ascii=False,indent=2,
                                    default=lambda item:item.tolist() if isinstance(item,np.ndarray) else item)
                st.session_state['line_result']={'overlay':overlay,'report':report,
                    'evidence':evidence,'count':len(result['paths']),
                    'rejected':result.get('rejected_paths',{})}
    except (ValueError,RuntimeError,ImportError,AttributeError) as error:
        st.error('Analisis belum dapat diselesaikan. Foto harus memperlihatkan seluruh telapak.')
        with st.expander('Detail teknis'):
            st.code(str(error))

saved=st.session_state.get('line_result')
if saved:
    st.divider()
    left,right=st.columns([1,1])
    with left:
        st.subheader('Jalur yang digunakan')
        st.image(saved['overlay'],use_container_width=True)
        st.caption('Kuning: zona asmara · Biru: zona kepala · Merah: zona kehidupan')
        if saved['rejected']:
            st.caption('Jalur yang berbagi lintasan terlalu panjang dikeluarkan dari uraian.')
        if not saved['count']:
            st.warning('Belum ada segmen yang memenuhi pemeriksaan gambar. Coba ambil ulang foto.')
    with right:
        st.subheader('Uraian hasil')
        st.write(saved['report'])
        st.text_area('Teks siap salin',saved['report'],height=360)
        st.download_button('Unduh uraian TXT',saved['report'],
                           file_name=f'uraian_telapak_{side}.txt',mime='text/plain')
        with st.expander('Bukti pengukuran'):
            st.download_button('Unduh bukti JSON',saved['evidence'],
                               file_name=f'bukti_telapak_{side}.json',mime='application/json')
