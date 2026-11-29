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
from modules.experimental_path_report import segment_measurements,describe_tracked_paths,summarize_tracked_hands

PIPELINE_VERSION='segment-evidence-v5'
st.set_page_config(page_title='Analisis Segmen Telapak',page_icon='✋',layout='wide')
st.title('Analisis Segmen Telapak')
st.caption('Foto → validasi tangan → pelacakan segmen → uraian siap salin')
st.caption(f'Versi analisis: {PIPELINE_VERSION}')
st.info('Versi eksperimen. Nama zona belum menjadi identifikasi garis yang tervalidasi. '
        'Pengukuran berlaku untuk segmen terlacak pada foto.')

with st.sidebar:
    st.header('Masukkan foto')
    analysis_mode=st.selectbox('Mode analisis',['Satu tangan','Dua tangan'])
    sides=([st.radio('Sisi tangan',['kiri','kanan'],format_func=str.capitalize)]
           if analysis_mode=='Satu tangan' else ['kiri','kanan'])
    mode=st.radio('Sumber foto',['Upload gambar','Kamera'])
    st.caption('Telapak terbuka, jari terlihat, cahaya merata, dan kamera sejajar telapak.')
    uploads={}
    for side in sides:
        label=f'Foto telapak tangan {side}'
        uploads[side]=(st.file_uploader(label,type=['jpg','jpeg','png'],key=f'upload_{side}')
                       if mode=='Upload gambar' else st.camera_input(label,key=f'camera_{side}'))

raws={side:uploaded.getvalue() for side,uploaded in uploads.items() if uploaded is not None}
signature=hashlib.sha256(json.dumps({'pipeline_version':PIPELINE_VERSION,'mode':mode,'sides':sides,
    'images':{side:hashlib.sha256(raw).hexdigest() for side,raw in raws.items()}},
    sort_keys=True).encode()).hexdigest()
if st.session_state.get('line_signature')!=signature:
    st.session_state.pop('line_result',None)
    st.session_state['line_signature']=signature
if not raws:
    st.session_state.pop('line_result',None)
    st.write('Unggah foto atau ambil gambar lewat kamera untuk memulai.')
    st.stop()
if len(raws)!=len(sides):
    st.session_state.pop('line_result',None)
    missing=', '.join(side for side in sides if side not in raws)
    st.warning(f'Lengkapi foto tangan {missing} untuk menghasilkan laporan dua tangan.')
    st.stop()
if len(sides)==2 and raws['kiri']==raws['kanan']:
    st.session_state.pop('line_result',None)
    st.error('Gunakan foto berbeda untuk tangan kiri dan kanan.')
    st.stop()

images={}
for side,raw in raws.items():
    if len(raw)>15*1024*1024:
        st.error(f'Ukuran foto tangan {side} maksimal 15 MB.')
        st.stop()
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width*opened.height>30_000_000:
                raise ValueError('Gunakan foto maksimal 30 megapiksel.')
            images[side]=ImageOps.pad(ImageOps.exif_transpose(opened).convert('RGB'),
                                     (1024,1024),color=(245,245,245))
    except (UnidentifiedImageError,OSError,ValueError) as error:
        st.error(f'Foto tangan {side} tidak dapat dibaca: {error}')
        st.stop()

columns=st.columns(len(sides))
for column,side in zip(columns,sides):
    with column:
        st.image(images[side],caption=f'Tangan {side}',use_container_width=True)
st.caption('Sisi tangan mengikuti slot foto yang Anda pilih; bukan inferensi sisi otomatis.')
run=st.button('Analisis foto',type='primary',use_container_width=True)
if run:
    st.session_state.pop('line_result',None)
    completed={}
    for side,image in images.items():
        try:
            with st.spinner(f'Memeriksa tangan {side} dan menelusuri garis…'):
                rgb=np.asarray(image)
                marks=detect_palm_landmarks(rgb)
                if marks is None:
                    st.error(f'Input harus berupa foto tangan dengan telapak terbuka. '
                             f'Periksa foto tangan {side}; pastikan jari dan telapak terlihat jelas.')
                    continue
                result=track_main_lines(rgb,marks)
                result['pipeline_version']=PIPELINE_VERSION
                width=float(np.linalg.norm((marks[17]-marks[5])*1023))
                overlay=image.copy()
                drawing=ImageDraw.Draw(overlay)
                for name,item in result['paths'].items():
                    support=item.get('supported_samples')
                    item['measurements']=segment_measurements(item['source_xy'],width,support)
                    item['length_palm_widths']=item['measurements']['segment_length_palm_widths']
                    points=item['source_xy']
                    for i in range(len(points)-1):
                        if support is None or (support[i] and support[i+1]):
                            drawing.line([tuple(points[i]),tuple(points[i+1])],width=4,
                                         fill={'asmara':'#facc15','kepala':'#2563eb','kehidupan':'#ef4444'}[name])
                completed[side]={'overlay':overlay,'report':describe_tracked_paths(side,result['paths']),
                                 'count':len(result['paths']),'evidence':result}
        except (ValueError,RuntimeError,ImportError,AttributeError) as error:
            st.error(f'Analisis tangan {side} belum dapat diselesaikan.')
            with st.expander(f'Detail teknis tangan {side}'):
                st.code(str(error))
    if len(completed)==len(sides):
        # Atomic report: a failed hand never reuses a previous successful result.
        combined='\n\n'.join(completed[side]['report'] for side in sides)
        evidence=json.dumps({side:completed[side]['evidence'] for side in sides},
                            ensure_ascii=False,indent=2,
                            default=lambda item:item.tolist() if isinstance(item,np.ndarray) else item)
        st.session_state['line_result']={'hands':completed,'report':combined,'evidence':evidence}
    elif len(sides)==2:
        st.warning('Laporan gabungan belum dibuat. Perbaiki foto yang ditandai lalu analisis kembali.')

saved=st.session_state.get('line_result')
if saved:
    st.divider()
    overview=summarize_tracked_hands(saved['hands'])
    st.subheader('Ringkasan hasil')
    st.write(overview['summary'])
    metrics=st.columns(3)
    metrics[0].metric('Foto dianalisis',overview['hand_count'])
    metrics[1].metric('Segmen terukur',overview['segment_count'])
    metrics[2].metric('Segmen dengan sela lemah',overview['weak_segment_count'])
    narrative_tab,detail_tab,image_tab=st.tabs(['Narasi siap salin','Detail pengukuran','Jalur pada foto'])
    suffix='_dan_'.join(sides)
    with narrative_tab:
        st.subheader('Uraian hasil')
        st.write(saved['report'])
        st.text_area('Teks siap salin',saved['report'],height=420)
        st.download_button('Unduh uraian TXT',saved['report'],
                           file_name=f'uraian_telapak_{suffix}.txt',mime='text/plain')
    with detail_tab:
        st.dataframe(overview['rows'],hide_index=True,use_container_width=True)
        st.caption('Lebar acuan adalah jarak pangkal telunjuk–kelingking pada masing-masing foto. '
                   'Tidak terukur berarti jalur belum diperoleh, bukan berarti garis tidak ada. '
                   'Perbedaan angka antar foto dapat dipengaruhi posisi dan sudut pengambilan.')
        st.download_button('Unduh bukti JSON',saved['evidence'],
                           file_name=f'bukti_telapak_{suffix}.json',mime='application/json')
    with image_tab:
        columns=st.columns(len(sides))
        for column,side in zip(columns,sides):
            hand=saved['hands'][side]
            with column:
                st.image(hand['overlay'],caption=f'Tangan {side}',use_container_width=True)
                if hand['evidence'].get('rejected_paths'):
                    st.caption('Jalur yang bersaing, tidak konsisten pada beberapa skala, atau terlalu '
                               'banyak berbagi lintasan dikeluarkan dari uraian.')
                if not hand['count']:
                    st.warning(f'Belum ada segmen tangan {side} yang memenuhi pemeriksaan gambar.')
        st.caption('Kuning: zona asmara · Biru: zona kepala · Merah: zona kehidupan. '
                   'Sela dengan sinyal lemah tidak disambungkan pada gambar.')
