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
from modules.report_images import image_markup,path_crop
from modules.line_visualization import enhance_line_views,draw_supported_paths,palm_bounds
from modules.line_geometry import palm_mask_from_landmarks
from modules.experimental_crease_segments import trace_crease_segments,draw_crease_segments,describe_crease_segments

PIPELINE_VERSION='segment-evidence-v10'
st.set_page_config(page_title='Analisis Segmen Telapak',page_icon='✋',layout='wide')
st.markdown('''<style>
.stApp {background:#f5f7fb;color:#14263b}
.block-container {max-width:1120px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3 {letter-spacing:-.025em}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:20px}
div[data-testid="stMetric"] {background:white;border:1px solid #dce5ed;border-radius:16px;padding:16px}
div[data-testid="stFileUploader"] {border-radius:14px}
button[kind="primary"] {background:#087f8c;border:0;border-radius:12px;min-height:48px}
.palm-banner {background:linear-gradient(120deg,#102f4c,#087f8c);padding:24px 28px;border-radius:22px;color:white;margin-bottom:22px}
.palm-banner p {margin:4px 0 0;color:#d8f5f1}
@media(max-width:640px) {.block-container{padding:1rem}.palm-banner{padding:20px}h1{font-size:2rem}}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="palm-banner"><strong>PALM VISUAL LAB</strong>'
            '<p>Foto telapak → telusuri garis → baca uraian hasil</p></div>',unsafe_allow_html=True)
st.title('Analisis Segmen Telapak')
st.caption(f'Versi analisis: {PIPELINE_VERSION}')
with st.expander('Tentang pengukuran'):
    st.info('Versi eksperimen. Nama zona belum menjadi identifikasi garis yang tervalidasi. '
            'Pengukuran berlaku untuk segmen terlacak pada foto.')

with st.container(border=True):
    st.subheader('1. Masukkan foto')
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
images={}
originals={}
for side,raw in raws.items():
    if len(raw)>15*1024*1024:
        st.error(f'Ukuran foto tangan {side} maksimal 15 MB.')
        st.stop()
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width*opened.height>30_000_000:
                raise ValueError('Gunakan foto maksimal 30 megapiksel.')
            originals[side]=ImageOps.exif_transpose(opened).convert('RGB')
            images[side]=ImageOps.pad(originals[side],(1024,1024),color=(245,245,245))
    except (UnidentifiedImageError,OSError,ValueError) as error:
        st.error(f'Foto tangan {side} tidak dapat dibaca: {error}')
        st.stop()

st.subheader('Pratinjau foto yang dipilih')
columns=st.columns(len(originals))
for column,side in zip(columns,originals):
    with column:
        st.markdown(image_markup(originals[side],f'Foto asli · Tangan {side}'),unsafe_allow_html=True)
st.caption('Sisi tangan mengikuti slot foto yang Anda pilih; bukan inferensi sisi otomatis.')
if len(raws)!=len(sides):
    missing=', '.join(side for side in sides if side not in raws)
    st.warning(f'Lengkapi foto tangan {missing} untuk menghasilkan laporan dua tangan.')
    st.stop()
if len(sides)==2 and raws['kiri']==raws['kanan']:
    st.error('Gunakan foto berbeda untuk tangan kiri dan kanan.')
    st.stop()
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
                segments=trace_crease_segments(rgb,marks)
                result['crease_segments']=segments
                width=float(np.linalg.norm((marks[17]-marks[5])*1023))
                for name,item in result['paths'].items():
                    support=item.get('supported_samples')
                    item['measurements']=segment_measurements(item['source_xy'],width,support)
                    item['length_palm_widths']=item['measurements']['segment_length_palm_widths']
                mask=palm_mask_from_landmarks(marks,size=1024)
                views=enhance_line_views(image,mask,strength=.65)
                overlay=draw_supported_paths(image,result['paths'])
                views['monochrome_overlay']=draw_supported_paths(views['monochrome'],result['paths'])
                completed[side]={'overlay':overlay,'report':describe_tracked_paths(side,result['paths'])+('\n\n'+describe_crease_segments(segments) if segments else ''),
                                 'count':len(result['paths']),'evidence':result,'views':views,
                                 'segments':segments,
                                 'palm_mask':mask,'palm_bounds':palm_bounds(mask),'visual_strength':65}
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
    st.subheader('2. Hasil analisis visual')
    for side in sides:
        hand=saved['hands'][side]
        with st.container(border=True):
            st.markdown(f'**Tangan {side}**')
            view=st.radio(f'Tampilan gambar · tangan {side}',
                ['Hitam-putih + penanda','Hitam-putih','Foto + penanda','Peta garis'],
                horizontal=True,key=f'visualization_{side}')
            controls=st.columns(2)
            with controls[0]:
                strength=st.slider(f'Intensitas penegasan · tangan {side}',25,100,65,5,
                                   key=f'contrast_{side}',help='Naikkan untuk mempertegas tekstur; turunkan jika terlalu keras.')
            with controls[1]:
                focus=st.checkbox(f'Fokus area telapak · tangan {side}',value=True,key=f'focus_{side}')
            if strength!=hand['visual_strength']:
                hand['views']=enhance_line_views(images[side],hand['palm_mask'],strength=strength/100)
                hand['views']['monochrome_overlay']=draw_supported_paths(hand['views']['monochrome'],hand['evidence']['paths'])
                hand['visual_strength']=strength
            visual={'Hitam-putih + penanda':hand['views']['monochrome_overlay'],
                    'Hitam-putih':hand['views']['monochrome'],
                    'Foto + penanda':hand['overlay'],
                    'Peta garis':hand['views']['ridge']}[view]
            show_segments=st.checkbox(f'Tampilkan segmen garis lainnya · tangan {side}',value=True,key=f'segments_{side}')
            if show_segments and view in ('Hitam-putih + penanda','Foto + penanda'):
                background=hand['views']['monochrome'] if view=='Hitam-putih + penanda' else images[side]
                visual=draw_supported_paths(draw_crease_segments(background,hand['segments']),hand['evidence']['paths'])
            source=path_crop(images[side],hand['palm_bounds']) if focus else originals[side]
            displayed=path_crop(visual,hand['palm_bounds']) if focus else visual
            before,after=st.columns(2)
            with before:
                st.markdown(image_markup(source,f'Foto asli · Tangan {side}'),unsafe_allow_html=True)
            with after:
                st.markdown(image_markup(displayed,f'Jalur analisis · Tangan {side}'),unsafe_allow_html=True)
            st.caption('Hitam-putih memperjelas kontras foto. Peta garis menonjolkan struktur gelap '
                       'di area telapak; tekstur dan bayangan juga dapat ikut terlihat. '
                       'Penanda berwarna tetap mengikuti hasil pelacak yang sama.')
            st.caption('Fokus telapak memperbesar area yang sama pada kedua gambar. '
                       'Intensitas dan pembesaran hanya mengubah tampilan, bukan pengukuran atau narasi.')
            st.caption(f"Sian: {len(hand['segments'])} segmen tambahan terlacak (maksimal 40 segmen terpanjang). Warna sian tidak menentukan nama garis atau hubungan cabang.")
            if hand['segments']:
                with st.expander(f"Rincian {len(hand['segments'])} segmen tambahan · tangan {side}"):
                    st.dataframe([{'Segmen':s['id'],'Posisi':s['region'],'Arah':s['direction'],
                                   'Panjang / lebar telapak':s['length_palm_widths']} for s in hand['segments']],
                                 hide_index=True,width='stretch')
            if hand['evidence'].get('rejected_paths'):
                st.caption('Jalur yang ambigu, tidak stabil, atau bertumpuk tidak diberi nama garis utama. Detail visual lain ditampilkan sebagai segmen sian.')
            if not hand['count']:
                st.warning(f'Belum ada segmen tangan {side} yang memenuhi pemeriksaan gambar. '
                           'Foto tetap ditampilkan; garis berwarna hanya muncul jika jalur ditemukan.')
            png=io.BytesIO();displayed.save(png,format='PNG')
            st.download_button(f'Unduh gambar analisis tangan {side}',png.getvalue(),
                               file_name=f'analisis_telapak_{side}_{strength}_{"fokus" if focus else "penuh"}_{"detail" if show_segments else "utama"}_{view.lower().replace(" + ","_").replace("-","").replace(" ","_")}.png',mime='image/png')
    st.caption('Kuning: zona asmara · Biru: zona kepala · Merah: zona kehidupan. '
               'Sela dengan sinyal lemah tidak disambungkan pada gambar.')
    st.subheader('3. Ringkasan dan uraian')
    st.write(overview['summary'])
    metrics=st.columns(3)
    metrics[0].metric('Foto dianalisis',overview['hand_count'])
    metrics[1].metric('Segmen terukur',overview['segment_count'])
    metrics[2].metric('Segmen dengan sela lemah',overview['weak_segment_count'])
    narrative_tab,detail_tab,image_tab=st.tabs(['Narasi siap salin','Detail pengukuran','Pembesaran garis'])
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
        for side in sides:
            hand=saved['hands'][side]
            st.markdown(f'**Pembesaran tangan {side}**')
            paths=hand['evidence']['paths']
            if not paths:
                st.info('Belum tersedia jalur untuk diperbesar pada foto ini.')
            for name,item in paths.items():
                source,marked=st.columns(2)
                with source:
                    st.markdown(image_markup(path_crop(hand['views']['monochrome'],item['source_xy']),
                                f'Zona {name} · foto tanpa penanda',360),unsafe_allow_html=True)
                with marked:
                    st.markdown(image_markup(path_crop(hand['views']['monochrome_overlay'],item['source_xy']),
                                f'Zona {name} · jalur terlacak',360),unsafe_allow_html=True)



