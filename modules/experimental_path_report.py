"""Describe measured segments without turning zone hypotheses into facts."""
import numpy as np


def segment_measurements(source_xy, palm_width_px):
    points=np.asarray(source_xy,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<3
            or not np.isfinite(points).all() or not np.isfinite(palm_width_px)
            or palm_width_px<=0):
        raise ValueError('Invalid measured path')
    steps=np.linalg.norm(np.diff(points,axis=0),axis=1)
    length=float(steps.sum())
    chord=float(np.linalg.norm(points[-1]-points[0]))
    if chord<1e-6 or length<1e-6:
        raise ValueError('Degenerate path')
    # Perpendicular departure from the endpoint chord is interpretable even
    # when a pixel-grid path has small stair-step length inflation.
    direction=(points[-1]-points[0])/chord
    normal=np.array([-direction[1],direction[0]])
    departure=float(np.max(np.abs((points-points[0])@normal)))
    return {'segment_length_palm_widths':length/palm_width_px,
            'endpoint_distance_palm_widths':chord/palm_width_px,
            'departure_palm_widths':departure/palm_width_px,
            'shape':'melengkung' if departure/palm_width_px>.05 else 'relatif lurus',
            'measurement_scope':'traced_segment_only'}


def describe_tracked_paths(side, paths):
    if side not in ('kiri','kanan'):
        raise ValueError('Hand side must be kiri or kanan')
    paragraphs=[f'KETERANGAN TELAPAK TANGAN {side.upper()}',
        'Uraian ini menjelaskan segmen yang terlacak pada zona acuan. '
        'Nama zona belum menjadi identifikasi garis yang tervalidasi; panjang '
        'mengacu pada segmen dalam foto, bukan keseluruhan garis.']
    titles={'asmara':'asmara','kepala':'kepala','kehidupan':'kehidupan'}
    found=[]
    for key,title in titles.items():
        if key not in paths:
            continue
        item=paths[key]
        length=float(item['length_palm_widths'])
        start=np.asarray(item['start_palm'],float)
        end=np.asarray(item['end_palm'],float)
        if (start.shape!=(2,) or end.shape!=(2,) or
                not np.isfinite(np.r_[start,end,length]).all() or length<=0):
            raise ValueError('Invalid path evidence')
        def place(point):
            u,v=point
            level='atas' if v<.33 else 'tengah' if v<.67 else 'bawah'
            across='sisi telunjuk' if u<.33 else 'pusat telapak' if u<.67 else 'sisi kelingking'
            return f'bagian {level}, dekat {across}'
        shape=item.get('measurements',{}).get('shape')
        shape_text=f' dengan lintasan {shape}' if shape in ('melengkung','relatif lurus') else ''
        continuity=(' Pada lintasan terdapat sela pendek dengan sinyal gambar lemah; '
                    'hasil ini tidak menetapkan apakah garis tersambung pada sela tersebut.'
                    if item.get('unsupported_samples',0)>0 else '')
        paragraphs.append(f'Zona garis {title}: segmen terlacak dari {place(start)} '
            f'menuju {place(end)}{shape_text}. Panjang segmen sekitar {length:.2f} kali '
            'jarak pangkal telunjuk–kelingking pada foto. Posisi awal dan akhir '
            'merupakan batas pelacakan, bukan kepastian titik awal atau akhir garis utuh.'
            +continuity)
        found.append(title)
    if found:
        paragraphs.append('Kesimpulan: segmen yang dapat dideskripsikan tersedia pada zona '
            +', '.join(found)+'. Uraian ini mencakup letak, arah lintasan, dan panjang '
            'segmen. Jumlah cabang dan penentuan usia tidak disimpulkan dari hasil ini.')
    else:
        paragraphs.append('Belum tersedia segmen dengan dukungan gambar yang cukup '
                          'untuk diukur. Ambil ulang foto dengan garis telapak lebih jelas.')
    return '\n\n'.join(paragraphs)
