"""Describe measured segments without turning zone hypotheses into facts."""
import numpy as np


def summarize_tracked_hands(hands):
    """Summarize availability, never infer anatomy from a missing trace."""
    if not hands or any(side not in ('kiri','kanan') for side in hands):
        raise ValueError('Invalid hand report')
    rows=[]
    descriptions=[]
    count=0
    weak_count=0
    for side in ('kiri','kanan'):
        if side not in hands:
            continue
        paths=hands[side]['evidence']['paths']
        available=[]
        for zone in ('kehidupan','kepala','asmara'):
            item=paths.get(zone)
            row={'Tangan':side.capitalize(),'Zona acuan':zone.capitalize(),
                 'Hasil pelacakan':'Terukur' if item else 'Tidak terukur',
                 'Panjang lintasan (× lebar acuan)':None,
                 'Bagian didukung gambar (× lebar acuan)':None,'Bentuk lintasan':'—'}
            if item:
                length=float(item['length_palm_widths'])
                if not np.isfinite(length) or length<=0:
                    raise ValueError('Invalid segment length')
                row['Panjang lintasan (× lebar acuan)']=round(length,2)
                geometry=item.get('measurements',{})
                supported=geometry.get('supported_length_palm_widths')
                if supported is not None:
                    if not np.isfinite(supported) or not 0<=supported<=length+1e-8:
                        raise ValueError('Invalid supported length')
                    row['Bagian didukung gambar (× lebar acuan)']=round(supported,2)
                row['Bentuk lintasan']=geometry.get('shape','—')
                weak_count+=int(item.get('unsupported_samples',0)>0)
                count+=1
                available.append(zone)
            rows.append(row)
        descriptions.append(f'Tangan {side}: '+
            ('segmen terukur pada zona '+', '.join(available)+'.' if available else
             'belum ada segmen yang memenuhi pemeriksaan gambar.'))
    return {'hand_count':len(hands),'segment_count':count,'weak_segment_count':weak_count,
            'summary':' '.join(descriptions),'rows':rows}


def describe_direction(start, end):
    """Describe net endpoint displacement in palm coordinates, not screen axes."""
    start,end=np.asarray(start,float),np.asarray(end,float)
    if start.shape!=(2,) or end.shape!=(2,) or not np.isfinite([start,end]).all():
        raise ValueError('Invalid palm coordinates')
    du,dv=end-start
    across=('ke sisi kelingking' if du>.08 else 'ke sisi telunjuk' if du<-.08 else '')
    vertical=('ke arah pergelangan' if dv>.08 else 'ke arah pangkal jari' if dv<-.08 else '')
    if across and vertical:
        return f'bergeser {across} sekaligus {vertical}'
    if across:
        return f'melintang {across}'
    if vertical:
        return f'memanjang {vertical}'
    return 'memiliki titik batas yang berdekatan pada koordinat telapak'


def segment_measurements(source_xy, palm_width_px, supported_samples=None):
    points=np.asarray(source_xy,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<3
            or not np.isfinite(points).all() or not np.isfinite(palm_width_px)
            or palm_width_px<=0):
        raise ValueError('Invalid measured path')
    steps=np.linalg.norm(np.diff(points,axis=0),axis=1)
    length=float(steps.sum())
    observed=None
    if supported_samples is not None:
        support=np.asarray(supported_samples)
        if support.shape!=(len(points),) or support.dtype.kind!='b':
            raise ValueError('Support must contain one boolean per path point')
        observed=float(steps[support[:-1]&support[1:]].sum())
    chord=float(np.linalg.norm(points[-1]-points[0]))
    if chord<1e-6 or length<1e-6:
        raise ValueError('Degenerate path')
    # Perpendicular departure from the endpoint chord is interpretable even
    # when a pixel-grid path has small stair-step length inflation.
    direction=(points[-1]-points[0])/chord
    normal=np.array([-direction[1],direction[0]])
    departure=float(np.max(np.abs((points-points[0])@normal)))
    result={'segment_length_palm_widths':length/palm_width_px,
            'endpoint_distance_palm_widths':chord/palm_width_px,
            'departure_palm_widths':departure/palm_width_px,
            'shape':'melengkung' if departure/palm_width_px>.05 else 'relatif lurus',
            'measurement_scope':'traced_segment_only'}
    if observed is not None:
        result.update(supported_length_palm_widths=observed/palm_width_px,
                      weak_signal_span_palm_widths=(length-observed)/palm_width_px)
    return result


def describe_tracked_paths(side, paths):
    if side not in ('kiri','kanan'):
        raise ValueError('Hand side must be kiri or kanan')
    paragraphs=[f'KETERANGAN TELAPAK TANGAN {side.upper()}',
        'Uraian ini menjelaskan segmen yang terlacak pada zona acuan. '
        'Nama zona belum menjadi identifikasi garis yang tervalidasi; panjang '
        'mengacu pada segmen dalam foto, bukan keseluruhan garis.']
    titles={'asmara':'asmara','kepala':'kepala','kehidupan':'kehidupan'}
    found=[]
    lengths=[]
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
        direction=describe_direction(start,end)
        geometry=item.get('measurements',{})
        details=''
        departure=geometry.get('departure_palm_widths')
        chord=geometry.get('endpoint_distance_palm_widths')
        if departure is not None and chord is not None:
            if not np.isfinite([departure,chord]).all() or departure<0 or chord<=0:
                raise ValueError('Invalid segment measurements')
            details=(f' Jarak lurus antara kedua batas segmen sekitar {chord:.2f} kali '
                     'jarak pangkal telunjuk–kelingking; penyimpangan terbesar lintasan '
                     f'dari garis penghubung kedua batas sekitar {departure:.2f} kali jarak tersebut.')
        observed=geometry.get('supported_length_palm_widths')
        if observed is not None:
            weak=geometry.get('weak_signal_span_palm_widths')
            if (weak is None or not np.isfinite([observed,weak]).all()
                    or min(observed,weak)<0 or not np.isclose(observed+weak,length,rtol=1e-5)):
                raise ValueError('Inconsistent supported length evidence')
            if weak>0:
                details+=(f' Dari total lintasan tersebut, bagian dengan sinyal gambar memadai '
                          f'mencakup {observed:.2f} kali jarak pangkal telunjuk–kelingking. '
                          f'Sisanya, sekitar {weak:.2f} kali, melintasi area bersinyal lemah '
                          'dan tidak dihitung sebagai garis yang terlihat jelas.')
        continuity=(' Pada lintasan terdapat sela pendek dengan sinyal gambar lemah; '
                    'hasil ini tidak menetapkan apakah garis tersambung pada sela tersebut.'
                    if item.get('unsupported_samples',0)>0 else '')
        paragraphs.append(f'Zona garis {title}: segmen terlacak dari {place(start)} '
            f'menuju {place(end)}{shape_text}. Panjang segmen sekitar {length:.2f} kali '
            'jarak pangkal telunjuk–kelingking pada foto. Posisi awal dan akhir '
            'merupakan batas pelacakan, bukan kepastian titik awal atau akhir garis utuh. '
            f'Dari batas pertama ke batas kedua, lintasan {direction}.'
            +details+continuity)
        found.append(title)
        lengths.append((length,title))
    if found:
        longest=max(lengths)[0]
        leaders=[title for length,title in lengths if abs(length-longest)<.005]
        comparison=(f' Di antara segmen yang terlacak, panjang terbesar terdapat pada zona '
                    f'{", ".join(leaders)}, sekitar {longest:.2f} kali jarak pangkal '
                    'telunjuk–kelingking.' if len(lengths)>1 else '')
        paragraphs.append('Kesimpulan: segmen yang dapat dideskripsikan tersedia pada zona '
            +', '.join(found)+'. Uraian ini mencakup letak, arah lintasan, dan panjang '
            'segmen.'+comparison+' Ukuran merupakan proyeksi dua dimensi pada foto, '
            'bukan ukuran dalam sentimeter. Jumlah cabang dan penentuan usia tidak '
            'disimpulkan dari hasil ini.')
    else:
        paragraphs.append('Belum tersedia segmen dengan dukungan gambar yang cukup '
                          'untuk diukur. Ambil ulang foto dengan garis telapak lebih jelas.')
    return '\n\n'.join(paragraphs)
