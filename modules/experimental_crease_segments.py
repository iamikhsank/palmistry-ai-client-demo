"""Image-derived crease fragments; no semantic line or branch assignment."""
import numpy as np
from scipy import ndimage
from PIL import ImageDraw
from modules.experimental_line_tracker import canonical_palm, ridge_response


def thin(mask):
    """Zhang-Suen thinning, preserving foreground connectivity."""
    a=np.pad(np.asarray(mask,bool),1)
    for _ in range(256):
        changed=False
        for step in (0,1):
            p=[a[:-2,1:-1],a[:-2,2:],a[1:-1,2:],a[2:,2:],
               a[2:,1:-1],a[2:,:-2],a[1:-1,:-2],a[:-2,:-2]]
            count=sum(x.astype(np.uint8) for x in p)
            transitions=sum((~p[i]&p[(i+1)%8]).astype(np.uint8) for i in range(8))
            gate=((p[0]&p[2]&p[4])|(p[2]&p[4]&p[6])) if step==0 else ((p[0]&p[2]&p[6])|(p[0]&p[4]&p[6]))
            remove=a[1:-1,1:-1]&(count>=2)&(count<=6)&(transitions==1)&~gate
            if remove.any():
                a[1:-1,1:-1][remove]=False
                changed=True
        if not changed:
            break
    return a[1:-1,1:-1]


def skeleton_paths(skeleton):
    """Split at junctions; never invent a continuation through an intersection."""
    pixels=set(map(tuple,np.argwhere(skeleton)))
    def neighbors(p):
        y,x=p
        return sorted(q for dy,dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
                      if (q:=(y+dy,x+dx)) in pixels)
    adjacency={p:neighbors(p) for p in pixels}
    visited=set(); paths=[]
    starts=sorted(p for p in pixels if len(adjacency[p])!=2)+sorted(pixels)
    for start in starts:
        for nxt in adjacency[start]:
            edge=tuple(sorted((start,nxt)))
            if edge in visited:continue
            path=[start,nxt];visited.add(edge)
            while len(adjacency[path[-1]])==2:
                options=[p for p in adjacency[path[-1]] if p!=path[-2]]
                candidate=options[0]
                edge=tuple(sorted((path[-1],candidate)))
                if edge in visited:break
                visited.add(edge);path.append(candidate)
            if len(path)>=3:paths.append(np.asarray(path,float)[:,::-1])
    return paths


def trace_crease_segments(rgb,landmarks,size=256,max_segments=40):
    gray,mask,mapping=canonical_palm(rgb,landmarks,size)
    if not mask.any():return []
    clean=ndimage.gaussian_filter(gray,.7)
    responses=[ridge_response(clean,mask,radius=r) for r in (3,4,5)]
    if any(r is None for r in responses):return []
    # Require a local dark response at all scales; do not close gaps.
    response=np.minimum.reduce(responses)
    interior=ndimage.binary_erosion(mask,iterations=3)
    binary=(response>=.4)&interior
    skeleton=thin(binary)
    width=float(np.linalg.norm(mapping['basis'][:,0]))
    segments=[]
    for xy in skeleton_paths(skeleton):
        uv=np.column_stack((np.interp(xy[:,0],np.arange(size),mapping['u']),
                            np.interp(xy[:,1],np.arange(size),mapping['v'])))
        source=mapping['origin']+uv@mapping['basis'].T
        length=float(np.linalg.norm(np.diff(source,axis=0),axis=1).sum())/width
        if length<.12:continue
        center=uv.mean(axis=0)
        region=('atas' if center[1]<.34 else 'tengah' if center[1]<.67 else 'bawah')
        region+=' telapak, '+('sisi telunjuk' if center[0]<.34 else 'bagian tengah' if center[0]<.67 else 'sisi kelingking')
        delta=uv[-1]-uv[0]
        angle=float(np.degrees(np.arctan2(abs(delta[1]),abs(delta[0]))))
        direction='melintang' if angle<30 else 'memanjang' if angle>60 else 'miring'
        segments.append({'source_xy':source,'length_palm_widths':round(length,3),
                         'position_palm':center.tolist(),'region':region,'direction':direction})
    segments.sort(key=lambda s:(-s['length_palm_widths'],*s['position_palm']))
    for i,item in enumerate(segments[:max_segments],1):item['id']=f'S{i:02d}'
    return segments[:max_segments]


def draw_crease_segments(image,segments):
    out=image.convert('RGB').copy();draw=ImageDraw.Draw(out)
    for segment in segments:
        xy=np.asarray(segment['source_xy'],float)
        draw.line([tuple(p) for p in xy],fill='#06b6d4',width=2)
    return out


def describe_crease_segments(segments):
    if not segments:return ''
    lines=['DETAIL SEGMEN TAMBAHAN',
           f'Terdapat {len(segments)} segmen struktur gelap tambahan yang terlacak pada area telapak. '
           'Segmen ini dapat mencakup bagian garis utama maupun lipatan halus; '
           'identitas garis dan hubungan cabangnya tidak ditentukan dari peta ini.']
    for item in segments:
        lines.append(f"{item['id']}: posisi {item['region']}, arah {item['direction']}, "
                     f"panjang segmen {item['length_palm_widths']:.2f} kali lebar acuan telapak.")
    return '\n\n'.join(lines)
