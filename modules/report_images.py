"""Self-contained photo rendering; no Streamlit media-file URL is required."""
import base64
import html
import io
import numpy as np


def image_markup(image,caption,max_height=520):
    if not isinstance(max_height,int) or not 100<=max_height<=1200:
        raise ValueError('Invalid display height')
    preview=image.convert('RGB').copy()
    preview.thumbnail((1400,1400))
    content=io.BytesIO()
    preview.save(content,format='JPEG',quality=92)
    uri='data:image/jpeg;base64,'+base64.b64encode(content.getvalue()).decode('ascii')
    label=html.escape(str(caption),quote=True)
    return (f'<figure class="palm-photo" style="margin:0 0 16px;background:#f1f5f9;'
            f'border:1px solid #dce5ed;border-radius:18px;overflow:hidden">'
            f'<img src="{uri}" alt="{label}" style="display:block;width:100%;'
            f'height:auto;max-height:{max_height}px;object-fit:contain"/>'
            f'<figcaption style="padding:12px 16px;color:#334155;font-size:14px">'
            f'{label}</figcaption></figure>')


def path_crop(image,points,padding=40):
    xy=np.asarray(points,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all() or padding<0:
        raise ValueError('Invalid crop path')
    lo=np.floor(xy.min(axis=0)-padding).astype(int)
    hi=np.ceil(xy.max(axis=0)+padding+1).astype(int)
    box=(max(0,int(lo[0])),max(0,int(lo[1])),
         min(image.width,int(hi[0])),min(image.height,int(hi[1])))
    if box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Crop outside photo')
    return image.crop(box)
