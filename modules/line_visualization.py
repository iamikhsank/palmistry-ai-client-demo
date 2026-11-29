"""Photo-derived monochrome views for display only, not new line predictions."""
import numpy as np
from scipy import ndimage
from PIL import Image,ImageDraw


def enhance_line_views(image,palm_mask=None,strength=.65):
    if not np.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('Visualization strength must be between zero and one')
    gray=np.asarray(image.convert('L'),dtype=np.float32)
    mask=np.ones(gray.shape,bool) if palm_mask is None else np.asarray(palm_mask,bool)
    if mask.shape!=gray.shape:
        raise ValueError('Visualization mask must match the source image')
    # Suppress single-pixel noise and reduce slow illumination changes. All
    # views stay on the original pixel grid so overlays/crops remain aligned.
    clean=ndimage.median_filter(gray,size=3)
    background=ndimage.gaussian_filter(clean,sigma=max(2,min(gray.shape)/64))
    contrast=clean+2*strength*(clean-background)
    values=contrast[mask]
    if values.size and np.ptp(values)>1:
        lo,hi=np.percentile(values,[1,99])
        if hi-lo>1:
            contrast=np.clip((contrast-lo)*255/(hi-lo),0,255)
    contrast=(1-strength)*gray+strength*contrast
    contrast[~mask]=gray[~mask]
    mono=Image.fromarray(np.clip(contrast,0,255).astype(np.uint8),'L')
    response=np.zeros_like(gray)
    for radius in (3,5):
        axis=np.arange(-radius,radius+1)
        disk=axis[:,None]**2+axis[None,:]**2<=radius**2
        response=np.maximum(response,ndimage.black_tophat(clean,footprint=disk))
    response[~mask]=0
    scale=float(np.percentile(response[mask],99)) if mask.any() else 0.
    ridge=(np.clip(response/scale,0,1)**(1.6-.9*strength))*255 if scale>=2 else np.zeros_like(response)
    return {'monochrome':mono,'ridge':Image.fromarray(ridge.astype(np.uint8),'L')}


def palm_bounds(mask):
    mask=np.asarray(mask,bool)
    if mask.ndim!=2 or not mask.any():
        raise ValueError('A nonempty palm mask is required')
    y,x=np.nonzero(mask)
    return [[int(x.min()),int(y.min())],[int(x.max()),int(y.max())]]


def draw_supported_paths(image,paths):
    overlay=image.convert('RGB').copy()
    draw=ImageDraw.Draw(overlay)
    colors={'asmara':'#facc15','kepala':'#2563eb','kehidupan':'#ef4444'}
    for zone,item in paths.items():
        points=np.asarray(item['source_xy'],float)
        support=item.get('supported_samples')
        if (zone not in colors or points.ndim!=2 or points.shape[1]!=2
                or len(points)<2 or not np.isfinite(points).all()):
            raise ValueError('Invalid visualization path')
        if support is not None and (np.asarray(support).shape!=(len(points),)
                                    or np.asarray(support).dtype.kind!='b'):
            raise ValueError('Invalid visualization support')
        for i in range(len(points)-1):
            if support is None or (support[i] and support[i+1]):
                draw.line([tuple(points[i]),tuple(points[i+1])],fill=colors[zone],width=4)
    return overlay

