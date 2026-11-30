"""Palm-focused coordinates; preserves source pixels for auditable overlays.

Landmarks are detected on the full hand before cropping. This transform does
not detect or validate the identity of any palm line.
"""
import numpy as np
from PIL import Image


def prepare_palm_roi(rgb, landmarks, size=512, padding=.12):
    image = np.asarray(rgb)
    points = np.asarray(landmarks, dtype=float)
    if (image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32
            or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255):
        raise ValueError('Expected finite RGB pixels in [0,255]')
    if points.shape != (21,2) or not np.isfinite(points).all():
        raise ValueError('Expected 21 normalized landmarks')
    if not isinstance(size, int) or size < 64 or not 0 <= padding <= .5:
        raise ValueError('Invalid crop settings')
    height, width = image.shape[:2]
    pixels = points * [width-1, height-1]
    palm = pixels[[0,1,5,9,13,17]]
    if np.any(palm < 0) or np.any(palm > [width-1,height-1]):
        raise ValueError('Palm extends beyond source image')
    span = np.ptp(palm, axis=0)
    if min(span) < 16:
        raise ValueError('Palm has insufficient source resolution')
    center = (palm.min(axis=0) + palm.max(axis=0)) / 2
    side = int(np.ceil(max(span) * (1 + 2 * padding))) + 2
    left, top = np.floor(center - side/2).astype(int)
    bounds = (int(left), int(top), int(left+side), int(top+side))
    # PIL pads out-of-frame space; the palm polygon itself is fully in frame.
    roi = Image.fromarray(image.astype(np.uint8)).crop(bounds).resize(
        (size,size), Image.Resampling.LANCZOS)
    scale = size / side
    transformed = ((pixels - [left,top] + .5) * scale - .5) / (size-1)
    transform = {'left':int(left), 'top':int(top), 'side':side,
                 'size':size, 'source_shape':[height,width]}
    return np.asarray(roi), transformed, transform


def restore_source_points(xy, transform, path_size=None):
    """Map coordinates from a tracing grid back to original source pixels."""
    xy = np.asarray(xy, dtype=float)
    size = transform['size'] if path_size is None else path_size
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or size < 2:
        raise ValueError('Expected finite path coordinates')
    roi_pixels = xy * (transform['size']-1) / (size-1)
    return ((roi_pixels + .5) * transform['side'] / transform['size'] - .5
            + [transform['left'],transform['top']])


def analyze_palm_roi(rgb, landmarks, size=512, trace_size=256):
    """Run existing stability checks on a palm-focused, masked ridge response."""
    from modules.line_geometry import palm_mask_from_landmarks
    from modules.experimental_ridge import enhance_ridge
    from modules.experimental_narrative import stable_zones
    roi, points, transform = prepare_palm_roi(rgb, landmarks, size=size)
    full_mask = palm_mask_from_landmarks(points, size=size)
    ridge = enhance_ridge(roi, mask=full_mask, radius=max(2,round(size*.012)))
    if ridge is None:
        return {'status':'insufficient_signal', 'paths':[], 'zones':{},
                'transform':transform, 'ridge':None}
    mask = palm_mask_from_landmarks(points, size=trace_size)
    paths, zones = stable_zones(ridge, points, mask, size=trace_size)
    for path in paths:
        path['source_xy'] = restore_source_points(path['xy'],transform,path_size=trace_size)
    return {'status':'candidates_found' if zones else 'no_stable_paths',
            'paths':paths, 'zones':zones, 'transform':transform, 'ridge':ridge}
