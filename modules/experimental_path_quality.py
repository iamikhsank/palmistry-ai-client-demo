"""Detect shared tracks; intersections alone do not establish a branch."""
import numpy as np
from scipy.spatial import cKDTree


def reject_unreliable_tracks(paths, palm_width_px):
    """Check overlaps before dropping ambiguous candidates.

    An ambiguous label must not hide a collision that would otherwise reject
    another label. Removing one candidate cannot establish the other's identity.
    """
    kept,rejected=reject_shared_tracks(paths,palm_width_px)
    for name,item in paths.items():
        if item.get('ambiguity_check',{}).get('ambiguous',False):
            kept.pop(name,None)
            rejected.setdefault(name,'competing_similarly_strong_track')
    return kept,rejected


def reject_shared_tracks(paths, palm_width_px, tolerance=.025, max_shared=.18):
    if not np.isfinite(palm_width_px) or palm_width_px<=0:
        raise ValueError('Invalid palm width')
    if not 0<tolerance<1 or not 0<max_shared<1:
        raise ValueError('Invalid overlap settings')
    prepared={}
    for name,item in paths.items():
        xy=np.asarray(item['source_xy'],float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all():
            raise ValueError('Invalid source path')
        # Uniform arc-length sampling avoids density bias near steep sections.
        distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if distance[-1]<=0:
            raise ValueError('Degenerate source path')
        samples=np.linspace(0,distance[-1],128)
        prepared[name]=np.column_stack([np.interp(samples,distance,xy[:,axis]) for axis in (0,1)])
    rejected={}
    names=list(prepared)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            pa,pb=prepared[a],prepared[b]
            fraction_a=float(np.mean(cKDTree(pb).query(pa)[0] <= tolerance*palm_width_px))
            fraction_b=float(np.mean(cKDTree(pa).query(pb)[0] <= tolerance*palm_width_px))
            if max(fraction_a,fraction_b)>max_shared:
                # No validated semantic score exists to choose the right label.
                rejected[a]=f'shared_track_with_{b}'
                rejected[b]=f'shared_track_with_{a}'
    return {name:item for name,item in paths.items() if name not in rejected},rejected
