"""Image-supported smooth paths in palm coordinates. Research only.

The named zones are anatomical hypotheses, not trained semantic segmentation.
No age, physical length, or branch count is inferred from these paths.
"""
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw
from modules.experimental_path_quality import reject_shared_tracks


def smooth_path(response, valid, max_step=2, penalty=.12, min_support=.55):
    """Trace left-to-right without filling long gaps or returning blank paths.

    Local response must be normalized to [0,1]. Report support separately from
    any confidence: it measures image signal along the path, not label accuracy.
    """
    score = np.asarray(response,dtype=float)
    valid = np.asarray(valid,dtype=bool)
    if (score.ndim != 2 or valid.shape != score.shape or min(score.shape) < 3
            or not np.isfinite(score).all() or score.min() < 0 or score.max() > 1
            or not isinstance(max_step,int) or max_step < 1 or penalty < 0
            or not 0 < min_support <= 1):
        raise ValueError('Invalid path response or settings')
    columns=np.flatnonzero(valid.any(axis=0))
    if len(columns)<3 or columns[-1]-columns[0]+1 < score.shape[1]*.7:
        return None
    offset=int(columns[0])
    score=score[:,columns[0]:columns[-1]+1]
    valid=valid[:,columns[0]:columns[-1]+1]
    height,width = score.shape
    steps=np.arange(-max_step,max_step+1)
    energy=np.full((height,len(steps)),-np.inf)
    previous=np.full((width,height,len(steps)),-1,dtype=np.int16)
    energy[:,:]=np.where(valid[:,0,None],score[:,0,None],-np.inf)
    for x in range(1,width):
        following=np.full_like(energy,-np.inf)
        for index,delta in enumerate(steps):
            rows = np.arange(max(0,-delta),min(height,height-delta))
            earlier = rows + delta
            candidates=energy[earlier,:]-.2*np.abs(steps[None,:]-delta)
            best=np.argmax(candidates,axis=1)
            value=candidates[np.arange(len(rows)),best]+score[rows,x]-penalty*abs(delta)
            following[rows,index]=np.where(valid[rows,x],value,-np.inf)
            previous[x,rows,index]=best
        energy=following
    y,index=map(int,np.unravel_index(np.argmax(energy),energy.shape))
    if not np.isfinite(energy[y,index]):
        return None
    ys = [y]
    for x in range(width-1,0,-1):
        earlier_index=int(previous[x,y,index])
        y+=int(steps[index])
        index=earlier_index
        ys.append(y)
    ys = np.array(ys[::-1])
    values = score[ys,np.arange(width)]
    supported = values >= .25
    if supported.mean() < min_support or values.mean() < .25:
        return None
    gaps,n = ndimage.label(~supported)
    if n and max(np.bincount(gaps)[1:],default=0) > max(3,int(width*.08)):
        return None
    # Never describe a weak DP extension as a measured endpoint. Internal
    # short gaps remain explicit evidence, not an assertion of continuity.
    first,last=np.flatnonzero(supported)[[0,-1]]
    if last-first+1 < width*.7:
        return None
    selection=slice(first,last+1)
    return {'xy':np.column_stack((np.arange(width)[selection]+offset,ys[selection])).astype(float),
            'signal_support':float(supported[selection].mean()),
            'mean_response':float(values[selection].mean()),
            'supported_samples':supported[selection].tolist(),
            'unsupported_samples':int((~supported[selection]).sum()),
            'trimmed_endpoint_samples':int(first+width-1-last)}


def scale_agreement(paths, max_distance):
    """Compare traces on their shared longitudinal coordinates, not row index.

    Endpoint trimming can give each scale a different number of samples.
    At least 90% of every trace must share the comparison domain.
    """
    if len(paths)!=3 or not np.isfinite(max_distance) or max_distance<=0:
        raise ValueError('Invalid scale agreement inputs')
    arrays=[np.asarray(p,float) for p in paths]
    for p in arrays:
        if (p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or
                not np.isfinite(p).all() or np.any(np.diff(p[:,0])<=0)):
            raise ValueError('Trace coordinates must increase')
    start=max(p[0,0] for p in arrays); end=min(p[-1,0] for p in arrays)
    if end<=start or any((end-start)/(p[-1,0]-p[0,0])<.9 for p in arrays):
        return False
    coordinates=np.linspace(start,end,128)
    base=np.interp(coordinates,arrays[1][:,0],arrays[1][:,1])
    return all(np.percentile(abs(np.interp(coordinates,p[:,0],p[:,1])-base),90)
               <= max_distance for p in arrays)


def canonical_palm(rgb, landmarks, size=256):
    """Sample a palm coordinate grid without losing the source mapping."""
    image = np.asarray(rgb)
    marks = np.asarray(landmarks,float)
    if (image.ndim != 3 or image.shape[2] != 3 or marks.shape != (21,2)
            or not np.isfinite(image).all() or not np.isfinite(marks).all()
            or min(image.shape[:2]) < 32 or size < 64):
        raise ValueError('Invalid image or landmarks')
    h,w = image.shape[:2]
    points = marks*[w-1,h-1]
    palm = points[[0,1,5,9,13,17]]
    if np.any(palm < 0) or np.any(palm > [w-1,h-1]):
        raise ValueError('Palm is clipped')
    origin = points[5]
    basis = np.column_stack((points[17]-origin,points[0]-(points[5]+points[17])/2))
    if abs(np.linalg.det(basis)) < 100:
        raise ValueError('Degenerate or low-resolution palm')
    u = np.linspace(-.25,1.25,size)
    v = np.linspace(-.1,1.1,size)
    uu,vv = np.meshgrid(u,v)
    xy = origin + uu[...,None]*basis[:,0] + vv[...,None]*basis[:,1]
    gray = np.asarray(Image.fromarray(image.astype(np.uint8)).convert('L'),float)
    canonical = ndimage.map_coordinates(gray,[xy[...,1],xy[...,0]],order=1,mode='nearest')
    canvas = Image.new('1',(w,h),0)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in palm],fill=1)
    mask = ndimage.map_coordinates(np.asarray(canvas,float),[xy[...,1],xy[...,0]],order=0,mode='constant')>.5
    mask = ndimage.binary_erosion(mask,iterations=3)
    return canonical,mask,{'origin':origin,'basis':basis,'u':u,'v':v}


def ridge_response(gray, mask, radius=4):
    """Local dark-line response, bounded against flat or very weak images."""
    if np.ptp(gray[mask]) < 6:
        return None
    axis=np.arange(-radius,radius+1)
    footprint=axis[:,None]**2+axis[None,:]**2<=radius**2
    response=ndimage.black_tophat(gray,footprint=footprint)
    high=float(np.percentile(response[mask],98))
    if high < 3:
        return None
    response=np.clip(response/high,0,1)
    response[~mask]=0
    return response


def track_main_lines(rgb, landmarks, size=256):
    gray,mask,mapping=canonical_palm(rgb,landmarks,size)
    if not mask.any():
        return {'paths':{},'status':'invalid_palm_mask'}
    responses=[ridge_response(gray,mask,radius=r) for r in (3,4,5)]
    if any(r is None for r in responses):
        return {'paths':{},'status':'insufficient_signal'}
    u,v=mapping['u'],mapping['v']
    result={}
    # Separate bands remove the old overlapping .38-.43 head/heart zone.
    # These bands remain hypotheses requiring labelled validation.
    for name,(ulo,uhi,vlo,vhi,transpose) in {
            'asmara':(.18,.85,.04,.32,False),
            'kepala':(.12,.85,.34,.64,False),
            'kehidupan':(-.12,.42,.26,.88,True)}.items():
        xs=np.flatnonzero((u>=ulo)&(u<=uhi)); ys=np.flatnonzero((v>=vlo)&(v<=vhi))
        paths=[]
        for response in responses:
            patch=response[np.ix_(ys,xs)]
            valid=mask[np.ix_(ys,xs)]
            if transpose:
                patch,valid=patch.T,valid.T
            found=smooth_path(patch,valid)
            if found is None:
                break
            xy=found['xy'][:,::-1] if transpose else found['xy']
            xy=xy+[xs[0],ys[0]]
            paths.append((xy,found))
        if len(paths)!=3:
            continue
        base,stats=paths[1]
        ordered=[p[0][:,::-1] if transpose else p[0] for p in paths]
        if not scale_agreement(ordered,size*.025):
            continue
        uv=np.column_stack((np.interp(base[:,0],np.arange(size),u),
                            np.interp(base[:,1],np.arange(size),v)))
        source=mapping['origin']+uv@mapping['basis'].T
        length=float(np.linalg.norm(np.diff(source,axis=0),axis=1).sum())
        width=float(np.linalg.norm(mapping['basis'][:,0]))
        result[name]={'source_xy':source,'length_palm_widths':length/width,
                      'position_palm':uv.mean(axis=0).tolist(),
                      'start_palm':uv[0].tolist(),'end_palm':uv[-1].tolist(),
                      'signal_support':stats['signal_support'],'mean_response':stats['mean_response'],
                      'supported_samples':stats['supported_samples'],
                      'unsupported_samples':stats['unsupported_samples'],
                      'trimmed_endpoint_samples':stats['trimmed_endpoint_samples']}
    width=float(np.linalg.norm(mapping['basis'][:,0]))
    result,rejected=reject_shared_tracks(result,width)
    return {'paths':result,'rejected_paths':rejected,
            'status':'candidates_found' if result else 'no_stable_paths'}
