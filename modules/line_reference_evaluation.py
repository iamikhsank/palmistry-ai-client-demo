"""Geometry evaluation against independently reviewed or provisional references.

Provisional AI traces are useful for debugging but excluded by default. They
must never be promoted to verified truth by model agreement or this evaluator.
"""
import numpy as np


def polyline(points):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('Expected a finite polyline')
    keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-9]
    points=points[keep]
    if len(points)<2:
        raise ValueError('Degenerate polyline')
    return points


def sample_path(points,count=256):
    points=polyline(points)
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    samples=np.linspace(0,distance[-1],count)
    return np.column_stack([np.interp(samples,distance,points[:,axis]) for axis in (0,1)])


def point_distances(points,line):
    """Exact point-to-segment distances, avoiding reference vertex density bias."""
    line=polyline(line)
    a=line[:-1];delta=np.diff(line,axis=0)
    offsets=points[:,None,:]-a[None,:,:]
    t=np.clip(np.sum(offsets*delta,axis=2)/np.sum(delta*delta,axis=1),0,1)
    return np.linalg.norm(offsets-t[...,None]*delta,axis=2).min(axis=1)


def compare_paths(prediction,reference,palm_width_px,tolerance=.03):
    if not np.isfinite(palm_width_px) or palm_width_px<=0 or not 0<tolerance<1:
        raise ValueError('Invalid evaluation units')
    pred,ref=polyline(prediction),polyline(reference)
    forward=point_distances(sample_path(pred),ref)/palm_width_px
    backward=point_distances(sample_path(ref),pred)/palm_width_px
    distances=np.r_[forward,backward]
    endpoints=min(np.linalg.norm(pred[[0,-1]]-ref[[0,-1]],axis=1).mean(),
                  np.linalg.norm(pred[[0,-1]]-ref[[-1,0]],axis=1).mean())/palm_width_px
    length=lambda p:float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
    return {'mean_distance_palm_widths':float(distances.mean()),
            'p95_distance_palm_widths':float(np.percentile(distances,95)),
            'predicted_span_within_tolerance':float(np.mean(forward<=tolerance+1e-12)),
            'reference_span_covered':float(np.mean(backward<=tolerance+1e-12)),
            'endpoint_error_palm_widths':float(endpoints),
            'predicted_to_reference_length_ratio':length(pred)/length(ref),
            'tolerance_palm_widths':tolerance}


def evaluate_references(references,predictions,include_provisional=False,tolerance=.03):
    """references: image entries with source hash, width, provenance and lines.

    predictions are keyed by filename and must carry the same source hash.
    Unannotated zones are unknown, not negatives. Excluded references remain
    explicit in the output; no overall accuracy number is manufactured.
    """
    rows=[]
    seen=set()
    for image in references:
        name=image['file']
        if name in seen:
            raise ValueError('Duplicate reference image')
        seen.add(name)
        prediction=predictions.get(name)
        if prediction is not None and prediction.get('sha256')!=image['sha256']:
            raise ValueError('Source hash mismatch')
        if prediction is not None and (not image.get('coordinate_space') or
                prediction.get('coordinate_space')!=image['coordinate_space']):
            raise ValueError('Coordinate space mismatch or missing provenance')
        for zone,reference in image['lines'].items():
            if zone not in ('asmara','kepala','kehidupan'):
                raise ValueError('Unknown reference zone')
            status=reference['status']
            row={'file':name,'zone':zone,'reference_status':status}
            if status=='verified':
                if not reference.get('reviewer') or not reference.get('reviewed_at'):
                    raise ValueError('Verified reference requires review provenance')
                scope='reviewed_reference'
            elif status=='provisional_ai' and include_provisional:
                scope='provisional_debug_only'
            elif status in ('provisional_ai','unassessable'):
                row['status']='excluded';rows.append(row);continue
            else:
                raise ValueError('Unknown reference status')
            row['evaluation_scope']=scope
            if prediction is None or 'error' in prediction:
                row['status']='prediction_unavailable'
            else:
                path=prediction.get('paths',{}).get(zone)
                if path is None:
                    row['status']='not_traced'
                else:
                    row['status']='compared'
                    row['metrics']=compare_paths(path['source_xy'],reference['xy'],
                        image['palm_width_px'],tolerance)
            rows.append(row)
    return {'rows':rows,'compared':sum(r['status']=='compared' for r in rows),
            'excluded':sum(r['status']=='excluded' for r in rows),
            'reviewed_comparisons':sum(r.get('evaluation_scope')=='reviewed_reference'
                                      and r['status']=='compared' for r in rows),
            'accuracy':'Not computed. Geometry agreement alone does not establish semantic accuracy.'}


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references',required=True)
    parser.add_argument('--predictions',required=True,help='results.json from benchmark_line_tracker.py')
    parser.add_argument('--output',required=True)
    parser.add_argument('--include-provisional',action='store_true',help='Debug only, never verified accuracy')
    args=parser.parse_args()
    payload=json.loads(Path(args.references).read_text())
    references=payload['references']
    predictions=json.loads(Path(args.predictions).read_text())
    if len({r['file'] for r in predictions})!=len(predictions):
        raise ValueError('Duplicate prediction image')
    result=evaluate_references(references,{r['file']:r for r in predictions},args.include_provisional)
    target=Path(args.output)
    with target.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
