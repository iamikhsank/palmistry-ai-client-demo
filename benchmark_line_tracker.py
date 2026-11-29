"""Evaluate coverage on a fixed image slice; this does not measure accuracy."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from modules.line_geometry import detect_palm_landmarks
from modules.experimental_line_tracker import track_main_lines
from modules.experimental_path_report import segment_measurements,describe_tracked_paths


def run(source,output,offset=12,limit=24):
    files=sorted(p for p in Path(source).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    files=files[offset:offset+limit]
    if not files:
        raise ValueError('No photos in selected slice')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for p in files:
        row={'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
             'coordinate_space':'EXIF-transposed RGB padded to 1024x1024',
             'landmarks':False,'paths':{}}
        try:
            with Image.open(p) as opened:
                im=ImageOps.pad(ImageOps.exif_transpose(opened).convert('RGB'),(1024,1024),color=(245,245,245))
            marks=detect_palm_landmarks(np.asarray(im))
            row['landmarks']=marks is not None
            if marks is not None:
                result=track_main_lines(np.asarray(im),marks)
                row['status']=result['status']
                row['rejected_paths']=result.get('rejected_paths',{})
                width=float(np.linalg.norm((marks[17]-marks[5])*1023))
                draw=ImageDraw.Draw(im)
                for name,item in result['paths'].items():
                    support=item.get('supported_samples')
                    item['measurements']=segment_measurements(item['source_xy'],width,support)
                    item['length_palm_widths']=item['measurements']['segment_length_palm_widths']
                    row['paths'][name]={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in item.items()}
                    points=item['source_xy']
                    for i in range(len(points)-1):
                        if support is None or (support[i] and support[i+1]):
                            draw.line([tuple(points[i]),tuple(points[i+1])],width=4,
                                      fill={'asmara':'yellow','kepala':'blue','kehidupan':'red'}[name])
                im.save(output/(p.stem+'_overlay.png'))
                # No side inference or invented hand label: save neutral report
                # for both explicitly chosen sides only after UI/user selection.
                row['report_kiri']=describe_tracked_paths('kiri',result['paths'])
                row['report_kanan']=describe_tracked_paths('kanan',result['paths'])
        except Exception as e:
            row['error']=f'{type(e).__name__}: {e}'
        rows.append(row)
        (output/'results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
        print(p.name,list(row['paths']),row.get('error',''),flush=True)
    summary={'images':len(rows),'offset':offset,'limit':limit,
             'tracker_sha256':hashlib.sha256(Path(track_main_lines.__code__.co_filename).read_bytes()).hexdigest(),
             'hands_detected':sum(r['landmarks'] for r in rows),
             'with_paths':sum(bool(r['paths']) for r in rows),
             'errors':sum('error' in r for r in rows),
             'photos_with_rejected_paths':sum(bool(r.get('rejected_paths')) for r in rows),
             'per_zone':{k:sum(k in r['paths'] for r in rows) for k in ('asmara','kepala','kehidupan')},
             'accuracy':'Not measured. No line annotations; coverage is not accuracy.',
             'selection':f'Sorted filenames from supplied source; offset={offset}, limit={limit}. Subject independence not established.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--offset',type=int,default=12)
    parser.add_argument('--limit',type=int,default=24)
    args=parser.parse_args()
    if args.offset<0 or args.limit<1:
        parser.error('offset must be nonnegative and limit positive')
    run(args.source,args.output,args.offset,args.limit)
