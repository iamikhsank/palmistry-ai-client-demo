"""Compare full-image and palm-ROI tracing on private images, locally or Colab.

Outputs stay in the supplied output directory. This measures detection coverage,
not semantic accuracy: no ground-truth line annotations are available.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from modules.line_geometry import detect_palm_landmarks, palm_mask_from_landmarks
from modules.experimental_ridge import enhance_ridge
from modules.experimental_narrative import stable_zones
from modules.experimental_palm_roi import analyze_palm_roi


def run(source, output, limit=0):
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise ValueError('Source image folder does not exist')
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not files:
        raise ValueError('No source images found')
    if limit:
        files = files[:limit]
    output.mkdir(parents=True,exist_ok=True)
    rows = []
    for number, path in enumerate(files,1):
        row = {'file':path.name,'landmarks':False,'baseline':[],'roi':[]}
        try:
            with Image.open(path) as opened:
                image = ImageOps.pad(ImageOps.exif_transpose(opened).convert('RGB'),
                                     (1024,1024),color=(245,245,245))
            rgb = np.asarray(image)
            landmarks = detect_palm_landmarks(rgb)
            row['landmarks'] = landmarks is not None
            if landmarks is not None:
                full_mask = palm_mask_from_landmarks(landmarks,size=1024)
                ridge = enhance_ridge(rgb,mask=full_mask,radius=12)
                if ridge is not None:
                    _, zones = stable_zones(ridge,landmarks,palm_mask_from_landmarks(landmarks))
                    row['baseline'] = sorted(zones)
                result = analyze_palm_roi(rgb,landmarks)
                row['status'] = result['status']
                row['roi'] = sorted(result['zones'])
                row['measurements'] = result['zones']
                row['paths_source_xy'] = {}
                drawing = ImageDraw.Draw(image)
                for name,zone in result['zones'].items():
                    pts = result['paths'][zone['path_index']]['source_xy']
                    row['paths_source_xy'][name] = pts.tolist()
                    drawing.line([tuple(p) for p in pts],width=4,
                                 fill={'kehidupan':'red','kepala':'blue','asmara':'yellow'}[name])
                image.save(output/(path.stem+'_overlay.png'))
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        rows.append(row)
        (output/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print(f'{number}/{len(files)} {path.name}: baseline={row["baseline"]}, roi={row["roi"]}',flush=True)
    summary = {'images':len(rows),'hands_detected':sum(r['landmarks'] for r in rows),
               'baseline_with_paths':sum(bool(r['baseline']) for r in rows),
               'roi_with_paths':sum(bool(r['roi']) for r in rows),
               'errors':sum('error' in r for r in rows),
               'interpretation':'Coverage only. Line identity and measurement accuracy require labelled validation.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--limit',type=int,default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be zero or positive')
    run(args.source,args.output,args.limit)
