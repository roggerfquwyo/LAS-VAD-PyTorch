"""LAS-VAD Table 4-style temporal detection evaluation (UCF-Crime).
Run beside evaluate_ucf_crime_roc.py. No retraining required.
Paper: arXiv:2603.00550, sections 3.4 and 4.1.
Unspecified settings: OIC outer extension 0.25, class-wise NMS 0.5,
all-point interpolated AP, half-open intervals, original FPS 30 by default.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

IOUS = (0.1, 0.2, 0.3, 0.4, 0.5)


def predict_pf(path, system, original, device):
    import torch
    with torch.inference_mode():
        x = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != 512 or not len(x) or not torch.isfinite(x).all():
            raise ValueError(f'Invalid [T,512] features: {path}')
        return system.predict(x.to(device=device, dtype=torch.float32).unsqueeze(0))['pf'].squeeze(0).cpu().numpy()



def tiou(a, b):
    inter = max(0., min(a[1], b[1])-max(a[0], b[0]))
    union = a[1]-a[0]+b[1]-b[0]-inter
    return inter/union if union > 0 else 0.


def nms(proposals, threshold):
    # Called separately for each video and category. Rows: video, class, start, end, score.
    remaining = sorted(proposals, key=lambda p: -p[4])
    kept = []
    while remaining:
        best = remaining.pop(0)
        kept.append(best)
        remaining = [p for p in remaining if tiou(best[2:4], p[2:4]) <= threshold]
    return kept


def proposals_from_pf(pf, video, categories, fps, theta_v, theta_s, outer_ratio, nms_threshold):
    if pf.ndim != 2 or pf.shape[1] != len(categories) or not len(pf) or not np.isfinite(pf).all():
        raise ValueError(f'Invalid pf for {video}: {pf.shape}')
    T = len(pf)
    K = max(T//16, 1)
    pv = np.partition(pf, T-K, axis=0)[-K:].mean(axis=0)
    result = []
    print(f'  Pf range: [{pf.min():.6f}, {pf.max():.6f}]', flush=True)
    print('  Pv: ' + ', '.join(f'{name}={score:.6f}' for name, score in zip(categories, pv)), flush=True)
    selected = [name for name, score in zip(categories, pv) if name.casefold() != 'normal' and score > theta_v]
    print(f'  Selected categories: {selected}', flush=True)
    for c, category in enumerate(categories):
        if category.casefold() == 'normal' or pv[c] <= theta_v:
            continue
        scores = pf[:, c]
        edges = np.diff(np.r_[False, scores > theta_s, False].astype(np.int8))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        rows = []
        for s, e in zip(starts, ends):
            # AutoLoc-style outer-inner contrast. Clip context at video boundaries.
            width = max(1, math.ceil((e-s)*outer_ratio))
            outer = np.r_[scores[max(0,s-width):s], scores[e:min(T,e+width)]]
            confidence = float(scores[s:e].mean() - (outer.mean() if len(outer) else 0.))
            rows.append((video, category, s/fps, e/fps, confidence))
        kept = nms(rows, nms_threshold)
        print(f'  {category}: frames above theta_s={np.count_nonzero(scores > theta_s)}, proposals before NMS={len(rows)}, after NMS={len(kept)}', flush=True)
        result.extend(kept)
    return result


def evaluate_ap(predictions, gt, threshold):
    # gt maps video ID to a list of intervals for ONE category.
    count = sum(map(len, gt.values()))
    if not count:
        return float('nan'), []
    matched = {v: set() for v in gt}
    ranked = sorted(predictions, key=lambda p: (-p[4], p[0], p[2], p[3]))
    tp = np.zeros(len(ranked))
    details = []
    for i, p in enumerate(ranked):
        intervals = gt.get(p[0], [])
        overlaps = [tiou(p[2:4], interval) for interval in intervals]
        for j in sorted(range(len(overlaps)), key=lambda j: -overlaps[j]):
            if overlaps[j] < threshold:
                break
            if j not in matched[p[0]]:
                matched[p[0]].add(j)
                tp[i] = 1
                break
        details.append((*p, threshold, int(tp[i]), max(overlaps, default=0.)))
    cum = np.cumsum(tp)
    recall = cum/count
    precision = cum/np.arange(1, len(tp)+1)
    r = np.r_[0., recall, 1.]
    p = np.r_[0., precision, 0.]
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(r)*p[1:])), details


def write_csv(path, header, rows):
    with path.open('w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    import torch
    from evaluate_ucf_crime_roc import read_annotations, index_features, find_feature, initialize_model
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--fps', type=float, required=True)
    p.add_argument('--original-fps', type=float, default=30.)
    p.add_argument('--root-features', type=Path, required=True)
    p.add_argument('--weights-dir', type=Path, default=Path('weights_ucf_crime_revised'))
    p.add_argument('--output-dir', type=Path, default=Path('results/evaluation_map'))
    p.add_argument('--device', choices=['gpu','cuda','cpu'], default='gpu')
    p.add_argument('--theta-v', type=float, default=0.1)
    p.add_argument('--theta-s', type=float, default=0.2)
    p.add_argument('--oic-outer-ratio', type=float, default=.25)
    p.add_argument('--nms-threshold', type=float, default=.5)
    p.add_argument('--show-plot', action='store_true')
    p.add_argument('--allow-missing', action='store_true', help='Permit partial evaluation; not comparable to full benchmark.')
    args = p.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.fps,args.original_fps,args.oic_outer_ratio)) or not all(0 <= v <= 1 for v in (args.theta_v,args.theta_s,args.nms_threshold)):
        p.error('Invalid FPS, ratio or threshold')
    device = 'cpu' if args.device == 'cpu' else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    entries = read_annotations(args.annotations)
    if not entries or len({v for v,_,_ in entries}) != len(entries): p.error('Empty annotations or duplicate video IDs')
    index = index_features(args.root_features)
    paths = {v: find_feature(v,c,args.root_features,index) for v,c,_ in entries}
    missing = [v for v,path in paths.items() if path is None]
    if missing and not args.allow_missing: p.error(f'{len(missing)} missing feature files; examples: {missing[:5]}')
    if len(missing) == len(entries): p.error('No matching features')
    system, original, window, stride = initialize_model(args.weights_dir, device)
    categories = [original.CATEGORIES[i] for i in original.NORMAL_FIRST_ORDER]
    classes = [c for c in categories if c.casefold() != 'normal']
    if len(classes) != 13: raise ValueError(f'Expected 13 anomaly categories: {classes}')
    lookup = {c.casefold():c for c in categories}
    gt = {c: defaultdict(list) for c in classes}
    predictions = []
    gt_rows = []
    warnings = []
    for i,(video,label,bounds) in enumerate(entries,1):
        if paths[video] is None: continue
        category = lookup[label.casefold()]
        pf = predict_pf(paths[video], system, original, device)
        duration = len(pf)/args.fps
        for start,end in zip(bounds[::2],bounds[1::2]):
            if (start,end) == (-1,-1): continue
            if start < 0 or end <= start or category not in gt: raise ValueError(f'Invalid annotation: {video} {start} {end}')
            interval = (start/args.original_fps,end/args.original_fps)
            # Preserve original GT, even if features end early; report mismatch.
            if interval[1] > duration + 1/args.fps:
                warnings.append(f'{video}: GT end {interval[1]:.3f}s > feature duration {duration:.3f}s')
            gt[category][video].append(interval)
            gt_rows.append((video,category,*interval))
        rows = proposals_from_pf(pf,video,categories,args.fps,args.theta_v,args.theta_s,args.oic_outer_ratio,args.nms_threshold)
        predictions.extend(rows)
        print(f'[{i}/{len(entries)}] {video}: {len(pf)} features, {len(rows)} proposals',flush=True)
    out = args.output_dir; out.mkdir(parents=True,exist_ok=True)
    ap = np.zeros((len(classes),len(IOUS)))
    details = []
    for j,c in enumerate(classes):
        preds = [r for r in predictions if r[1] == c]
        for k,threshold in enumerate(IOUS):
            ap[j,k], rows = evaluate_ap(preds,gt[c],threshold)
            details.extend(rows)
    if np.isnan(ap).all(): raise ValueError('No annotated anomaly instances')
    maps = np.nanmean(ap,axis=0)*100
    avg = maps.mean()
    header = [f'{t:.1f}' for t in IOUS]
    write_csv(out/'map.csv',['method',*header,'AVG'],[['Your LAS-VAD',*maps,avg],['Paper LAS-VAD',22.07,19.96,16.18,11.24,8.64,15.62]])
    write_csv(out/'ap_per_category.csv',['category','ground_truth_instances','predictions',*header,'AVG'],[[c,sum(map(len,gt[c].values())),sum(r[1]==c for r in predictions),*(ap[j]*100),float(ap[j].mean()*100)] for j,c in enumerate(classes)])
    write_csv(out/'predictions.csv',['video','category','start_seconds','end_seconds','oic'],predictions)
    write_csv(out/'ground_truth.csv',['video','category','start_seconds','end_seconds'],gt_rows)
    write_csv(out/'matches.csv',['video','category','start_seconds','end_seconds','oic','evaluation_iou','tp','max_gt_iou'],details)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(window=window,stride=stride,category_order=categories,missing=missing,alignment_warnings=warnings,ap_method='all-point interpolated',nms_scope='per video per category',evaluated_videos=len(entries)-len(missing),annotation_videos=len(entries),ground_truth_instances=len(gt_rows),predictions=len(predictions),classes_without_gt=[c for c in classes if not gt[c]])
    (out/'evaluation_config.json').write_text(json.dumps(config,indent=2))
    summary = 'mAP (%) @ tIoU\n'+' '.join(f'{t:>8.1f}' for t in IOUS)+'      AVG\n'+' '.join(f'{m:8.2f}' for m in maps)+f' {avg:8.2f}\n'
    if missing or len(entries)!=290 or np.isnan(ap).any(): summary += 'WARNING: incomplete benchmark coverage; absent-GT classes excluded.\n'
    if warnings: summary += f'WARNING: {len(warnings)} GT/feature duration mismatches; see evaluation_config.json.\n'
    summary += f'Videos: {len(entries)-len(missing)}/{len(entries)}; GT events: {len(gt_rows)}; proposals: {len(predictions)}\n'
    (out/'map.txt').write_text(summary); print(summary)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(); ax.plot(IOUS,maps,'o-',label='Your LAS-VAD'); ax.plot(IOUS,[22.07,19.96,16.18,11.24,8.64],'o--',label='Paper Table 4'); ax.set(xlabel='Temporal IoU threshold',ylabel='mAP (%)',xticks=IOUS,ylim=(0,100)); ax.legend(); fig.tight_layout(); fig.savefig(out/'map_curve.png',dpi=180)
    if args.show_plot: plt.show()
    plt.close(fig)


if __name__ == '__main__': main()
