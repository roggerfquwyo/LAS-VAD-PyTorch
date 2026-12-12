"""Evaluate LAS-VAD frame-level ROC-AUC on annotated UCF-Crime test videos.

Uses the same inference branches and checkpoint loading as inference_ucf_crime.py.
Only videos listed in the temporal annotation file are evaluated. Scores at
sampled-feature times are mapped to the original video frame timeline (30 FPS
by default), where the UCF-Crime annotations are defined.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve, roc_auc_score


def read_annotations(path):
    entries = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts or line.lstrip().startswith('#'):
            continue
        if len(parts) != 6:
            raise ValueError(f'Annotation line {line_number}: expected 6 columns, got {len(parts)}')
        filename, category = parts[:2]
        bounds = tuple(map(int, parts[2:]))
        entries.append((filename, category, bounds))
    return entries


def index_features(root):
    """Index .pt features by their path relative to --root-features."""
    result = {}
    for path in root.rglob('*.pt'):
        relative = path.relative_to(root).with_suffix('').as_posix().casefold()
        if relative in result:
            raise ValueError(f'Duplicate relative feature path: {path}')
        result[relative] = path
    return result


def find_feature(filename, category, root, index):
    """Use the folder and filename given in the annotation file.

    Example: Abuse/Abuse028_x264.mp4 -> root/Abuse/Abuse028_x264.pt
    Normal: Testing_Normal_Videos/Normal_Videos_014_x264.mp4
            -> root/Testing_Normal_Videos/Normal_Videos_014_x264.pt
    """
    relative = Path(filename.replace('\\', '/'))
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Invalid relative video path in annotations: {filename}')
    key = relative.with_suffix('').as_posix().casefold()
    return index.get(key)


def initialize_model(weights_dir, device):
    # Reuse the original training definitions and CLIP prompts.
    from inference_ucf_crime import load_original_training
    original = load_original_training(Path(__file__).resolve().parent)
    text_class = original.import_block('clip_text_features', 'CLIPTextFeatures')
    text_encoder = text_class(device=device, categories=original.CATEGORIES,
                              attributes=original.ATTRIBUTES).eval()
    with torch.inference_mode():
        text_features = text_encoder()[original.NORMAL_FIRST_ORDER].detach().clone()
    del text_encoder

    checkpoint = torch.load(weights_dir / 'local_temporal_transformer.pt',
                            map_location='cpu', weights_only=True)
    config = checkpoint.get('config', {})
    window = int(config.get('window_size', 4))
    stride = int(config.get('stride', 4))
    system = original.LASVADTrainingSystem(device=device, text_features=text_features,
                                           window=window, stride=stride)
    for name, module in system.modules().items():
        checkpoint_path = weights_dir / f'{name}.pt'
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        module.load(checkpoint_path)
    system.set_mode(False)
    return system, original, window, stride


@torch.inference_mode()
def predict(feature_path, system, original, device):
    features = torch.load(feature_path, map_location='cpu', weights_only=True)
    if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[1] != 512 or features.shape[0] < 1:
        raise ValueError(f'Expected tensor [T,512] in {feature_path}')
    if not torch.isfinite(features).all():
        raise ValueError(f'Non-finite features in {feature_path}')
    x = features.to(device=device, dtype=torch.float32).unsqueeze(0)
    outputs = system.predict(x)
    pf, pb = outputs['pf'], outputs['qb']
    return (((1.0 - pf[..., 0]) + pb[..., 1]) / 2.0).squeeze(0).cpu().numpy()


def original_frame_scores(sampled_scores, feature_fps, original_fps):
    # A sampled feature at index i corresponds to time i / feature_fps.
    # Evaluate at original-frame timestamps j / original_fps. Hold each
    # sampled score until the next feature (no fabricated interpolation).
    n_frames = max(1, int(round(len(sampled_scores) * original_fps / feature_fps)))
    frame_times = np.arange(n_frames, dtype=np.float64) / original_fps
    indices = np.minimum((frame_times * feature_fps).astype(np.int64), len(sampled_scores) - 1)
    return sampled_scores[indices]


def ground_truth(n_frames, bounds):
    labels = np.zeros(n_frames, dtype=np.uint8)
    for start, end in ((bounds[0], bounds[1]), (bounds[2], bounds[3])):
        if start < 0 and end < 0:
            continue
        if start < 0 or end < 0 or end < start:
            raise ValueError(f'Invalid annotation interval: {start}, {end}')
        # UCF-Crime annotations are frame indices; use [start,end) intervals.
        labels[max(0, start):min(n_frames, end)] = 1
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', required=True, type=Path,
                        help='Annotation file with category/video.mp4 paths and four frame bounds.')
    parser.add_argument('--fps', type=float, required=True, help='FPS used to extract CLIP features (e.g., 8).')
    parser.add_argument('--root-features', required=True, type=Path, help='Root folder containing category subfolders of .pt features.')
    parser.add_argument('--output-dir', required=True, type=Path, help='Directory for ROC PNG, AUC TXT and per-video CSV.')
    parser.add_argument('--weights-dir', type=Path, default=Path('weights_ucf_crime_revised'))
    parser.add_argument('--device', choices=['gpu', 'cuda', 'cpu'], default='gpu')
    parser.add_argument('--original-fps', type=float, default=30.0,
                        help='Original video FPS used by frame annotations (UCF-Crime default: 30).')
    parser.add_argument('--show-plot', action='store_true', help='Show ROC curve interactively (default off).')
    parser.add_argument('--strict', action='store_true', help='Fail if any annotated test feature file is missing.')
    args = parser.parse_args()
    if args.fps <= 0 or args.original_fps <= 0:
        parser.error('FPS values must be positive')
    device = 'cuda' if args.device in ('gpu', 'cuda') else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu')
    if not args.annotations.is_file():
        parser.error(f'Annotation file not found: {args.annotations}')
    if not args.root_features.is_dir():
        parser.error(f'Feature root not found: {args.root_features}')

    entries = read_annotations(args.annotations)
    index = index_features(args.root_features)
    missing = [name for name, category, _ in entries
               if find_feature(name, category, args.root_features, index) is None]
    if missing:
        print(f'WARNING: {len(missing)} of {len(entries)} annotated videos have no matching .pt features.')
        print('Examples:', ', '.join(missing[:8]))
        print('Expected feature paths are relative to --root-features, as specified by the annotation file.')
        if args.strict:
            raise SystemExit('Stopping because --strict was set.')
    if len(missing) == len(entries):
        raise SystemExit('No matching test video features found.')

    print('Loading model once...')
    system, original, window, stride = initialize_model(args.weights_dir, device)
    print(f'Device={device}, feature FPS={args.fps:g}, original FPS={args.original_fps:g}, window={window}, stride={stride}')

    all_labels, all_scores = [], []
    rows = []
    processed = 0
    for filename, category, bounds in entries:
        path = find_feature(filename, category, args.root_features, index)
        if path is None:
            continue
        try:
            sampled = predict(path, system, original, device)
            frame_scores = original_frame_scores(sampled, args.fps, args.original_fps)
            labels = ground_truth(len(frame_scores), bounds)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f'ERROR processing {filename}: {exc}', file=sys.stderr)
            raise
        all_labels.append(labels)
        all_scores.append(frame_scores)
        rows.append([filename, category, len(sampled), len(frame_scores),
                     int(labels.sum()), float(frame_scores.mean()),
                     float(frame_scores.min()), float(frame_scores.max())])
        processed += 1
        print(f'[{processed}/{len(entries)}] {filename}: {len(sampled)} features, {len(frame_scores)} frames', flush=True)

    y_true = np.concatenate(all_labels)
    y_score = np.concatenate(all_scores)
    if np.unique(y_true).size < 2:
        raise SystemExit('ROC-AUC requires both normal and anomalous frames in evaluated videos.')
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f'LAS-VAD (AUC = {auc:.4f})', linewidth=2)
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Random')
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='UCF-Crime Frame-Level ROC', xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'roc_curve.png', dpi=180)
    if args.show_plot:
        plt.show()
    plt.close(fig)

    with (args.output_dir / 'video_summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['video', 'category', 'sampled_features', 'evaluated_frames',
                         'anomaly_frames', 'mean_score', 'min_score', 'max_score'])
        writer.writerows(rows)
    with (args.output_dir / 'roc_points.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fpr', 'tpr', 'threshold'])
        writer.writerows(zip(fpr, tpr, thresholds))
    summary = (f'Frame-level ROC-AUC: {auc:.6f} ({auc * 100:.2f}%)\n'
               f'Evaluated videos: {processed}/{len(entries)}\n'
               f'Missing videos: {len(missing)}\n'
               f'Evaluated frames: {len(y_true)}\n'
               f'Anomalous frames: {int(y_true.sum())}\n'
               f'Feature FPS: {args.fps:g}\nOriginal FPS: {args.original_fps:g}\n'
               f'WARNING: partial evaluation (not full official test set).\n' if missing else
               f'Frame-level ROC-AUC: {auc:.6f} ({auc * 100:.2f}%)\n'
               f'Evaluated videos: {processed}/{len(entries)}\n'
               f'Missing videos: 0\nEvaluated frames: {len(y_true)}\n'
               f'Anomalous frames: {int(y_true.sum())}\n'
               f'Feature FPS: {args.fps:g}\nOriginal FPS: {args.original_fps:g}\n')
    (args.output_dir / 'auc.txt').write_text(summary)
    if missing:
        (args.output_dir / 'missing_videos.txt').write_text('\n'.join(missing) + '\n')
    print('\n' + summary)
    print(f'Saved ROC curve and results in: {args.output_dir}')


if __name__ == '__main__':
    main()
