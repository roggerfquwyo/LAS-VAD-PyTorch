"""Compute LAS-VAD coarse-grained anomaly scores for one UCF-Crime CLIP feature file.

Input: a .pt tensor [T, 512] (one CLIP feature per sampled video frame).
Loads the five trained component checkpoints from --weights-dir, computes
S[t] = ((1 - p_f[t, normal]) + p_b[t, anomaly]) / 2, and saves a CPU
.pt tensor [T]. Use --show-plot to display the score curve (off by default).
Run this file beside training.py and its model component Python files.
"""
from __future__ import annotations


import argparse
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F


def load_original_training(script_dir):
    """Reuse the exact architecture and text prompts from the training code."""
    candidates = [script_dir / 'training.py'] + sorted(script_dir.glob('training(*).py'), reverse=True)
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location('lasvad_original_training_inference', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError('Cannot find training.py (or training(n).py) beside this script.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Input CLIP features .pt [T,512].')
    parser.add_argument('--output', required=True, type=Path, help='Output anomaly scores .pt [T].')
    parser.add_argument('--weights-dir', required=True, type=Path, help='Directory with the five trained block .pt files.')
    parser.add_argument('--device', choices=['gpu', 'cuda', 'cpu'], default='gpu')
    parser.add_argument('--show-plot', action='store_true', help='Show anomaly scores using Matplotlib (default: off).')
    parser.add_argument('--fps', type=float, default=8.0, help='Feature sampling rate for plot time axis (default: 8).')
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error('--fps must be positive')
    device = 'cuda' if args.device in ('gpu', 'cuda') else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')

    features = torch.load(args.input, map_location='cpu', weights_only=True)
    if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[1] != 512 or features.shape[0] == 0:
        raise ValueError('Input must be a nonempty tensor of shape [T,512].')
    if not torch.isfinite(features).all():
        raise ValueError('Input features contain NaN or infinity.')
    x = features.to(device=device, dtype=torch.float32).unsqueeze(0)

    original = load_original_training(Path(__file__).resolve().parent)
    # The text encoder was frozen during training, so recreate its fixed features.
    # The exact category prompts and normal-first ordering come from training.py.
    text_class = original.import_block('clip_text_features', 'CLIPTextFeatures')
    text_encoder = text_class(device=device, categories=original.CATEGORIES,
                              attributes=original.ATTRIBUTES).eval()
    with torch.inference_mode():
        text_features = text_encoder()[original.NORMAL_FIRST_ORDER].detach().clone()
    del text_encoder

    # Initialize the same five blocks used in training, then load their weights.
    # The saved transformer checkpoint records window size and stride.
    weights_dir = args.weights_dir.expanduser()
    local_ckpt = torch.load(weights_dir / 'local_temporal_transformer.pt',
                            map_location='cpu', weights_only=True)
    config = local_ckpt.get('config', {})
    window = int(config.get('window_size', 4))
    stride = int(config.get('stride', 4))
    system = original.LASVADTrainingSystem(device=device, text_features=text_features,
                                           window=window, stride=stride)
    for name, module in system.modules().items():
        path = weights_dir / f'{name}.pt'
        if not path.is_file():
            raise FileNotFoundError(f'Missing trained checkpoint: {path}')
        module.load(path)
    system.set_mode(False)

    # Run only the inference branches. Do not compute ACC pseudo-labels:
    # they are training supervision and unnecessary for coarse inference.
    with torch.inference_mode():
        outputs = system.predict(x)
        pf, pb = outputs['pf'], outputs['qb']
        scores = ((1.0 - pf[..., 0]) + pb[..., 1]) / 2.0
        scores = scores.squeeze(0).to('cpu').contiguous()  # [T]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores, args.output)
    print(f'Input: {args.input} | features: {tuple(features.shape)}')
    print(f'Weights: {weights_dir} | device: {device}')
    print(f'Saved: {args.output} | scores: {tuple(scores.shape)}')
    print(f'Score range: {scores.min().item():.4f} to {scores.max().item():.4f}')

    if args.show_plot:
        import matplotlib.pyplot as plt
        time_seconds = torch.arange(scores.numel()).numpy() / args.fps
        plt.figure(figsize=(12, 4))
        plt.plot(time_seconds, scores.numpy(), linewidth=1)
        plt.xlabel('Time (seconds)')
        plt.ylabel('Coarse-grained anomaly score')
        plt.title(args.input.stem)
        plt.ylim(0, 1)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()
