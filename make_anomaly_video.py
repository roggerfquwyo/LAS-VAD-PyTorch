"""Render a video with its anomaly-score curve underneath and a moving red time marker.

Layout: [ input video ] on top, [ Matplotlib anomaly-score plot ] below, same width.
The red vertical line sits at t = frame_index / video_fps for every output frame,
so it stays correct even though the CLIP features were sampled at a different
rate (--fps, default 8). Feature i is placed at t = i / --fps seconds, exactly as
clip_visual_feature_extractor.py samples frames by timestamp.

Scores come from either
  --scores  a .pt tensor [T] saved by inference_ucf_crime.py, or
  --features + --weights-dir  a [T,512] CLIP feature file, scored here with the
            trained LAS-VAD blocks: S = ((1 - p_f[:,0]) + p_b[:,1]) / 2.

Examples
  python make_anomaly_video.py --video Arrest001_x264.mp4 --scores scores.pt --output out.mp4
  python make_anomaly_video.py --video Arrest001_x264.mp4 \
      --features ./clip_features_ucf_crime/Arrest/Arrest001_x264.pt \
      --weights-dir ./weights_ucf_crime --fps 8 --device gpu --output out.mp4

Needs opencv-python, matplotlib, numpy, torch and (recommended) ffmpeg on PATH:
ffmpeg gives an H.264 file that plays everywhere and keeps the original audio.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_scores(args):
    """Return a float32 numpy array [T] of anomaly scores."""
    import torch
    if args.scores is not None:
        scores = torch.load(args.scores, map_location='cpu', weights_only=True)
    else:
        from evaluate_ucf_crime_roc import initialize_model   # same loader the evaluators use
        device = 'cpu' if args.device == 'cpu' else 'cuda'
        if device == 'cuda' and not torch.cuda.is_available():
            raise SystemExit('CUDA unavailable; use --device cpu')
        features = torch.load(args.features, map_location='cpu', weights_only=True)
        if (not isinstance(features, torch.Tensor) or features.ndim != 2
                or features.shape[1] != 512 or len(features) == 0
                or not torch.isfinite(features).all()):
            raise ValueError('--features must be a finite tensor [T,512]')
        system, _, _, _ = initialize_model(args.weights_dir, device)
        with torch.inference_mode():
            out = system.predict(features.to(device=device, dtype=torch.float32).unsqueeze(0))
            scores = (((1.0 - out['pf'][..., 0]) + out['qb'][..., 1]) / 2.0).squeeze(0).cpu()
    if not isinstance(scores, torch.Tensor) or scores.ndim != 1 or len(scores) == 0:
        raise ValueError('Scores must be a non-empty 1-D tensor [T]')
    scores = scores.float().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Scores contain NaN or infinity')
    return scores


class PlotRenderer:
    """Matplotlib plot rendered once; only the red line is redrawn per frame (blitting)."""

    def __init__(self, scores, feature_fps, duration, width, height, ylim, title, smooth):
        inches = 12.0                                   # fixed logical size -> fonts scale with video width
        dpi = width / inches
        self.fig, self.ax = plt.subplots(figsize=(inches, inches * height / width), dpi=dpi)
        t = np.arange(len(scores)) / feature_fps
        y = scores
        if smooth > 1:                                  # optional moving average, display only
            k = np.ones(smooth) / smooth
            y = np.convolve(np.pad(scores, (smooth // 2, smooth - 1 - smooth // 2), mode='edge'), k, 'valid')
        self.ax.plot(t, y, color='#1f77b4', linewidth=1.2)
        self.ax.set_xlim(0, max(duration, t[-1]))
        if ylim is None:
            lo, hi = float(y.min()), float(y.max())
            pad = 0.05 * max(hi - lo, 1e-6)
            self.ax.set_ylim(lo - pad, hi + pad)
        else:
            self.ax.set_ylim(*ylim)
        self.ax.set_xlabel('Time (seconds)')
        self.ax.set_ylabel('Anomaly score')
        if title:
            self.ax.set_title(title)
        self.ax.grid(alpha=0.3)
        self.line = self.ax.axvline(0.0, color='red', linewidth=2.0)
        self.fig.tight_layout()
        self.fig.canvas.draw()
        self.line.set_visible(False)                    # background without the marker
        self.fig.canvas.draw()
        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.line.set_visible(True)
        self.size = self.fig.canvas.get_width_height()  # (w, h) in pixels

    def frame(self, seconds):
        self.line.set_xdata([seconds, seconds])
        self.fig.canvas.restore_region(self.background)
        self.ax.draw_artist(self.line)
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


class Writer:
    """H.264 through ffmpeg (keeps audio); falls back to OpenCV mp4v if ffmpeg is missing."""

    def __init__(self, path, width, height, fps, audio_from):
        self.proc = self.cv = None
        if shutil.which('ffmpeg'):
            cmd = ['ffmpeg', '-y', '-loglevel', 'error',
                   '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
                   '-r', f'{fps:.6f}', '-i', '-', '-i', str(audio_from),
                   '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-preset', 'veryfast',
                   '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
                   '-movflags', '+faststart', str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            print('ffmpeg not found: writing mp4v with OpenCV (no audio, less compatible).')
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError('ffmpeg failed while encoding the output video')
        else:
            self.cv.release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=Path, required=True, help='Input video.')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--scores', type=Path, help='.pt tensor [T] from inference_ucf_crime.py.')
    src.add_argument('--features', type=Path, help='.pt CLIP features [T,512] to score here.')
    p.add_argument('--weights-dir', type=Path, default=Path('weights_ucf_crime'))
    p.add_argument('--output', type=Path, default=None, help='Default: <video>_anomaly.mp4')
    p.add_argument('--fps', type=float, default=8.0,
                   help='Sampling rate of the features/scores (NOT the video fps). Default 8.')
    p.add_argument('--device', choices=['gpu', 'cuda', 'cpu'], default='gpu')
    p.add_argument('--plot-ratio', type=float, default=0.45,
                   help='Plot height as a fraction of the video width (default 0.45).')
    p.add_argument('--ylim', type=float, nargs=2, default=[0.0, 1.0], metavar=('LO', 'HI'),
                   help='Y axis range (default 0 1). Use --auto-ylim to fit the curve instead.')
    p.add_argument('--auto-ylim', action='store_true')
    p.add_argument('--smooth', type=int, default=1, help='Moving-average window for display only (default 1 = off).')
    p.add_argument('--title', default='', help='Optional plot title.')
    args = p.parse_args()
    if args.fps <= 0 or args.plot_ratio <= 0 or args.smooth < 1:
        p.error('--fps and --plot-ratio must be > 0 and --smooth >= 1')
    if not args.video.is_file():
        p.error(f'Video not found: {args.video}')
    if args.features is not None and not args.weights_dir.is_dir():
        p.error(f'Weights directory not found: {args.weights_dir}')
    output = args.output or args.video.with_name(args.video.stem + '_anomaly.mp4')
    output.parent.mkdir(parents=True, exist_ok=True)

    scores = load_scores(args)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open video: {args.video}')
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(video_fps) or video_fps <= 0:
        raise SystemExit('Video FPS is unavailable')
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2         # H.264 needs even sizes
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2
    plot_h = int(round(W * args.plot_ratio)) // 2 * 2
    duration = n_frames / video_fps
    covered = len(scores) / args.fps
    print(f'Video: {W}x{H} @ {video_fps:.3f} fps, {n_frames} frames, {duration:.2f}s | '
          f'scores: {len(scores)} samples @ {args.fps:g} fps = {covered:.2f}s')
    if abs(covered - duration) > 1.0:
        print(f'WARNING: scores cover {covered:.2f}s but the video lasts {duration:.2f}s; '
              f'check --fps (it must be the rate used to extract the features).')

    plot = PlotRenderer(scores, args.fps, duration, W, plot_h,
                        None if args.auto_ylim else tuple(args.ylim), args.title, args.smooth)
    assert plot.size == (W, plot_h), f'plot size {plot.size} != {(W, plot_h)}'
    writer = Writer(output, W, H + plot_h, video_fps, args.video)

    k = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            writer.write(np.vstack([frame, plot.frame(k / video_fps)]))   # t = frame_index / video_fps
            k += 1
            if k % 100 == 0:
                print(f'  {k}/{n_frames} frames', flush=True)
    finally:
        cap.release()
        writer.close()
    print(f'Saved: {output} ({k} frames)')


if __name__ == '__main__':
    main()
