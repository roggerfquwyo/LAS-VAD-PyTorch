"""Extract CLIP video features from directories listed in a text file.

Each nonempty, noncomment line in --folders-txt is a directory path.
Relative paths are resolved relative to the text file's directory.
"""
from __future__ import annotations


import argparse
import importlib.util
import os
from pathlib import Path
import sys
import tempfile

import torch

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.mpg', '.mpeg', '.wmv'}


def load_extractor_class(module_path: Path):
    spec = importlib.util.spec_from_file_location('clip_visual_feature_extractor', module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot import extractor from {module_path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.CLIPVisualFeatureExtractor


def read_folders(txt_path: Path):
    folders = []
    for line_number, line in enumerate(txt_path.read_text(encoding='utf-8-sig').splitlines(), 1):
        value = line.strip()
        if not value or value.startswith('#'):
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = txt_path.parent / path
        path = path.resolve()
        if not path.is_dir():
            print(f'[WARNING] Line {line_number}: directory not found: {path}', flush=True)
            continue
        if path not in folders:
            folders.append(path)
    return folders


def is_valid_feature_file(path: Path, feature_dim: int):
    """Validate output before skipping, including interrupted/corrupt saves."""
    if not path.is_file():
        return False
    try:
        tensor = torch.load(path, map_location='cpu', weights_only=True)
        return (isinstance(tensor, torch.Tensor) and tensor.device.type == 'cpu'
                and tensor.ndim == 2 and tensor.shape[0] > 0
                and tensor.shape[1] == feature_dim and tensor.dtype == torch.float32)
    except Exception:
        return False


def atomic_save(tensor: torch.Tensor, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f'.{destination.stem}.',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(tensor.detach().to('cpu').contiguous(), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folders-txt', required=True, type=Path,
                        help='Text file listing directories (one directory per line).')
    parser.add_argument('--fps', required=True, type=float, help='Target sampled frames per second.')
    parser.add_argument('--device', default='gpu', choices=['cpu', 'gpu', 'cuda'],
                        help='Inference device (default: gpu).')
    parser.add_argument('--root-path-results', required=True, type=Path,
                        help='Root directory for the output feature tree.')
    parser.add_argument('--batch-size', default=16, type=int,
                        help='CLIP inference batch size (default: 16).')
    parser.add_argument('--extractor-file', type=Path,
                        default=Path(__file__).with_name('clip_visual_feature_extractor.py'),
                        help='Path to your CLIPVisualFeatureExtractor implementation.')
    parser.add_argument('--overwrite', action='store_true',
                        help='Recompute features even if a valid .pt file already exists.')
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error('--fps must be positive')
    if args.batch_size < 1:
        parser.error('--batch-size must be at least 1')
    txt_path = args.folders_txt.expanduser().resolve()
    if not txt_path.is_file():
        parser.error(f'Folder list not found: {txt_path}')
    folders = read_folders(txt_path)
    if not folders:
        parser.error('No valid directories in the folder list')

    # Preserve paths relative to the common parent of the listed directories.
    common_root = Path(os.path.commonpath([str(p.parent) for p in folders]))
    results_root = args.root_path_results.expanduser().resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    extractor_file = args.extractor_file.expanduser().resolve()
    if not extractor_file.is_file():
        parser.error(f'Extractor implementation not found: {extractor_file}')

    # Discover once, deduplicating overlapping directories.
    videos = sorted({video.resolve() for folder in folders for video in folder.rglob('*')
                     if video.is_file() and video.suffix.lower() in VIDEO_EXTENSIONS})
    # Two videos with different extensions can map to the same .pt filename.
    destinations = {}
    for video in videos:
        destination = results_root / video.relative_to(common_root).with_suffix('.pt')
        if destination in destinations:
            parser.error(f'Output collision: {destinations[destination]} and {video} -> {destination}')
        destinations[destination] = video

    print(f'Found {len(videos)} videos across {len(folders)} directories.', flush=True)
    print(f'Input common root: {common_root}\nOutput root: {results_root}', flush=True)
    if not videos:
        return

    Extractor = load_extractor_class(extractor_file)
    extractor = Extractor(device=args.device, sample_fps=args.fps, batch_size=args.batch_size)
    done = skipped = failed = 0
    for index, video in enumerate(videos, 1):
        destination = results_root / video.relative_to(common_root).with_suffix('.pt')
        if not args.overwrite and is_valid_feature_file(destination, extractor.feature_dim):
            skipped += 1
            print(f'[{index}/{len(videos)}] SKIP {video}', flush=True)
            continue
        print(f'[{index}/{len(videos)}] PROCESS {video}', flush=True)
        try:
            features = extractor.extract_clip_representation(video, add_batch_dim=False)
            if features.ndim != 2 or features.shape[1] != extractor.feature_dim:
                raise ValueError(f'Unexpected feature shape: {tuple(features.shape)}')
            atomic_save(features, destination)
            done += 1
            print(f'    SAVED {destination} shape={tuple(features.shape)}', flush=True)
        except Exception as exc:
            failed += 1
            print(f'    ERROR {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
    print(f'Finished: saved={done}, skipped={skipped}, failed={failed}, total={len(videos)}', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
