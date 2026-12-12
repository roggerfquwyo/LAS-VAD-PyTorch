"""Train LAS-VAD on precomputed UCF-Crime CLIP features.

Keep this file beside the supplied model component .py files.
--train-size is the number of videos per optimizer batch (not a dataset limit).
Variable-length batches are right-padded; each video is trimmed to its actual
length before running the existing modules to prevent padding contamination.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Reuse the original integration's model, text prompts, and training objectives.
# Its loader supports both normal component filenames and numbered uploads.
import importlib.util


def load_training_module():
    root = Path(__file__).resolve().parent
    candidates = [root / 'training.py'] + sorted(root.glob('training(*).py'), reverse=True)
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location('lasvad_original_training', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError('Place training.py (or training(n).py) beside this script.')


original = load_training_module()

CATEGORY_NAMES = [
    'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion',
    'Fighting', 'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting',
    'Stealing', 'Vandalism', 'Training_Normal_Videos_Anomaly',
]
CATEGORY_TO_INDEX = {name: i for i, name in enumerate(CATEGORY_NAMES)}
NORMAL_INDEX = 13


MAX_TEMPORAL_FEATURES = 8 * 60 * 5# 8 * 60 * 6  # 8 * 60 * 5 #8 FPS, 5 minutes = 2400 features


class UCFCrimeFeatureDataset(Dataset):
    """Use only training-list videos with valid, sufficiently short CLIP features.

    Anomaly_Train.txt contains paths such as Abuse/Abuse001_x264.mp4;
    the corresponding tensor is Abuse/Abuse001_x264.pt under root_features.
    """
    def __init__(self, root_features, path_list_training):
        self.root = Path(root_features).expanduser().resolve()
        self.training_list = Path(path_list_training).expanduser().resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f'Feature root not found: {self.root}')
        if not self.training_list.is_file():
            raise FileNotFoundError(f'Training list not found: {self.training_list}')

        self.samples = []
        listed = set()
        skipped_long = 0
        skipped_invalid = 0
        skipped_missing = 0
        skipped_unknown = 0
        skipped_duplicates = 0
        lines = self.training_list.read_text(encoding='utf-8-sig').splitlines()
        for line_number, raw_line in enumerate(lines, start=1):
            entry = raw_line.strip().replace('\\', '/')
            if not entry or entry.startswith('#'):
                continue
            relative = Path(entry)
            # Do not allow absolute paths or paths escaping the feature root.
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unsafe path in training list, line {line_number}: {entry}')
            feature_relative = relative.with_suffix('.pt')
            if feature_relative in listed:
                skipped_duplicates += 1
                continue
            listed.add(feature_relative)
            parts = feature_relative.parts[:-1]
            matched = [part for part in parts if part in CATEGORY_TO_INDEX]
            if not matched:
                skipped_unknown += 1
                print(f'[WARNING] Unrecognized category on line {line_number}: {entry}', flush=True)
                continue
            category = CATEGORY_TO_INDEX[matched[0]]
            path = self.root / feature_relative
            if not path.is_file():
                skipped_missing += 1
                print(f'[WARNING] Missing training feature: {path}', flush=True)
                continue
            try:
                # Inspect shape without eagerly reading the whole tensor into RAM.
                features = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
                if (not isinstance(features, torch.Tensor) or features.ndim != 2
                        or features.shape[0] < 1 or features.shape[1] != 512):
                    skipped_invalid += 1
                    print(f'[WARNING] Invalid feature tensor: {path}', flush=True)
                    continue
                if features.shape[0] > MAX_TEMPORAL_FEATURES:
                    skipped_long += 1
                    continue
            except Exception as exc:
                skipped_invalid += 1
                print(f'[WARNING] Unreadable feature file {path}: {exc}', flush=True)
                continue
            finally:
                if 'features' in locals():
                    del features
            self.samples.append((path, category))

        print(f'Training list: {self.training_list}', flush=True)
        print(f'Unique listed videos: {len(listed)}; eligible for training: {len(self.samples)}', flush=True)
        print(f'Feature length filter: <= {MAX_TEMPORAL_FEATURES} features '
              f'(8 FPS x 60 seconds x 5 minutes).', flush=True)
        print(f'Skipped: {skipped_long} overlong, {skipped_missing} missing, '
              f'{skipped_invalid} invalid, {skipped_unknown} unknown category, '
              f'{skipped_duplicates} duplicate entries.', flush=True)
        if not self.samples:
            raise ValueError('No eligible training feature tensors found after filtering.')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, category = self.samples[index]
        x = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != 512:
            raise ValueError(f'Expected a nonempty [T,512] tensor in {path}; got {getattr(x, "shape", type(x))}')
        x = x.float().contiguous()
        if not torch.isfinite(x).all():
            raise ValueError(f'Non-finite features in {path}')
        video_binary = torch.tensor(0.0 if category == NORMAL_INDEX else 1.0)
        video_category = torch.tensor(category, dtype=torch.long)
        return x, None, video_binary, video_category


def collate_padded(items):
    """Right-pad feature tensors and return actual lengths for masking/trimming."""
    xs, _, binaries, categories = zip(*items)
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0.0)
    return x, None, torch.stack(binaries), torch.stack(categories), lengths


def train_epoch(system, loader, optimizer, lambda_reg, gamma_contrastive, top_m,
                physical_batch_size=4):
    """Parallel forward/backward per physical microbatch; accumulate to optimizer batch.

    Losses are computed per unpadded video, preserving the original MIL/ACC
    and contrastive definitions. IAM prototype EMA is updated once per physical
    microbatch (rather than once per video); see README for this distinction.
    """
    from parallel_batch import parallel_forward
    system.set_mode(True)
    sums = {}
    processed = 0
    for padded_x, _, binary, category, lengths in loader:
        optimizer.zero_grad(set_to_none=True)
        batch_count = len(lengths)
        for start in range(0, batch_count, physical_batch_size):
            end = min(start + physical_batch_size, batch_count)
            lens = lengths[start:end].tolist()
            max_len = max(lens)
            x = padded_x[start:end, :max_len].to(system.device)
            outputs = parallel_forward(system, x, lens)
            # Per-video loss prevents padding from affecting top-K, contrastive,
            # auxiliary, and regularization terms.
            losses_list = []
            for j, length in enumerate(lens):
                one = {k: v[j:j+1, :length] for k, v in outputs.items()}
                y_binary = binary[start+j:start+j+1].to(system.device)
                cat = category[start+j:start+j+1].to(system.device)
                mapped = torch.where(cat == NORMAL_INDEX, torch.zeros_like(cat), cat + 1)
                losses = original.calculate_losses(one, y_binary, mapped,
                                                   lambda_reg, gamma_contrastive, top_m)
                if not torch.isfinite(losses['total']):
                    raise FloatingPointError(f'Non-finite loss at batch index {start+j}')
                losses_list.append(losses['total'])
                for name, value in losses.items():
                    sums[name] = sums.get(name, 0.0) + float(value.detach())
            (torch.stack(losses_list).sum() / batch_count).backward()
        torch.nn.utils.clip_grad_norm_(list(system.parameters()), max_norm=1.0)
        optimizer.step()
        processed += batch_count
    return {name: value / processed for name, value in sums.items()}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root_features', '--root-features', required=True, type=Path)
    p.add_argument('--path_list_training', '--path-list-training', required=True, type=Path,
                   help='Anomaly_Train.txt listing videos eligible for training.')
    p.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
    p.add_argument('--epochs', type=int, default=10,
                   help='Training epochs (paper: 10).')
    p.add_argument('--physical-batch-size', type=int, default=4,
                   help='Videos processed simultaneously per forward/backward (default: 4).')
    p.add_argument('--train-size', type=int, default=64,
                   help='Videos per optimizer batch (paper: 64).')
    p.add_argument('--window_size', '--window-size', type=int, default=4)
    p.add_argument('--stride_local_transformer', '--stride-local-transformer', type=int, default=None,
                   help='Window stride (default: window_size//2, i.e. overlapping windows as in the paper).')
    p.add_argument('--lr', type=float, default=2e-5,
                   help='Learning rate (paper: 2e-5).')
    p.add_argument('--lambda-reg', type=float, default=0.3,
                   help='Weight of L_reg in Eq. 9 (paper: 0.3).')
    p.add_argument('--gamma-contrastive', type=float, default=0.0)
    p.add_argument('--top-m', type=int, default=5)
    p.add_argument('--acc-eta', type=float, default=0.5)
    p.add_argument('--acc-tau', '--acc-tau-prime', type=float, default=0.9)
    p.add_argument('--weights-dir', type=Path, default=Path('weights_ucf_crime_revised'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.stride_local_transformer is None:
        args.stride_local_transformer = max(1, args.window_size // 2)
    if args.epochs < 1 or args.train_size < 1 or args.physical_batch_size < 1 or args.window_size < 1 or args.top_m < 1:
        p.error('epochs, train-size, window_size and top-m must be positive')
    if not 1 <= args.stride_local_transformer <= args.window_size:
        p.error('stride_local_transformer must be between 1 and window_size')
    if args.lr <= 0:
        p.error('lr must be positive')
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'cuda' if args.device == 'gpu' else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but CUDA is not available. Use --device cpu.')
    dataset = UCFCrimeFeatureDataset(args.root_features, args.path_list_training)
    loader = DataLoader(dataset, batch_size=args.train_size, shuffle=True,
                        collate_fn=collate_padded, num_workers=0)
    print(f'Dataset: {len(dataset)} videos; batch size: {args.train_size}; '
          f'optimizer steps/epoch: {len(loader)}; device: {device}', flush=True)
    for name, idx in CATEGORY_TO_INDEX.items():
        count = sum(cat == idx for _, cat in dataset.samples)
        if count:
            print(f'  {name}: {count}', flush=True)

    text_class = original.import_block('clip_text_features', 'CLIPTextFeatures')
    text_encoder = text_class(device=device, categories=original.CATEGORIES,
                              attributes=original.ATTRIBUTES).eval()
    with torch.inference_mode():
        text_features = text_encoder()[original.NORMAL_FIRST_ORDER].detach().clone()
    del text_encoder
    if device == 'cuda':
        torch.cuda.empty_cache()
    system = original.LASVADTrainingSystem(
        device=device, text_features=text_features,
        window=args.window_size, stride=args.stride_local_transformer,
        acc_eta=args.acc_eta, acc_tau=args.acc_tau)
    # The paper specifies AdamW, batch size 64, lr=2e-5, and 10 epochs.
    # It does not report AdamW's weight_decay, so PyTorch's default (0.01) is retained.
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.lr)
    best = math.inf
    best_epoch = None
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        metrics = train_epoch(system, loader, optimizer, args.lambda_reg,
                              args.gamma_contrastive, args.top_m, args.physical_batch_size)
        print(f'Epoch {epoch:03d}/{args.epochs} | loss={metrics["total"]:.6f} | '
              f'ags={metrics["ags"]:.5f} fg={metrics["fg"]:.5f} '
              f'aux={metrics["aux"]:.5f} reg={metrics["reg"]:.5f} '
              f'cst={metrics["cst"]:.5f}', flush=True)
        if metrics['total'] < best:
            best, best_epoch = metrics['total'], epoch
            for name, module in system.modules().items():
                module.save(args.weights_dir / f'{name}.pt')
            torch.save({
                'epoch': epoch, 'best_training_loss': best,
                'optimizer_state_dict': optimizer.state_dict(),
                'args': vars(args), 'category_mapping': CATEGORY_TO_INDEX,
                'loss_terms': metrics,
            }, args.weights_dir / 'training_state.pt')
            print(f'  Saved new best training checkpoint (epoch {epoch}) to {args.weights_dir}', flush=True)
    print(f'Best training loss: {best:.6f} (epoch {best_epoch})', flush=True)


if __name__ == '__main__':
    main()
