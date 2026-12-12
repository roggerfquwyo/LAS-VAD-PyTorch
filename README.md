# LAS-VAD-PyTorch

## Overview

This repository provides an unofficial PyTorch implementation of LAS-VAD, introduced in [Weakly Supervised Video Anomaly Detection with Anomaly-Connected Components and Intention](https://arxiv.org/abs/2603.00550) (CVPR 2026).

LAS-VAD incorporates intention-aware representations and anomaly-connected components for weakly supervised video anomaly detection and temporal localization. This repository includes CLIP feature extraction, training, evaluation, and inference on the UCF-Crime dataset.

**Disclaimer:** This is an independent, unofficial implementation and is not affiliated with the original authors. Results may differ from those reported in the original paper.

## 1. Installation

```bash
git clone https://github.com/roggerfquwyo/LAS-VAD-PyTorch.git
cd LAS-VAD-PyTorch
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

## 2. Dataset Preparation

Download the [UCF-Crime dataset](https://www.crcv.ucf.edu/projects/real-world/) and place the videos in the `ucf-crime` directory using the following structure:

```text
ucf-crime/
├── Abuse/
├── Arrest/
├── Arson/
├── Assault/
├── Burglary/
├── Explosion/
├── Fighting/
├── RoadAccidents/
├── Robbery/
├── Shooting/
├── Shoplifting/
├── Stealing/
├── Vandalism/
├── Training_Normal_Videos_Anomaly/
└── Testing_Normal_Videos/
```

Each directory must contain the corresponding video files. The dataset and extracted features are not included in this repository.

## 3. CLIP Feature Extraction

Before training, extract CLIP features from all videos in the dataset. Run the following command from the project root:

```bash
python3 extract_clip_features_dataset.py \
    --folders-txt all_videos_ucf_crime.txt \
    --fps 8 \
    --device gpu \
    --root-path-results ./clip_features_ucf_crime \
    --batch-size 16
```

The argument `--fps 8` indicates that videos are sampled at 8 frames per second before CLIP feature extraction. Extracted features are stored in `clip_features_ucf_crime`, preserving the category structure.

## 4. Training

Once feature extraction is complete, train the model:

```bash
python training_ucf_crime.py \
    --path_list_training Anomaly_Train.txt \
    --root_features ./clip_features_ucf_crime \
    --device gpu \
    --epochs 10 \
    --train-size 64 \
    --physical-batch-size 64 \
    --window_size 16 \
    --stride_local_transformer 8 \
    --lr 2e-5 \
    --lambda-reg 0.3 \
    --gamma-contrastive 1 \
    --top-m 5 \
    --acc-eta 0.5 \
    --acc-tau 0.9 \
    --weights-dir ./weights_ucf_crime
```

Model weights are saved in `weights_ucf_crime`.

### Training Configuration

| Parameter | Value |
|---|---:|
| Sampling FPS | 8 |
| Epochs | 10 |
| Training size | 64 |
| Physical batch size | 64 |
| Local transformer window size | 16 |
| Local transformer stride | 8 |
| Learning rate | 2e-5 |
| Regularization weight | 0.3 |
| Contrastive loss weight | 1.0 |
| Top-m | 5 |
| ACC eta | 0.5 |
| ACC tau | 0.9 |

## 5. Evaluation

### 5.1. Frame-Level ROC-AUC

```bash
python evaluate_ucf_crime_roc.py \
    --annotations ./Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
    --fps 8 \
    --root-features ./clip_features_ucf_crime \
    --weights-dir ./weights_ucf_crime \
    --output-dir ./results/evaluation \
    --device gpu \
    --show-plot
```

The following ROC curve was obtained using this implementation:

<p align="center">
  <img src="results/evaluation/roc_curve.png" width="700" alt="Frame-level ROC curve">
</p>

### 5.2. Fine-Grained Temporal Localization (mAP)

Compute mean average precision at different temporal Intersection over Union (tIoU) thresholds, following Table 4 of the original paper:

```bash
python evaluate_ucf_crime_map.py \
    --annotations Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
    --fps 8 \
    --original-fps 30 \
    --root-features ./clip_features_ucf_crime \
    --weights-dir ./weights_ucf_crime \
    --device gpu
```

| Method | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | AVG |
|---|---:|---:|---:|---:|---:|---:|
| LAS-VAD (this implementation) | 11.74 | 7.33 | 3.12 | 2.10 | 0.81 | 5.02 |

All values are percentages. The numerical results are available in [map.csv](results/evaluation_map/map.csv).

## 6. Inference

Obtain anomaly scores for an individual test video. Note that the input is the previously extracted CLIP features, not the original video file.

```bash
python inference_ucf_crime.py \
    --input ./clip_features_ucf_crime/Explosion/Explosion008_x264.pt \
    --weights-dir ./weights_ucf_crime \
    --output ./results/Explosion008_scores.pt \
    --device gpu \
    --show-plot
```

The resulting anomaly scores are saved as a PyTorch tensor.

## 7. Anomaly Score Visualization

```bash
python plot_pt.py results/Explosion008_scores.pt
```

The temporal interpretation of the scores must account for the feature extraction sampling rate of 8 FPS.

The example anomaly score tensor is available in [Explosion008_scores.pt](results/Explosion008_scores.pt).

To generate a PNG visualization for the README, assuming one score per sampled frame, run:

```bash
python - <<'PY'
import torch
import numpy as np
import matplotlib.pyplot as plt

scores = torch.load('results/Explosion008_scores.pt', map_location='cpu', weights_only=True)
scores = scores.detach().numpy().flatten()
time = np.arange(len(scores)) / 8
plt.figure(figsize=(12, 4))
plt.plot(time, scores, linewidth=1.8)
plt.xlabel('Time (seconds)')
plt.ylabel('Anomaly score')
plt.title('Anomaly Scores - Explosion008_x264')
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig('results/Explosion008_scores.png', dpi=300)
PY
```

<!-- Uncomment after generating and committing the PNG:
![Predicted anomaly scores for Explosion008_x264](results/Explosion008_scores.png)
-->

## 8. Reference

**Weakly Supervised Video Anomaly Detection with Anomaly-Connected Components and Intention.** CVPR 2026.

- [Original paper (CVPR)](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Weakly_Supervised_Video_Anomaly_Detection_with_Anomaly-Connected_Components_and_Intention_CVPR_2026_paper.pdf)
- [arXiv](https://arxiv.org/abs/2603.00550)

Please cite the original paper when using this implementation in academic research.

## Author

**Roger Figueroa Quintero**  
University of Wyoming

## License

This implementation is released under the MIT License. You are free to use, modify, and distribute this software subject to the terms of the license. See [LICENSE](LICENSE) for details.

The UCF-Crime dataset and third-party models remain subject to their respective licenses and terms of use.
