"""Extract per-frame CLIP visual embeddings from an MP4 video.

Dependencies:
    pip install torch transformers pillow opencv-python numpy

The default CLIP model produces a 512-dimensional projected image embedding.
"""
from __future__ import annotations


from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPVisualFeatureExtractor:
    def __init__(
        self,
        device: str = "cpu",
        model_name: str = "openai/clip-vit-base-patch16",
        sample_fps: float = 8,
        batch_size: int = 16,
    ) -> None:
        """Load CLIP once for reuse across videos.

        Args:
            device: 'cpu', 'gpu', or 'cuda' (also accepts 'cuda:0').
            model_name: Hugging Face CLIP checkpoint.
            sample_fps: Number of video frames sampled per second.
            batch_size: Number of frames per CLIP inference batch.
        """
        if sample_fps <= 0:
            raise ValueError("sample_fps must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        device = str(device).lower()
        if device == "gpu":
            device = "cuda"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        self.device = torch.device(device)
        self.sample_fps = float(sample_fps)
        self.batch_size = int(batch_size)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.feature_dim = int(self.model.config.projection_dim)

    @torch.inference_mode()
    def _encode_batch(self, images: list[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        # Explicitly apply CLIP's learned visual projection. This avoids
        # version-dependent get_image_features() return types and ensures D=512.
        vision_outputs = self.model.vision_model(pixel_values=pixel_values)
        pooled = vision_outputs.pooler_output
        features = self.model.visual_projection(pooled)
        if features.shape[-1] != self.feature_dim:
            raise RuntimeError(
                f"Expected projected dimension {self.feature_dim}, "
                f"got {features.shape[-1]}"
            )
        #return F.normalize(features.float(), p=2, dim=-1)
        return features.float()

    @torch.inference_mode()
    def extract_clip_representation(
        self, path_video_mp4: Union[str, Path], add_batch_dim: bool = False
    ) -> torch.Tensor:
        """Return a CLIP feature tensor for sampled frames in temporal order.

        Args:
            path_video_mp4: Path to the video.
            add_batch_dim: If True, output shape (1, T, D); else (T, D).

        Returns:
            Float32 tensor on self.device. Features are CLIP projected image
            embeddings (NOT L2-normalized; the normalization line is disabled). T depends on duration and sample_fps.

        Raises:
            FileNotFoundError: Video path does not exist.
            ValueError: Video cannot be opened or has no decodable frames.
        """
        path = Path(path_video_mp4)
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open video: {path}")

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(source_fps) or source_fps <= 0:
            capture.release()
            raise ValueError("Video FPS is unavailable; cannot sample by time")

        # Read sequentially (robust for typical MP4 codecs), selecting frames
        # nearest the requested sampling times. No duplicate frames when the
        # requested sample rate exceeds the source frame rate.
        pending: list[Image.Image] = []
        chunks: list[torch.Tensor] = []
        frame_idx = 0
        next_sample_time = 0.0
        sample_interval = 1.0 / self.sample_fps
        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                time_seconds = frame_idx / source_fps
                frame_idx += 1
                if time_seconds + 0.5 / source_fps < next_sample_time:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pending.append(Image.fromarray(frame_rgb))
                # Skip sample timestamps that have already passed.
                while next_sample_time <= time_seconds + 0.5 / source_fps:
                    next_sample_time += sample_interval
                if len(pending) >= self.batch_size:
                    chunks.append(self._encode_batch(pending))
                    pending.clear()
            if pending:
                chunks.append(self._encode_batch(pending))
        finally:
            capture.release()

        if not chunks:
            raise ValueError(f"No decodable frames found in: {path}")
        features = torch.cat(chunks, dim=0)
        return features.unsqueeze(0) if add_batch_dim else features


def main() -> None:
    video_path = "./data/test_video.mp4"
    device = "gpu" if torch.cuda.is_available() else "cpu"
    extractor = CLIPVisualFeatureExtractor(device=device)

    print(f"Device: {extractor.device}")
    print(f"Video: {video_path}")
    features = extractor.extract_clip_representation(video_path)
    print(f"CLIP features shape (T, D): {tuple(features.shape)}")
    print(f"Feature dtype: {features.dtype}")
    print(f"Feature device: {features.device}")
    print(f"First feature, first 8 values: {features[0, :8]}")

    batched_features = features.unsqueeze(0)
    print(f"With batch dimension (N, T, D): {tuple(batched_features.shape)}")
    assert features.ndim == 2
    assert features.shape[1] == extractor.feature_dim
    assert torch.isfinite(features).all()
    print("Test passed.")


if __name__ == "__main__":
    main()
