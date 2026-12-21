"""Three consecutive exposures in, current ball centre and diameter out."""

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CHECKPOINT = Path("results/motion_net_01/flight.pt")


def candidate_id():
    from .annotation_store import source_key
    from .learning import read

    meta = read(CHECKPOINT.with_suffix(".json"), {})
    if (
        CHECKPOINT.is_file()
        and meta.get("version") == 1
        and source_key(CHECKPOINT) == meta.get("sha256")
    ):
        return meta["sha256"]
    return None


def load_candidate(expected, device, shape):
    if not expected:
        return None
    if candidate_id() != expected:
        raise ValueError("The three-frame detector changed. Reload the dashboard.")
    target = (
        f"cuda:{device}"
        if str(device).isdigit() and torch.cuda.is_available()
        else "cpu"
        if str(device).isdigit()
        else device
    )
    net = FlightDetector(CHECKPOINT, target)
    net.detect(
        np.zeros((160, 160, 3), np.uint8), scale=min(1.0, net.long_side / max(shape))
    )
    return net


def flight_net():
    layers = []
    channels = 3
    for width, stride in [(16, 2), (24, 2), (32, 1), (32, 1), (32, 1), (24, 1)]:
        layers.extend(
            [
                nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                nn.BatchNorm2d(width),
                nn.SiLU(),
            ]
        )
        channels = width
    layers.append(nn.Conv2d(channels, 2, 1))
    nn.init.constant_(layers[-1].bias, -2)
    return nn.Sequential(*layers)


def inputs(gray):
    """Use current texture and two signed differences, preserving motion polarity."""
    current = gray[:, 2:]
    return torch.cat(((current - 0.5) * 2, (current - gray[:, :2]) * 4), 1)


class FlightDetector:
    """Inference uses the previous two exposures, never a future frame."""

    def __init__(self, path, device="cpu", long_side=1536):
        self.net = flight_net()
        self.net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.net.to(
            self.device, dtype=self.dtype, memory_format=torch.channels_last
        ).eval()
        self.long_side = long_side
        self.replay = None
        self.capture = self.device.type == "cuda"

    def _forward(self, im):
        gray = im.permute(2, 0, 1)[None].to(self.dtype) / 255.0
        pred = self.net(inputs(gray))
        score = pred[:, :1].sigmoid()
        maxima = score == nn.functional.max_pool2d(score, 5, 1, 2)
        scores, ids = (score * maxima).flatten().topk(min(12, score.numel()))
        y, x = ids // score.shape[-1], ids % score.shape[-1]
        sizes = 8 * pred[0, 1, y, x].exp()
        return torch.stack((x * 4, y * 4, scores, sizes), 1).float()

    def _peaks(self, im):
        # One graph per tracking session, only for the fixed recovery crop.
        if self.capture and max(im.shape[:2]) <= 160:
            self.capture = False
            try:
                with torch.cuda.device(self.device):
                    stream = torch.cuda.Stream(device=self.device)
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._forward(im)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            graph, stream=stream, capture_error_mode="thread_local"
                        ):
                            result = self._forward(im)
                    torch.cuda.current_stream().wait_stream(stream)
                    self.replay = graph, im, result
            except (RuntimeError, AttributeError):
                logging.getLogger(__name__).warning(
                    "Using direct motion inference", exc_info=True
                )
        if self.replay is not None and im.shape == self.replay[1].shape:
            graph, buffer, result = self.replay
            buffer.copy_(im)
            graph.replay()
            return result
        return self._forward(im)

    @torch.inference_mode()
    def detect(self, triplet, threshold=0.3, *, scale=None):
        from .detector import Detection

        h, w = triplet.shape[:2]
        if scale is None:
            scale = min(1.0, self.long_side / max(w, h))
        im = (
            cv2.resize(
                triplet, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
            )
            if scale < 1
            else triplet
        )
        peaks = self._peaks(torch.as_tensor(im, device=self.device)).cpu().numpy()
        boxes = []
        for x, y, conf, d in peaks.tolist():
            if conf < threshold or not 2 <= d <= 28:
                continue
            x, y = (x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5
            r = d / (2 * scale)
            if r <= x < w - r and r <= y < h - r:
                boxes.append(Detection(x - r, y - r, x + r, y + r, conf))
        return boxes

    def recover(self, images, proposals, search, predicted=None):
        """Require a heatmap peak and independent high-resolution YOLO confirmation.

        Spend at most one YOLO crop. A weak proposal only chooses a window.
        During a dropout a measured track can supply that window on its own.
        """
        from .ball_appearance import rejection_reason
        from .ball_search import crop_bounds

        current = images[-1]
        h, w = current.shape[:2]
        windows = []
        if predicted is not None and np.isfinite(predicted).all():
            windows.append((predicted, 48))
        for d in proposals:
            if (
                d.conf < 0.10
                and 3 <= min(d.width, d.height) <= 48
                and max(d.width, d.height) < 70
            ):
                windows.append((d.center, max(8, d.width)))
        if not windows:
            return None
        scale = min(1.0, self.long_side / max(w, h))
        best = None
        for center, radius in windows[:2]:
            x, y, r, b = crop_bounds(center, 160, w, h)
            if not (x <= center[0] < r and y <= center[1] < b):
                continue
            gray = [
                cv2.cvtColor(im[y:b, x:r], cv2.COLOR_BGR2GRAY)
                if im.ndim == 3
                else im[y:b, x:r]
                for im in images
            ]
            stack = cv2.merge(gray)
            search.stats["flight_windows"] += 1
            for peak in self.detect(stack, 0.27, scale=scale):
                point = peak.center + [x, y]
                if np.linalg.norm(point - center) <= radius and (
                    best is None or peak.conf > best[0]
                ):
                    best = (peak.conf, point, peak.width)
        if best is None:
            return None
        _, point, size = best
        search.stats["flight_checks"] += 1
        for d in search._crop(current, point, 272):
            if (
                d.conf >= 0.12
                and np.linalg.norm(d.center - point) <= max(7, size * 0.65)
                and 0.4 <= d.width / size <= 2.5
                and not rejection_reason(current, d, search.color_mode)
            ):
                search.stats["flight_recovered"] += 1
                return d
        return None
