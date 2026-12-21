"""Replay the fixed-shape forward pass of a YOLO detector.

Keep the detector's input resolution and Ultralytics' letterbox and box
scaling. Live capture can use FP16 convolutions. Always use FP32 for NMS
and box coordinates. Each frame and crop gets a fresh inference.
"""
from __future__ import annotations

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes


def single_class_boxes(output, conf, shape, source_shape):
    """Postprocess one [cx,cy,w,h,score] head with a single GPU transfer.

    Moving the small head once avoids synchronizing for a mask, nonzero
    indices, each suppression step and the final list on the GPU.
    """
    values = output[0].cpu().numpy()
    keep = np.flatnonzero(values[4] > conf)
    if not len(keep):
        return []
    if len(keep) > 512:
        return None  # use the general kernel on dense outputs
    keep = keep[np.argsort(-values[4, keep], kind="stable")]
    rows = values[:, keep].T.copy()
    half = rows[:, 2:4]*.5
    rows[:, 2:4] = rows[:, :2]+half
    rows[:, :2] -= half
    areas = (rows[:, 2]-rows[:, 0])*(rows[:, 3]-rows[:, 1])
    order = np.arange(len(rows))
    selected = []
    while len(order):
        i, order = order[0], order[1:]
        selected.append(i)
        if not len(order) or len(selected) == 300:
            break
        overlap = np.minimum(rows[i, 2:4], rows[order, 2:4])-np.maximum(rows[i, :2], rows[order, :2])
        intersection = np.maximum(overlap, 0).prod(axis=1)
        order = order[intersection <= .5*(areas[i]+areas[order]-intersection)]
    result = rows[selected]
    scale_boxes(shape, result[:, :4], source_shape)
    return result.tolist()


class GpuReplay:
    def __init__(self, model, device, live=False):
        self.device = torch.device("cuda", int(device))
        self.model = model.to(self.device).eval().fuse(verbose=False)
        self.half = live and torch.cuda.get_device_capability(self.device)[0] >= 7
        if self.half:
            self.model.half()
        self.stride = int(self.model.stride.max())
        self.graphs = {}

    def _forward(self, tensor):
        result = self.model(tensor.half() if self.half else tensor)
        return (result[0] if isinstance(result, tuple) else result).float()

    def _capture(self, tensor):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                prediction = self._forward(tensor)
            if prediction.ndim != 3:
                raise ValueError("Expected YOLO detections")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                output = self._forward(tensor)
        torch.cuda.current_stream().wait_stream(stream)
        # The Detect head replaces these tensors on input size changes.
        # Graph replay requires their original storage to remain allocated.
        head = self.model.model[-1]
        return graph, tensor, output, head.anchors, head.strides

    @torch.inference_mode()
    def detect(self, frame, size, conf, classes):
        with torch.cuda.device(self.device):
            image = LetterBox((size, size), auto=True, stride=self.stride)(image=frame)
            pixels = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
            tensor = pixels.permute(2, 0, 1).unsqueeze(0).flip(1).contiguous().float().div_(255)
            shape = tuple(tensor.shape)
            if shape not in self.graphs and len(self.graphs) < 3:
                self.graphs[shape] = self._capture(tensor)
            if shape in self.graphs:
                graph, inputs, output, *_ = self.graphs[shape]
                inputs.copy_(tensor)
                graph.replay()
            else:
                output = self._forward(tensor)
            if (output.shape[:2] == (1, 5) and output.shape[-1] > 6
                    and (classes is None or list(classes) == [0])):
                rows = single_class_boxes(output, conf, image.shape[:2], frame.shape)
                if rows is not None:
                    return rows
            rows = non_max_suppression(output, conf, 0.5, classes)[0]
            scale_boxes(image.shape[:2], rows[:, :4], frame.shape)
            return rows[:, :5].tolist()
