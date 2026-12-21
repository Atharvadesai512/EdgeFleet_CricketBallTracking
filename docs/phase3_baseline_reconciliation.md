# Phase 3 baseline reconciliation

The Phoenix development set is source frames 1944–2039 (96 frames, 79 with a
visible ball). The cached full-frame study and complete tracker used the same
source video and frozen annotations, but measured different events.

| At confidence 0.10 | COCO | Stage 2 |
| --- | ---: | ---: |
| Full-frame cached detections, IoU at least 0.5 | 17/79 | 22/79 |
| Full-frame cached detections, center inside label plus 4 pixels | 38/79 | 24/79 |
| Complete tracker, correct *observed* primary-path center | 41/79 | 32/79 |

The larger boxes around tiny balls can center correctly without attaining IoU
0.5. The complete tracker also performs high-resolution focused crop searches
and retrospective recovery, so it can add observations missing from a
full-frame-only cache. The complete-tracker score excludes interpolated
positions. Its COCO reference and this cache use the same checkpoint, 960
input and original source frames; the cache starts inference at confidence
0.01 with NMS IoU 0.7, so exact box counts may differ from the earlier GPU
report. Do not compare these three rows as if they were one metric.

## Candidate availability upper bound

The following counts require a post-NMS full-frame candidate center inside
the ground-truth box plus four pixels. They are an *oracle ceiling* for a
tracker restricted to these cached candidates, not an achieved tracker score.
Selecting the right candidate would require rejecting numerous false boxes.

| Confidence floor | COCO | Stage 2 | Either model |
| ---: | ---: | ---: | ---: |
| 0.01 | 56/79 | 43/79 | 62/79 |
| 0.03 | 44/79 | 34/79 | 49/79 |
| 0.05 | 40/79 | 30/79 | 46/79 |
| 0.10 | 38/79 | 24/79 | 39/79 |

At 0.01, a perfect selector could reach 62/79 from the cached full-frame
union. At 0.10 the union ceiling is 39/79, below the existing COCO tracker
because that tracker uses extra crop detections. This establishes that a
cached full-frame experiment alone cannot fairly replace the complete
tracker or evaluate ROI policies. The candidate cache contains post-NMS
output; NMS IoU experiments require fresh model inference.

The unified protocol for subsequent comparisons is: identical frozen source
frames, source-coordinate boxes, measured primary-path positions only, center
inside the annotation box plus four pixels for tracking coverage, IoU 0.5
reported separately for detection, false observations on both positive and
negative frames, and end-to-end runtime reported separately from detector
inference. Phoenix remains development validation.
