# Phase 3 cached Kalman search: development result

The definitions and full-frame oracle ceilings are in
`phase3_baseline_reconciliation.md`. This experiment used the saved Phoenix
candidate cache, not new model training or fresh inference. It evaluated 60
fixed-seed configurations of a four-state constant-velocity Kalman filter
with Mahalanobis gating, size consistency, candidate confidence, and a beam
of 1, 3, 5 or 8 hypotheses. It reports causal frame-by-frame selections
separately from an offline best hypothesis. Predicted positions during gaps
are never scored as observed detections. No ground truth enters association.

Artifacts: `data_prep/cached_kalman_search.py` and
`results/ball_training/cached_kalman_search_v3_20261209/` (`trials.csv`,
`best_config.json`, `best_observations.jsonl`, `best_diagnostic.mp4`).
The diagnostic video draws ground truth in white and measured COCO/Stage 2
boxes in distinct colours; it draws nothing during unobserved gaps.

| Development run | Correct observed / 79 | Incorrect observed | Track-birth switches | Mean error on correct observations |
| --- | ---: | ---: | ---: | ---: |
| Existing complete COCO tracker | 41 | 0 | Not measured here | Not measured here |
| Existing complete Stage 2 tracker | 32 | 0 | Not measured here | Not measured here |
| Best cached COCO-only causal trial | 50 | 0 | 3 | 3.44 px |
| Best cached Stage 2-only causal trial | 30 | 0 | 1 | 2.61 px |
| Best cached hybrid causal trial (#36) | **56** | **0** | **0** | **3.39 px** |

The best hybrid configuration uses full-frame cached candidates from both
models, initialization confidence 0.10, continuation confidence 0.01,
maximum 10 candidates, process-noise multiplier 10, measurement noise 64
pixel-squared, Mahalanobis-squared gate 9.21, maximum 12 missed frames,
maximum log-area change 1.8, beam width 3 and confidence weight 0.5.
Of its 56 measured positions, 45 come from COCO and 11 from Stage 2.
This is 70.9% observed coverage on one *development* flight. It is below
the 62/79 full-frame union oracle ceiling at confidence 0.01.

This is a promising experiment, **not a production gain**. The configuration
was selected on the same Phoenix recording used to report its score. The
existing complete tracker uses crop recovery, appearance filtering and its
own path confirmation, whereas this experiment replays post-NMS full-frame
boxes. A matched complete-video run and a new independent recording are
required before replacing the app tracker. The hybrid also runs both models:
cached CPU prediction averaged about 0.64 seconds/frame for both together,
excluding video decoding/encoding, versus roughly 0.36 for COCO alone.

NMS tuning, 1280/1536 inference, adaptive ROI, constant-acceleration models,
bounce accuracy and decision accuracy remain unmeasured. Post-NMS cached
boxes cannot support NMS experiments. Human-reviewed release, bounce and
bat-contact labels are still absent. No model or production settings were
changed.
