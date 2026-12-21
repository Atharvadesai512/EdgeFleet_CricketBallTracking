# Round 8 Kaggle result and Studio candidate

The returned `ball_training_results_round8_9ffa12d2.zip` was imported on 15 December 2026 to `results/ball_training/round8_20261215/`. The archive passed its ZIP CRC check. The extracted `weights/best.pt` SHA-256 is `8dfc94b81ed115f6f6ebf674b7e5602fb85d1c95e23da8d180ec13b76923ab14`, matching its training lineage. The archive in Downloads is retained. The checkpoint loads as a one-class `sports ball` YOLO detector.

The public stage ran for five epochs. The turf stage ran for 16 of 25 planned epochs and saved best and last weights, training logs, a public-data audit, preview, lineage, and matched comparison. Its local training package contained 2,212 original training frames and 96 Phoenix validation frames. The accepted public export contributed 10,840 training images after filtering. Synthetic colour and blur examples were generated only for training.

## Recorded results

The turf training log's highest validation mAP50 was at epoch 10: precision **0.634**, recall **0.532**, mAP50 **0.571**, mAP50–95 **0.185**. These are detector metrics on the reused Phoenix validation set, at the training framework's evaluation settings. They are not bounce accuracy or an estimate of performance on unseen grounds.

The Kaggle comparison used the same frozen Studio tracker, 960-pixel input, confidence 0.10, any-colour mode, and the same Phoenix source frames for each checkpoint. An observed ball centre counts as correct when it is inside the human box plus four source pixels. Estimated positions do not count.

| Checkpoint | Correct observed / 79 ball frames | Incorrect observed | Ball-absent frames with a false track / 17 | Saved contacts within 2 frames and 20 px / 5 |
| --- | ---: | ---: | ---: | ---: |
| Original COCO YOLO26s | 41 | 0 | 0 | 5 |
| Round 7 | 36 | 0 | 0 | 5 |
| Round 8 | **67** | **2** | **2** | 5 |

Round 8 improved measured ball-frame coverage from 41/79 (52%) to 67/79 (85%) on Phoenix, with two incorrect observed frames and two false tracks on the 17 ball-absent frames. All three models matched the five saved contact references. Those references are earlier automated estimates rather than independent human ground truth, and four involve a recording used in training. The comparison therefore does **not** establish better bounce accuracy or reliable no-ball calls. Phoenix was used repeatedly for model selection, which further limits generalization claims.

## Decision

Round 8 is available in Studio as **YOLO26s · Round 8 colours (candidate)**. The default remains **YOLO26s · COCO sports-ball base**. The archive itself marks `promotion_allowed: false`. Test Round 8 and COCO on the same fresh, untouched clips from multiple angles, lighting conditions, and ball colours. Include ball-absent frames, full tosses, and fielder throws. Manually mark true bounce frame and contact pixel before measuring timing error, position error, false bounces, and wrong-side decisions. The detector alone cannot guarantee bounce localization.

Source records: `results/ball_training/round8_20261215/comparison.json`, `turf/results.csv`, `public_audit.json`, and `weights/best.training.json`. The public data source was [NEW BALL TRACKING v1 on Roboflow Universe](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1), listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
