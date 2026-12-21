# Round 8 • Training and bounce checks on Kaggle

This notebook trains a candidate detector. Studio keeps its current default. No local training is required.

## Files to use

From the project root, run `.\.venv\Scripts\python.exe data_prep\build_round8_notebook.py` to generate the notebook locally. The [original Round 8 notebook](https://github.com/DeepAgre/smart-turf-umpire-studio/blob/61ab69e1c688c072ffc4c06494f3ba1377adf6d5/data_prep/train_ball_round8_kaggle.ipynb) is also available upstream. Keep generated notebooks and training outputs on your own machine.

| Purpose | File |
|---|---|
| Import as a notebook | `data_prep/train_ball_round8_kaggle.ipynb` |
| Upload as a private dataset | A locally prepared `round8_turf.zip` annotation export (not included) |
| Second dataset | [NEW BALL TRACKING v1](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1), YOLOv8 object detection ZIP |

The local ZIP is 2,109,643,075 bytes. It includes the 2,212 original training frames (715 visible, 1,497 explicitly absent), 96 Phoenix validation frames (79 visible, 17 absent), original YOLO26s weights, Round 7 reference, tracker and six short diagnostic clips. You do not need to upload any earlier ZIP or model. Keep it private because it includes your footage. No Roboflow images are bundled.

## Step by step

1. Open the Roboflow link. Sign in if asked. Pick version **1**, select **Download** and **YOLOv8** for object detection. Choose to download a ZIP. Leave the ZIP intact. The published version lists 13,454 training images before filtering. It uses 512×512 images. Colour counts are unknown.
2. In [Kaggle Code](https://www.kaggle.com/code), make a fresh private notebook. Import the local `.ipynb` through **File → Import Notebook** or the upload notebook option. The notebook title inside should say **Round 8**.
3. Attach **round8_turf.zip** through **Add Input → Upload** as a private dataset. Wait for processing. Repeat with the Roboflow ZIP as a second private dataset. If Upload offers individual files instead, create a private dataset from each ZIP, then add both under **Your Datasets**. No manual input paths are needed.
4. Keep **Accelerator → None** while uploading and checking. Enable Internet for package installation. Run sections **1 through 4** only. The first run can take several minutes to verify thousands of files. Check for **TURF VERIFIED 2212 train 96 validation**, **PUBLIC AUDIT**, and the image preview. The upper three rows show public boxes. The lower three show synthetic examples. If many boxes are on other objects, pause and share the preview before spending GPU time.
5. Enable a GPU such as **T4 ×2**. The notebook uses GPU 0. If Kaggle restarts the session, run all cells once from the top. If your variables are still present, continue at **5**. The training function refuses CPU execution.
6. Section **6** trains on accepted public ball images for five epochs from COCO YOLO26s at 960. Section **7** switches to the turf dataset and its training variants at a lower learning rate for up to 25 epochs. Early stopping uses patience 6. Validation stays on Phoenix in both stages. A first ZIP is written when section 7 finishes.
7. Run **8** to compare the app tracker on the same cases with COCO, Round 7 and Round 8. Wait for **COMPARISON COMPLETE**. The ZIP is refreshed with `comparison.json`. If this comparison fails, keep the section 7 ZIP and share the error. Do not rerun training just to retry evaluation.
8. Refresh **Output → /kaggle/working** and download **ball_training_results_round8_….zip**. Verify that it opens and has `weights/best.pt`, `weights/best.training.json`, `turf/results.csv` and, after section 8, `comparison.json`. Then use the power button to stop the draft session. Check active sessions. Avoid starting a second run via **Save & Run All**. Send the entire result ZIP for review.

### If a download or import is blocked

- If the public ZIP is inconvenient, attach only the local ZIP and connect a Kaggle secret named `ROBOFLOW_API_KEY` with your own Roboflow key. Switch `USE_ROBOFLOW_SECRET` to `True` in section 1 with Internet enabled. The API needs export access. No key is needed for the two-ZIP method.
- For an input error check the version and remove older private inputs. The setup supports both mounted directories and ZIP files. Never change the manifest hash to get past an error.
- For a package download error, check Internet. If GPU memory is exhausted, set `batch=2` in section 5 and start a fresh session. The notebook avoids overwriting an incomplete run.
- If the output download stalls, save the current notebook version with existing outputs if available. Check the saved version's Output tab for the ZIP before shutting down. Avoid launching another training job.

## How to judge progress

- Public training keeps only labelled balls. The audit drops oversized, corrupt, duplicate and missing labels and screens for near matches to validation. This check cannot rule out all shared recordings. Public validation and test folders do not enter training.
- Real full frames and hard negatives remain. Extra training crops vary hue, exposure and blur. Synthetic red, pink, orange and white examples use a soft mask inside a human box. Drawn boxes expand with directional blur. Some examples may be unrealistic. Extra grayscale frames around direction changes use human ball boxes only.
- Phoenix measures how many of 79 visible frames have the correct observed centre, allowing four pixels around the human box. Check wrong tracks and false tracks on 17 empty frames too. Interpolation does not count as a hit. Repeated use of Phoenix for early stopping limits what we can conclude.
- The bounce check counts a candidate within two frames and 20 source pixels of each of five saved points. Inspect each time and position error. The sixth check looks for a false turn near the bat at d2 frame 2633. All five saved coordinates exactly match earlier automated estimates, and four come from a recording used in training. These checks measure consistency with prior reviews. They cannot establish independent pixel accuracy. The tolerances are diagnostic choices.
- For a miss, open `comparison.json` and look at `before`, `after` and `near_contact_observations` under the affected contact. Few boxes on one side suggest a tracking gap. A continuous correct track with no candidate points to a problem in the bounce calculation. The clip windows are short, so counts may differ from full recording analysis.
- Before replacing the default, collect fresh sessions with different balls, angles, glare and lighting. Keep whole matches separate. A useful first target is 30 genuine bounces plus 10 full tosses and 10 throws or bat-only turns. Include missed detections. With **Add bounce from video**, mark the ground contact and its source frame. Record full tosses and throws separately even if the app produces no candidate. Track missed bounces, timing error, pixel error, wrong-side calls and false bounces. Keep this set out of tuning.
- A detector learns where the ball is. Bounce timing comes from a sequence of measured positions. Missing frames, blur and bat strikes can still prevent a reliable call. A higher detector score alone is insufficient.

Public source credit goes to [Cricket Ball Tracking DATASET, NEW BALL TRACKING v1](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1), Roboflow Universe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The training procedure filters examples, removes other classes and remaps ball boxes to class 0.
