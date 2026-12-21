# Round 8 on a Windows NVIDIA laptop

Use this private package on a trusted Windows 10 or 11 x64 laptop. The package contains original footage, annotated images and model weights. Agree on how to handle those files with the laptop owner. For a shared device, use a temporary Roboflow key and revoke it after preparation. You can avoid entering a key on this laptop by using the manual public ZIP option below.

## 1. Set up once

Plug in the laptop. Use a ventilated surface, keep it awake and close GPU-heavy apps. I recommend at least 30 GB free on the training drive plus room on the system drive for Python and temporary downloads. Install the current NVIDIA laptop driver and 64-bit Python 3.11 with the Windows launcher if needed.

https://www.nvidia.com/en-us/drivers/
https://www.python.org/downloads/windows/

Copy Round8_Windows.zip to the laptop and use Extract All. Choose a short writable local folder, for example D:\Turf8. Leave the inner round8_turf.zip compressed. Open the folder containing train.py in Explorer, click the address bar, type powershell and press Enter. Run each command separately. Stop if any command fails.

    nvidia-smi
    py -3.11 --version
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install ultralytics==8.4.227 requests pyyaml
    .\.venv\Scripts\python.exe train.py check

Verify GPU OK and the RTX 5050 name. This tests actual CUDA operations including torchvision NMS. The CUDA version in nvidia-smi may differ from the PyTorch wheel. If the test fails, check the driver and the Python environment before preparing anything. Do not copy a virtual environment from another PC.

PyTorch wheel selection follows https://pytorch.org/get-started/previous-versions/

## 2. Prepare the dataset

    .\.venv\Scripts\python.exe train.py prepare

Enter a Roboflow private API key at the hidden prompt and press Enter. Nothing will appear while typing. The script sends the key to api.roboflow.com in an authorization header. It does not write the key into the script, dataset or results. Never send a key over chat. If using the clipboard, clear any clipboard history containing the key. Revoke temporary access after PREPARED. Training and comparison do not need the key.

Alternative without a key on the laptop. Download the YOLOv8 object detection ZIP for NEW BALL TRACKING version 1 and put it beside train.py as public.zip before running prepare. The download is skipped if public.zip already exists.

https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1
Credit to Cricket Ball Tracking DATASET, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
The recipe filters the public training split and remaps ball labels to class zero.

Expect TURF VERIFIED 2212 train 96 validation, PUBLIC AUDIT and PREPARED. Open training\preview.jpg. Public labels are above the synthetic examples. Pause if many boxes miss the ball. The filtering step requires at least 500 accepted public images. Keep this folder in place after preparation because the training list uses absolute paths.

## 3. Train

    .\.venv\Scripts\python.exe train.py train

Only run one copy at a time. Keep the laptop connected to power. The default is GPU 0, batch 2, 960 pixels, zero data-loader subprocesses. Public training starts from COCO YOLO26s for five epochs. Turf fine-tuning uses the best public checkpoint for up to 25 epochs with early stopping. Only the 96 Phoenix frames are used for validation. Keep Internet available for first-run dependencies.

If interrupted, reopen PowerShell in the same folder and run the train command again. Completed stages are skipped. An unfinished stage resumes from a usable last.pt. If no epoch was saved the partial folder is retained and that stage starts again. If CUDA runs out of memory, close GPU-heavy apps and use the following command instead.

    .\.venv\Scripts\python.exe train.py train --batch 1

## 4. Bring the results back

Wait for COMPARISON COMPLETE. Copy ball_training_results_round8_*.zip from beside train.py to your own machine. Check that the ZIP opens and contains weights/best.pt, weights/best.training.json, turf/results.csv and comparison.json. A first ZIP is saved before comparison. If evaluation fails, keep that ZIP and the error text. Repeat the train command to retry comparison after fixing the issue. Keep the working folder until you verify the result.

The report compares COCO, Round 7 and Round 8. Five contact checks use previously accepted automatic points and one checks a false bat turn. These tests measure consistency. Check new, independently marked bounces and full tosses before replacing the app model.
