"""Export the Kaggle notebook from readable Python cells, without running training."""
import json
from pathlib import Path

folder=Path(__file__).resolve().parent
sections={
    'setup':"""# Smart Turf Umpire · Round 8
**Goal** Improve ball detection through colour, motion blur and direction changes. Treat the result as a candidate until it passes an independent turf test.

### 1 · Attach two private inputs
- Upload **round8_turf.zip**. It contains the locked Round 7 snapshot, baseline weights and six small review clips. Leave its files together.
- Attach **NEW BALL TRACKING v1**, exported as a YOLOv8 detection ZIP from [Cricket Ball Tracking DATASET on Roboflow](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1). CC BY 4.0. Only the training split will be filtered, deduplicated and remapped. No class ID edits are needed.
- Alternatively, omit the public ZIP, connect a Kaggle secret called ROBOFLOW_API_KEY and set USE_ROBOFLOW_SECRET to True below. Never paste your private key in a cell.

Use a fresh private Kaggle notebook with Internet. Start with GPU off for a quota-free GPU preflight. Run through section 4, inspect the preview, then enable the GPU. If the session restarts, run from the beginning. Run this setup cell only once per attempt. It creates a new output folder.""",
    'dependencies':"""### 2 · Install dependencies
This uses the same Ultralytics release as the working Round 7 environment. If installation fails, check Internet before starting a GPU session.""",
    'public':"""### 3 · Audit public images
Only the public training folder is read for training. This skips unlabelled images, non-ball classes, invalid or oversized boxes and exact duplicates. A visual similarity check screens for copies of Phoenix frames. It cannot identify every overlapping recording.""",
    'turf':"""### 4 · Inspect the training preview
The upper half shows public labels. The lower half shows synthetic colour and blur examples. Stop before training if the boxes often miss the ball. Only the original 96 Phoenix frames are used for validation. These are reused development data.""",
    'train_config':"""### 5 · GPU check
Select a GPU. After any session restart, rerun sections 1–4 first. Only GPU 0 is used. The settings target a T4. If you get a CUDA out-of-memory error, use batch=2 and restart in a fresh session.""",
    'stage1':"""### 6 · Learn from public cricket frames
Start from the original COCO YOLO26s weights. Use five epochs at 960 pixels. Validation stays on turf. This stage does not mix public frames into the final turf training set.""",
    'stage2':"""### 7 · Fine-tune on turf
Use the best Stage 1 checkpoint with a lower learning rate, up to 25 epochs and early stopping. The ZIP is created here so a comparison failure does not lose the weights. The training curves are detector metrics. They cannot establish bounce accuracy.""",
    'comparison':"""### 8 · Compare COCO, Round 7 and Round 8
Run the same tracker on all three with Any colour, image size 960 and confidence 0.10. Check measured centre hits within the Phoenix boxes plus four pixels. Then check the five reviewed contacts within two frames and 20 source pixels, plus a known bat turn. Errors are relative to review points, not physical ground truth. These examples are a diagnostic, not a final test.

Wait for **COMPARISON COMPLETE**. Download the updated **ball_training_results_round8_…zip** from Outputs, verify the download, then stop the GPU session. Avoid starting another full run to save a version."""
}
cells=[]
for block in (folder/'round8_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]:
    name,code=block.split('\n',1)
    compile(code,name,'exec')
    cells.append(dict(cell_type='markdown',id='guide-'+name,metadata={},source=sections[name].splitlines(True)))
    cells.append(dict(cell_type='code',id='run-'+name,metadata={},source=code.splitlines(True),execution_count=None,outputs=[]))
assert len(cells)==2*len(sections)
notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
(folder/'train_ball_round8_kaggle.ipynb').write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
