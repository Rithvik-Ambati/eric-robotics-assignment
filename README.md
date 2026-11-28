# NavDet: object detection and distance estimation for robot navigation

Detects **cones, barriers and stop signs**, estimates how far each one is from
the camera using geometry, labels them like `Cone, 6.2m`, and compares edge
optimisations on CPU and GPU. A local web dashboard shows all of it.

**Author:** Sai Rithvik Ambati ·
[sai.rithvik.ambati@gmail.com](mailto:sai.rithvik.ambati@gmail.com) ·
[+91-8668471947](tel:+918668471947) ·
[github.com/Rithvik-Ambati](https://github.com/Rithvik-Ambati)

![Detected barriers and cones, each labelled with its estimated distance](docs/example.jpg)

<sub>Model output on two ROADWork validation frames (ODC-By, see
[credits](assets/samples/CREDITS.md)), camera pitch −4.5° from the horizon
calibration below. The distances are estimates and have no measured ground
truth.</sub>

## At a glance

| Question | Measured answer |
|---|---|
| Detection accuracy | mAP50 0.649, mAP50-95 0.435 over the three classes |
| Speed on CPU (i5-9300H) | 20.1 FPS in PyTorch, **32.8 FPS** with OpenVINO INT8 |
| Speed on GPU (GTX 1650) | 63.0 FPS |
| Cost of that INT8 speed-up | mAP50 0.649 → 0.645, file 5.4 MB → 3.3 MB |
| Weakest point | barriers: only about two in five are found |
| Distance accuracy | **not validated** against ground truth; see [Distance](#distance) |

## Quick start

Python 3.12 is recommended. The trained models are in `weights/`, so no
dataset or training is needed to try the project.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_dashboard.py         # opens http://127.0.0.1:8000
```

For GPU support install the CUDA build of PyTorch before `requirements.txt`:

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

Command line instead of the dashboard:

```bash
python scripts/demo.py assets/samples --out outputs --pitch -4.5 --interval --bev
python scripts/demo.py path/to/video.mp4 --out outputs --hfov 70 --height 1.4
python -m pytest -q
```

`--pitch -4.5` is the calibrated horizon of the ROADWork samples.

## Hands-on demo

A second dashboard lets you drive the system yourself: **the "Hands-on demo"
button in the dashboard, or <http://127.0.0.1:8000/demo/>.**

* Use a sample, your own image or video, or a live camera.
* See each object labelled with its distance, a top-down map and a **STOP / SLOW /
  CLEAR** decision for the robot's path.
* Change the camera, the path width and the stop distance, and watch the result
  update.

The model runs inside the browser, so your files stay on your device. The page is
made of static files and can also be hosted with GitHub Pages (repository
*Settings → Pages → Deploy from a branch → `main`, `/ (root)`*). It downloads
ONNX Runtime Web from the jsDelivr network, so it needs an internet connection.

On the test laptop the model took about 0.1–0.25 s per frame with WebGPU and
0.3–0.4 s with WebAssembly on the CPU, slower than the native formats below. On
the nine samples it found all 37 objects that the Python pipeline reports, with
distances within 0.2 m, and one additional low-confidence cone. The live camera
mode has not been tested.

## The analysis dashboard

| Tab | What an evaluator can do |
|---|---|
| Live demo | run a sample or an upload, change camera parameters, hover a detection to see it in the bird's-eye view |
| Compare models | run one image through every format and see latency and distance before and after quantization |
| Video tracking | upload a clip to get track IDs, optical-flow trails and time to collision |
| Edge benchmarks | FPS on CPU and GPU, size, latency, mAP, resolution sweep, pruning |
| Accuracy & distance | per-class AP, training data and curves, horizon calibration, simulated distance error |
| How it works | formulas, priors and limits |

## Assignment checklist

| Requirement | Where |
|---|---|
| Detect cones, barriers, stop signs | `scripts/train.py`, `weights/navdet_yolo26n.pt` |
| BDD100K and other datasets | `scripts/download_data.py`, `scripts/build_dataset.py` |
| Transfer learning | COCO-pretrained YOLO26n fine-tuned in three rounds |
| Clean, modular code | `navdet/` library, thin `scripts/` and `dashboard/` |
| Distance from geometry | `navdet/geometry/` |
| `Cone, 1.5m` annotations | `navdet/annotate.py` |
| Quantization, pruning, lightweight model | `scripts/export.py`, `scripts/prune.py`, `scripts/benchmark.py` |
| FPS on CPU and GPU | `results/benchmarks.json`, dashboard |
| Before and after comparison | [Results](#before-and-after-optimisation), Compare models tab |
| Try it yourself | [Hands-on demo](#hands-on-demo), `demo/` |
| Extra: epipolar geometry | [`docs/epipolar.md`](docs/epipolar.md), `navdet/geometry/stereo.py` |
| Extra: bird's-eye view | `navdet/bev.py` |
| Extra: optical flow tracking | `navdet/tracking.py` |

## How it works

```
image ─► YOLO26n ─► ground-contact cue ─┐
                    known-size cue ─────┴─► fusion ─► ± range ─► "Cone, 6.2m"
```

* **Ground contact:** `Z = f · h_cam / (v_bottom − v_horizon)`.
* **Known size:** `Z = f · H_object / h_pixels`.
* **Fusion:** inverse-variance weighting. Cues that disagree are flagged `(?)`
  and the range widens.
* **Range:** the fused uncertainty times 1.645 (a Gaussian 90 % interval,
  uncalibrated). Running the nuScenes evaluation replaces that factor with a
  calibrated one.

Details and the reasons behind each choice: [`docs/design.md`](docs/design.md).

### Camera parameters matter

Distance needs the horizontal field of view, camera height and pitch. The
defaults (70°, 1.4 m, 0°) describe a typical dashcam. Set the values of your
camera in `configs/default.yaml`, on the command line or with the dashboard
sliders.

## Results

Measured on 28 and 29 November 2026 on an Intel i5-9300H laptop with an NVIDIA
GTX 1650 (Windows 11). The raw numbers are in [`results/`](results/).

### Training data

| Split | Images | Cone boxes | Barrier boxes | Stop sign boxes |
|---|---:|---:|---:|---:|
| train (human labels) | 5343 | 14765 | 6785 | 693 |
| train (pseudo-labels added) | | 24 | 15 | 146 |
| validation, ROADWork | 367 | 1172 | 486 | |
| validation, COCO | 69 | | | 75 |

The training images are 4621 from ROADWork, 600 from COCO and 122 from BDD100K.
Training ran in three rounds at batch size 8: 22 epochs (stage 1) and 15 more
(stage 2) with 1470 ROADWork images, then 20 more (stage 3) with all 4621.

### Detection accuracy (640 px)

Each class is scored on the dataset that labels it.

| Class | Validated on | Precision | Recall | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|
| Cone | ROADWork | 0.765 | 0.614 | 0.667 | 0.370 |
| Barrier | ROADWork | 0.671 | 0.410 | 0.444 | 0.235 |
| Stop sign | COCO | 0.878 | 0.769 | 0.836 | 0.699 |
| **Mean** | | **0.771** | **0.597** | **0.649** | **0.435** |

**What the larger training set changed.** Same validation images before (stage 2)
and after (stage 3):

| AP50 | Cone | Barrier | Stop sign | Mean | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Stage 1 | 0.601 | 0.374 | 0.840 | 0.605 | 0.409 |
| Stage 2 | 0.633 | 0.387 | 0.846 | 0.622 | 0.422 |
| **Stage 3** | **0.667** | **0.444** | 0.836 | **0.649** | **0.435** |

At the confidence the dashboard uses (0.3), barriers found rose from 147 to 180
of 466 (false alarms 68 to 75), and cones from 661 to 673 of 1160 (false alarms
182 to 156). Stage 3 also trained for 20 extra epochs, so the gain cannot be
credited to the added images alone.

**How independent is the validation set?** It follows ROADWork's own
geographic split: of the training images that carry a GPS position (2678 of
4621), none is within 150 m of a validation image. 261 of the 367 validation
images still come from drives that also appear in training. On the other 106,
from drives used in no round of training, stage 3 still improves on stage 2:
AP50 for cones 0.650 → 0.676, for barriers 0.346 → 0.393. Barriers score lower
there than on the shared drives (0.465), so expect less on new roads. The best
training epoch was also chosen using the validation images.

### Before and after optimisation

End-to-end latency of one `predict` call at 640 px, batch size 1, over 200
images.

| Format | Device | Size | Mean latency | p95 | FPS | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | GPU | 5.4 MB | 15.9 ms | 16.5 ms | 63.0 | 0.649 | 0.435 |
| PyTorch FP16 | GPU | 5.4 MB | 17.0 ms | 20.1 ms | 58.9 | 0.651 | 0.434 |
| PyTorch FP32 (baseline) | CPU | 5.4 MB | 49.8 ms | 56.9 ms | 20.1 | 0.649 | 0.435 |
| ONNX Runtime FP32 | CPU | 9.8 MB | 46.5 ms | 49.7 ms | 21.5 | 0.649 | 0.435 |
| ONNX Runtime INT8, all operators | CPU | 3.1 MB | 36.3 ms | 40.4 ms | 27.5 | **0.000** | **0.000** |
| ONNX Runtime INT8, convolutions only | CPU | 3.0 MB | 58.8 ms | 64.2 ms | 17.0 | 0.641 | 0.415 |
| OpenVINO FP32 | CPU | 10.0 MB | 43.0 ms | 45.8 ms | 23.2 | 0.649 | 0.435 |
| **OpenVINO INT8** | CPU | 3.3 MB | 30.5 ms | 32.9 ms | **32.8** | 0.645 | 0.430 |

Frame rates vary by several percent between runs on this laptop, more for some
formats.

* **Use OpenVINO INT8 on this CPU:** 1.63 times the baseline frame rate for 0.4
  points of mAP50.
* **Quantising every operator destroys the model.** The output tensor holds box
  coordinates in pixels (up to several hundred) next to class scores between 0
  and 1. With one 8-bit scale for both, the scores round to zero: on a sample
  image the highest class score is 0.76 in FP32 and 0.00 after this recipe.
* **Quantising convolutions only keeps most of the accuracy but runs slower**
  than FP32 here. This CPU has no VNNI instructions for fast INT8 arithmetic.
* **FP16 brought no speed-up on the GTX 1650.**

Input resolution trades accuracy for CPU speed (PyTorch FP32):

| Input | CPU FPS | GPU FPS | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 640 | 20.1 | 63.0 | 0.649 | 0.435 |
| 512 | 27.9 | 60.5 | 0.588 | 0.390 |
| 416 | 30.4 | 63.1 | 0.544 | 0.359 |
| 320 | 39.4 | 63.1 | 0.444 | 0.308 |

Unstructured L1 pruning without retraining, GPU:

| Weights zeroed | mAP50 | mAP50-95 | FPS |
|---:|---:|---:|---:|
| 0 % | 0.649 | 0.435 | 61.1 |
| 20 % | 0.644 | 0.428 | 59.0 |
| 40 % | 0.589 | 0.377 | 63.3 |
| 60 % | 0.331 | 0.175 | 64.2 |

Zeroed weights leave every tensor the same shape, so pruning of this kind costs
accuracy without a meaningful gain in speed.

### Distance

**The distance estimates have not been checked against measured distances.** None
of the training datasets provides them. `scripts/eval_distance_nuscenes.py`
measures the error against nuScenes 3D boxes, but no result from it is included
here. What has been measured is below.

**1. Simulated error.** A Monte Carlo run perturbs camera pitch, camera height,
object height and box edges. Median relative error for a cone:

| True distance | Ground contact only | Known size only | Fused |
|---:|---:|---:|---:|
| 4 m | 4.6 % | 18.2 % | 4.5 % |
| 26 m | 17.4 % | 18.7 % | 13.8 % |
| 40 m | 26.1 % | 19.6 % | 18.1 % |

These figures follow from the assumed noise levels; they are not field accuracy.

**2. Horizon calibration on real footage.** With the default level camera, the two
cues disagreed badly on ROADWork. Cones in 279 training images place the horizon
at 59.9 % of the image height, which corresponds to a pitch of −4.5° under the
assumed 70° field of view. (The 861 qualifying images of the larger training set
give 59.6 % and −4.3°.) Effect on 367 validation images:

| Class | Pitch | Median size / ground ratio | Cues within 25 % | Flagged as disagreeing |
|---|---:|---:|---:|---:|
| Cone | 0° | 1.82 | 10.5 % | 20.9 % |
| Cone | −4.5° | 0.88 | 50.2 % | 1.2 % |
| Barrier | 0° | 1.40 | 32.5 % | 16.9 % |
| Barrier | −4.5° | 0.70 | 38.5 % | 10.0 % |

A ratio of 1 means the cues agree. Cones improve a lot; barriers still disagree,
which suggests that one height prior does not suit the many barrier shapes.
Agreement is a consistency check, not accuracy.

## Limitations

* Barrier recall is low (0.410).
* BDD100K plays a small part. Its detection labels have no cone or barrier class,
  so only 122 frames labelled by the models themselves are used, and no accuracy
  figure is measured on it.
* Other red signs, such as "Do Not Enter", and the blank backs of signs can be
  reported as stop signs.
* Drums, tubular markers and vertical panels are deliberately not treated as
  cones, so tall narrow channelising posts that look like cones are often not
  reported.
* A wrong field of view, camera height or pitch biases every distance. Slopes and
  bumps move the horizon.
* The stereo module is derived and unit-tested only; no stereo imagery was used.
* Video tracking was exercised on a synthetic zoom clip, not on recorded driving.
* Time to collision is noisy at range. In a simulation of a 20 m approach with 3 %
  box-height noise and a true value of 9.5 s, the middle 80 % of estimates spanned
  5.5 s to 16.9 s.

## Reproduce from scratch

```bash
python scripts/download_data.py --out data                       # a few GB
python scripts/build_dataset.py --data data --stage 1
python scripts/train.py --data data/yolo/navdet.yaml --name stage1 --epochs 22 --batch 8
python scripts/build_dataset.py --data data --stage 2 --student runs/stage1/weights/best.pt
python scripts/train.py --data data/yolo/navdet.yaml --model runs/stage1/weights/best.pt --name stage2 --epochs 15 --batch 8 --export-to weights/navdet_yolo26n.pt
python scripts/fit_horizon.py --data data                        # before adding images
python scripts/download_data.py --out data --sources roadwork --roadwork-train 6000
python scripts/build_dataset.py --data data --stage 2 --student weights/navdet_yolo26n.pt
python scripts/train.py --data data/yolo/navdet.yaml --model weights/navdet_yolo26n.pt --name stage3 --epochs 20 --batch 8 --export-to weights/navdet_yolo26n.pt
python scripts/export.py --data data/yolo
python scripts/evaluate.py --weights weights/navdet_yolo26n.pt --data data/yolo
python scripts/benchmark.py --data data/yolo
python scripts/prune.py --data data/yolo
python scripts/distance_sensitivity.py
python scripts/cue_agreement.py --images data/yolo/images/val_roadwork
python scripts/make_samples.py --data data
```

Optional distance evaluation, after downloading nuScenes mini yourself:

```bash
python scripts/eval_distance_nuscenes.py --nuscenes path/to/v1.0-mini.tgz
```

## Project layout

```
navdet/        library: detector, geometry, fusion, annotation, BEV, tracking
scripts/       data, training, evaluation, export, benchmarks, demo
dashboard/     FastAPI server and web interface
demo/          hands-on demo that runs the model in the browser
configs/       runtime settings and size priors
weights/       deployable models
results/       measured metrics (JSON/CSV) shown by the dashboard
docs/          design notes and epipolar derivation
tests/         unit and API tests
```

## Data and licences

| Source | Use | Terms |
|---|---|---|
| [ROADWork](https://kilthub.cmu.edu/articles/dataset/ROADWork_Data/26093197) (CMU) | training, validation, samples | see the dataset page; the authors release their images and annotations under an Open Data Commons attribution licence |
| [COCO 2017](https://cocodataset.org) | stop signs | annotations CC BY 4.0; each image keeps its Flickr licence |
| [BDD100K](https://www.vis.xyz/bdd100k/), via the `dgural/bdd100k` mirror | pseudo-labelled training frames | BDD100K licence |
| [nuScenes mini](https://www.nuscenes.org/nuscenes) | optional distance evaluation, not redistributed | non-commercial terms |
| [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) | detector | AGPL-3.0 |

Datasets are not committed. Credits for the sample images are in
`assets/samples/CREDITS.md`. Because the detector builds on Ultralytics, reuse
of this repository is subject to AGPL-3.0.
