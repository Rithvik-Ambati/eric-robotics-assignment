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
| Detection accuracy | mAP50 0.622, mAP50-95 0.422 over the three classes |
| Speed on CPU (i5-9300H) | 18.8 FPS in PyTorch, **32.0 FPS** with OpenVINO INT8 |
| Speed on GPU (GTX 1650) | 61.8 FPS |
| Cost of that INT8 speed-up | mAP50 0.622 → 0.619, file 5.4 MB → 3.3 MB |
| Weakest point | barriers: only about one in three is found |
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
the nine samples it found the same 36 objects as the Python pipeline, with
distances within 2.8 %. The live camera mode has not been tested.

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
| Transfer learning | COCO-pretrained YOLO26n fine-tuned in two stages |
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

Measured on 2026-11-28 on an Intel i5-9300H laptop with an NVIDIA GTX 1650
(Windows 11). The raw numbers are in [`results/`](results/).

### Training data

| Split | Images | Cone boxes | Barrier boxes | Stop sign boxes |
|---|---:|---:|---:|---:|
| train (human labels) | 2188 | 5105 | 2031 | 693 |
| train (pseudo-labels added) | | 17 | 14 | 34 |
| validation, ROADWork | 367 | 1172 | 486 | |
| validation, COCO | 69 | | | 75 |

The training images are 1470 from ROADWork, 600 from COCO and 118 from BDD100K.
Training ran for 22 epochs (stage 1) and 15 more (stage 2) at batch size 8.

### Detection accuracy (640 px)

Each class is scored on the dataset that labels it.

| Class | Validated on | Precision | Recall | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|
| Cone | ROADWork | 0.708 | 0.609 | 0.633 | 0.347 |
| Barrier | ROADWork | 0.613 | 0.337 | 0.387 | 0.204 |
| Stop sign | COCO | 0.867 | 0.785 | 0.846 | 0.714 |
| **Mean** | | **0.729** | **0.577** | **0.622** | **0.422** |

**How independent is the validation set?** It follows ROADWork's own
geographic split: of the training images that carry a GPS position (876 of 1470),
none is within 150 m of a validation image. 221 of the 367 validation images
still come from drives that also appear in training. Scored separately, they do
no better than the other 146 (AP50 for cones 0.595 against 0.678, for barriers
0.379 against 0.406). The best training epoch was chosen using the validation
images, so expect somewhat lower figures on entirely new data.

Stage 1 alone reached mAP50 0.605 and mAP50-95 0.409. Stage 2 also trained for
15 extra epochs, so the gain cannot be credited to the pseudo-labels, of which
there are few.

### Before and after optimisation

End-to-end latency of one `predict` call at 640 px, batch size 1, over 200
images.

| Format | Device | Size | Mean latency | p95 | FPS | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | GPU | 5.4 MB | 16.2 ms | 17.6 ms | 61.8 | 0.622 | 0.422 |
| PyTorch FP16 | GPU | 5.4 MB | 16.9 ms | 17.8 ms | 59.0 | 0.620 | 0.421 |
| PyTorch FP32 (baseline) | CPU | 5.4 MB | 53.3 ms | 61.3 ms | 18.8 | 0.622 | 0.422 |
| ONNX Runtime FP32 | CPU | 9.8 MB | 53.0 ms | 55.3 ms | 18.9 | 0.622 | 0.422 |
| ONNX Runtime INT8, all operators | CPU | 3.1 MB | 41.7 ms | 52.2 ms | 24.0 | **0.000** | **0.000** |
| ONNX Runtime INT8, convolutions only | CPU | 3.0 MB | 67.7 ms | 72.1 ms | 14.8 | 0.605 | 0.400 |
| OpenVINO FP32 | CPU | 10.0 MB | 45.1 ms | 48.9 ms | 22.2 | 0.622 | 0.422 |
| **OpenVINO INT8** | CPU | 3.3 MB | 31.2 ms | 34.0 ms | **32.0** | 0.619 | 0.417 |

* **Use OpenVINO INT8 on this CPU:** 1.70 times the baseline frame rate for 0.3
  points of mAP50.
* **Quantising every operator destroys the model.** The output tensor holds box
  coordinates in pixels (up to several hundred) next to class scores between 0
  and 1. With one 8-bit scale for both, the scores round to zero: on a sample
  image the highest class score is 0.79 in FP32 and 0.00 after this recipe.
* **Quantising convolutions only keeps most of the accuracy but runs slower**
  than FP32 here. This CPU has no VNNI instructions for fast INT8 arithmetic.
* **FP16 brought no speed-up on the GTX 1650.**

Input resolution trades accuracy for CPU speed (PyTorch FP32):

| Input | CPU FPS | GPU FPS | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 640 | 18.8 | 61.8 | 0.622 | 0.422 |
| 512 | 27.4 | 62.2 | 0.558 | 0.378 |
| 416 | 30.4 | 64.3 | 0.489 | 0.336 |
| 320 | 38.8 | 64.9 | 0.417 | 0.287 |

Unstructured L1 pruning without retraining, GPU:

| Weights zeroed | mAP50 | mAP50-95 | FPS |
|---:|---:|---:|---:|
| 0 % | 0.622 | 0.422 | 61.0 |
| 20 % | 0.618 | 0.411 | 61.5 |
| 40 % | 0.580 | 0.371 | 60.5 |
| 60 % | 0.430 | 0.254 | 63.2 |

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
assumed 70° field of view. Effect on 367 validation images:

| Class | Pitch | Median size / ground ratio | Cues within 25 % | Flagged as disagreeing |
|---|---:|---:|---:|---:|
| Cone | 0° | 1.80 | 10.3 % | 20.8 % |
| Cone | −4.5° | 0.88 | 50.3 % | 1.4 % |
| Barrier | 0° | 1.44 | 32.5 % | 16.5 % |
| Barrier | −4.5° | 0.72 | 40.7 % | 11.1 % |

A ratio of 1 means the cues agree. Cones improve a lot; barriers still disagree,
which suggests that one height prior does not suit the many barrier shapes.
Agreement is a consistency check, not accuracy.

## Limitations

* Barrier recall is low (0.337).
* BDD100K plays a small part. Its detection labels have no cone or barrier class,
  so only 118 frames labelled by the models themselves are used, and no accuracy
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
python scripts/export.py --data data/yolo
python scripts/evaluate.py --weights weights/navdet_yolo26n.pt --data data/yolo
python scripts/benchmark.py --data data/yolo
python scripts/prune.py --data data/yolo
python scripts/distance_sensitivity.py
python scripts/fit_horizon.py --data data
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
