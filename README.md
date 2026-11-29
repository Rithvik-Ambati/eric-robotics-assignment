# NavDet: object detection and distance estimation for robot navigation

Detects **cones, barriers and stop signs**, estimates how far each one is from
the camera using geometry, labels them like `Cone, 6.2m`, and compares edge
optimisations on CPU and GPU. A local web dashboard shows all of it.

### ▶ [Try the live demo](https://rithvik-ambati.github.io/eric-robotics-assignment/)

It runs in your browser with nothing to install. Pick a sample or upload your own
image or video; the first visit takes a little while to load the model.

**Author:** Sai Rithvik Ambati ([contact](#contact))

![Detected barriers and cones, each labelled with its estimated distance](docs/example.jpg)

<sub>Model output on two ROADWork validation frames (ODC-By, see
[credits](assets/samples/CREDITS.md)), camera pitch −4.5° from the horizon
calibration below. These two frames have no measured distances; accuracy is
reported under [Distance](#distance).</sub>

## Contact

* **Name:** Sai Rithvik Ambati
* **Phone:** [+91-8668471947](tel:+918668471947)
* **Email:** [sai.rithvik.ambati@gmail.com](mailto:sai.rithvik.ambati@gmail.com)
* **GitHub:** [Rithvik-Ambati](https://github.com/Rithvik-Ambati)

## At a glance

| Question | Measured answer |
|---|---|
| Detection accuracy | mAP50 0.661, mAP50-95 0.442 over the three classes |
| On held-out BDD100K frames | AP50: cone 0.892, barrier 0.702, stop sign 0.505; labels added for this project, see [BDD100K](#bdd100k) |
| Speed on CPU (i5-9300H) | 20.4 FPS in PyTorch, **31.8 FPS** with OpenVINO INT8 |
| Speed on GPU (GTX 1650) | 59.0 FPS |
| Cost of that INT8 speed-up | mAP50 0.661 → 0.657, file 5.4 MB → 3.3 MB |
| Weakest points | only about two in five ROADWork barriers are found; many false stop signs on BDD100K |
| Distance accuracy on nuScenes | median error **5.6 %**, mean 1.35 m, on 629 detected objects with known camera settings; see [Distance](#distance) |
| Cone tracking on driving video | with optical flow a cone kept its ID between successive sightings 88 % of the time, against 35 % without; small test, see [Tracking](#tracking) |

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

A second dashboard lets you drive the system yourself. Open it online at
**<https://rithvik-ambati.github.io/eric-robotics-assignment/>**, or locally
through the "Hands-on demo" button in the dashboard
(<http://127.0.0.1:8000/demo/>).

* Use a sample, your own image or video, or a live camera.
* See each object labelled with its distance, a top-down map and a **STOP / SLOW /
  CLEAR** decision for the robot's path.
* Change the camera, the path width and the stop distance, and watch the result
  update.

The model runs inside the browser, so your files stay on your device. The page is
made of static files, published with GitHub Pages from the `main` branch. It
downloads ONNX Runtime Web from the jsDelivr network, so it needs an internet
connection.

On the test laptop the model took about 0.1–0.25 s per frame with WebGPU and
0.3–0.4 s with WebAssembly on the CPU, slower than the native formats below. On
the nine samples it found all 40 objects that the Python pipeline reports, plus
one more cone. Distances agreed within 0.3 m, except for one low-confidence cone
that differed by 0.6 m. The live camera mode has not been tested.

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
| BDD100K and other datasets | `scripts/bdd_data.py` (training frames and test split), `scripts/eval_bdd.py`, `scripts/build_dataset.py` |
| Transfer learning | COCO-pretrained YOLO26n fine-tuned in four rounds |
| Clean, modular code | `navdet/` library, thin `scripts/` and `dashboard/` |
| Distance from geometry | `navdet/geometry/` |
| `Cone, 1.5m` annotations | `navdet/annotate.py` |
| Quantization, pruning, lightweight model | `scripts/export.py`, `scripts/prune.py`, `scripts/benchmark.py` |
| FPS on CPU and GPU | `results/benchmarks.json`, dashboard |
| Before and after comparison | [Results](#before-and-after-optimisation), Compare models tab |
| Try it yourself | [Live demo](https://rithvik-ambati.github.io/eric-robotics-assignment/), [details](#hands-on-demo), `demo/` |
| Extra: epipolar geometry | [`docs/epipolar.md`](docs/epipolar.md), `navdet/geometry/stereo.py` |
| Extra: bird's-eye view | `navdet/bev.py` |
| Extra: optical flow tracking | `navdet/tracking.py`, measured on driving video in [Tracking](#tracking) |

## How it works

```
image ─► YOLO26n ─► ground-contact cue ─┐
                    known-size cue ─────┴─► fusion ─► ± range ─► "Cone, 6.2m"
```

* **Ground contact:** `Z = f · h_cam / (v_bottom − v_horizon)`.
* **Known size:** `Z = f · H_object / h_pixels`.
* **Fusion:** inverse-variance weighting. Cues that disagree are flagged `(?)`
  and the range widens.
* **Range:** the fused uncertainty times 1.645, a Gaussian 90 % interval. The
  nuScenes evaluation can replace that factor with a calibrated one
  (`--apply-calibration`); see [Distance](#distance) for why it is not applied.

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
| train (human labels) | 6255 | 14765 | 6785 | 693 |
| train (pseudo-labels added) | | 152 | 247 | 187 |
| validation, ROADWork | 367 | 1172 | 486 | |
| validation, COCO | 69 | | | 75 |

The training images are 4621 from ROADWork, 600 from COCO and 1034 from BDD100K.
Training ran in four rounds at batch size 8: 22 epochs (stage 1) and 15 more
(stage 2) with 1470 ROADWork images, 20 more (stage 3) with all 4621, and 15
more (stage 4, the deployed model) after adding BDD100K frames.

### Detection accuracy (640 px)

Each class is scored on the dataset that labels it.

| Class | Validated on | Precision | Recall | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|
| Cone | ROADWork | 0.744 | 0.647 | 0.677 | 0.379 |
| Barrier | ROADWork | 0.662 | 0.395 | 0.442 | 0.240 |
| Stop sign | COCO | 0.841 | 0.849 | 0.864 | 0.708 |
| **Mean** | | **0.749** | **0.630** | **0.661** | **0.442** |

**What each round changed.** All rounds scored on the same validation images:

| AP50 | Cone | Barrier | Stop sign | Mean | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Stage 1 | 0.601 | 0.374 | 0.840 | 0.605 | 0.409 |
| Stage 2 | 0.633 | 0.387 | 0.846 | 0.622 | 0.422 |
| Stage 3 | 0.667 | 0.444 | 0.836 | 0.649 | 0.435 |
| **Stage 4** | **0.677** | 0.442 | **0.864** | **0.661** | **0.442** |

Stage 3 added ROADWork images. At the confidence the dashboard uses (0.3),
barriers found rose from 147 to 180 of 466 (false alarms 68 to 75), and cones
from 661 to 673 of 1160 (false alarms 182 to 156). Stage 4 added BDD100K frames:
mean recall rose from 0.597 to 0.630, mean precision fell from 0.771 to 0.749,
and barrier AP50 did not improve. Each round also trained for extra epochs, so a
gain cannot be credited to the added images alone.

**How independent is the validation set?** It follows ROADWork's own
geographic split: of the ROADWork training images that carry a GPS position
(2678 of 4621), none is within 150 m of a validation image. 261 of the 367 validation
images still come from drives that also appear in training. On the other 106,
from drives used in no round of training, stage 3 still improves on stage 2:
AP50 for cones 0.650 → 0.676, for barriers 0.346 → 0.393. Barriers score lower
there than on the shared drives (0.465), so expect less on new roads. The best
training epoch was also chosen using the validation images.

### BDD100K

BDD100K is used for training and for a separate test.

**Training frames.** Its detection labels have no cone, barrier or stop sign
class, so the frames added for stage 4 rely on pseudo-labels: cones and barriers
from the stage 3 model at confidence 0.5 or more, and stop signs where a COCO
model agrees with one of BDD100K's "traffic sign" boxes. Frames with an
uncertain object were skipped. Of 935 selected frames, 335 contain pseudo-labelled
objects and 600 are background, including 148 where stage 3 reported a stop sign
that the COCO model did not see. Two frames were then dropped and wrong stop
labels removed from 11
([`configs/bdd_label_fixes.json`](configs/bdd_label_fixes.json)). Of the 933
left, 21 were among the 122 frames used earlier, giving 1034 in training.

**Test frames.** 2799 frames of the BDD100K validation set, none sharing a file
name prefix with a training frame. The labels for the three classes were added
for this project by checking model proposals against the images
([`results/bdd_test_labels.json`](results/bdd_test_labels.json)). **They are not
part of BDD100K and are not independent human annotation.**

* Stop signs are scored on all 2799 frames: 53 signs, from 575 candidates
  proposed by the stage 3 model, a COCO model and red "traffic sign" boxes.
* Cones and barriers are scored on 140 frames: 110 sampled from those where
  stage 3 proposed one and 30 from the others; 78 contain such an object.
* Doubtful objects and boxes with a side under 12 px are neither hits nor false
  alarms.
* Detections from stage 3 or 4 that matched no label were checked once more
  without showing which model made them. This added one doubtful object.

At confidence 0.3, matching at IoU 0.5 (AP50 uses all confidences):

| Class (objects) | Model | Found | False alarms | Precision | Recall | AP50 |
|---|---|---:|---:|---:|---:|---:|
| Cone (53) | Stage 3 | 36 | 3 | 0.923 | 0.679 | 0.896 |
| | **Stage 4** | 38 | 4 | 0.905 | 0.717 | 0.892 |
| Barrier (83) | Stage 3 | 47 | 23 | 0.671 | 0.566 | 0.627 |
| | **Stage 4** | 53 | 13 | 0.803 | 0.639 | 0.702 |
| Stop sign (53) | Stage 3 | 24 | 41 | 0.369 | 0.453 | 0.466 |
| | **Stage 4** | 25 | 38 | 0.397 | 0.472 | 0.505 |

* **Barriers gained most** with stage 4; cones are about the same.
* **Stop signs are weak here.** False alarms outnumber the signs found, and AP50
  is far below the 0.864 on COCO. Of stage 4's 38 false alarms, 12 are "Do Not
  Enter" signs (stage 3: 8), 3 backs of signs (stage 3: 9), 2 "stop ahead"
  signs, 2 lamps or glare and 19 other things.
* **Read the comparison with care.** Counts are small. The cone and barrier
  frames and their proposed boxes came from stage 3, which can favour stage 3,
  and a stop sign that every candidate source missed is not counted. These scores
  do not compare with published BDD100K results.

### Before and after optimisation

End-to-end latency of one `predict` call at 640 px, batch size 1, over 200
images.

| Format | Device | Size | Mean latency | p95 | FPS | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | GPU | 5.4 MB | 16.9 ms | 22.2 ms | 59.0 | 0.661 | 0.442 |
| PyTorch FP16 | GPU | 5.4 MB | 16.4 ms | 17.3 ms | 60.9 | 0.660 | 0.442 |
| PyTorch FP32 (baseline) | CPU | 5.4 MB | 48.9 ms | 55.6 ms | 20.4 | 0.661 | 0.442 |
| ONNX Runtime FP32 | CPU | 9.8 MB | 45.9 ms | 53.5 ms | 21.8 | 0.661 | 0.442 |
| ONNX Runtime INT8, all operators | CPU | 3.1 MB | 35.6 ms | 39.7 ms | 28.1 | **0.000** | **0.000** |
| ONNX Runtime INT8, convolutions only | CPU | 3.0 MB | 63.0 ms | 68.1 ms | 15.9 | 0.640 | 0.424 |
| OpenVINO FP32 | CPU | 10.0 MB | 45.0 ms | 50.1 ms | 22.2 | 0.661 | 0.442 |
| **OpenVINO INT8** | CPU | 3.3 MB | 31.5 ms | 37.0 ms | **31.8** | 0.657 | 0.439 |

Frame rates vary between runs on this laptop, by several percent or more, and
drop further when other programs are running.

* **Use OpenVINO INT8 on this CPU:** 1.56 times the baseline frame rate for 0.4
  points of mAP50.
* **Quantising every operator destroys the model.** The output tensor holds box
  coordinates in pixels (up to several hundred) next to class scores between 0
  and 1. With one 8-bit scale for both, the scores round to zero: on the sample
  `coco_1.jpg` the highest class score is 0.90 in FP32 and 0.00 after this
  recipe.
* **Quantising convolutions only keeps most of the accuracy but runs slower**
  than FP32 here. This CPU has no VNNI instructions for fast INT8 arithmetic.
* **FP16 made no meaningful difference to speed on the GTX 1650.**

Input resolution trades accuracy for CPU speed (PyTorch FP32):

| Input | CPU FPS | GPU FPS | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 640 | 20.4 | 59.0 | 0.661 | 0.442 |
| 512 | 28.4 | 61.0 | 0.605 | 0.397 |
| 416 | 31.2 | 64.0 | 0.543 | 0.361 |
| 320 | 39.7 | 65.0 | 0.455 | 0.311 |

Unstructured L1 pruning without retraining, GPU:

| Weights zeroed | mAP50 | mAP50-95 | FPS |
|---:|---:|---:|---:|
| 0 % | 0.661 | 0.442 | 48.5 |
| 20 % | 0.653 | 0.430 | 54.8 |
| 40 % | 0.605 | 0.377 | 52.4 |
| 60 % | 0.345 | 0.193 | 60.3 |

Zeroed weights leave every tensor the same shape, so the hardware does the same
work. Each speed is the median of three runs taken in turn. GPU timings on this
laptop still swing widely, and no pruned model shows a gain that stands out from
that variation, while accuracy falls.

### Distance

Distances were compared with the 3D ground truth of
[nuScenes](https://www.nuscenes.org/nuscenes) v1.0-mini: ten scenes, six cameras,
cones and barriers up to 60 m. The camera's focal length, height and pitch come
from nuScenes, and nothing in the estimator was tuned on this data. Ground truth
is the horizontal distance to the nearest point of the object's footprint.

**1. On the model's own detections** (629 objects: 566 cones, 63 barriers):

| Method | Mean absolute error | Median relative error | Within 20 % |
|---|---:|---:|---:|
| Ground contact only | 3.51 m | 7.3 % | 82.5 % |
| Known size only | 1.04 m | 4.5 % | 94.6 % |
| **Fused (used live)** | **1.35 m** | **5.6 %** | **91.6 %** |

| True distance | Objects | Fused mean absolute error | Fused median relative error |
|---|---:|---:|---:|
| 0–10 m | 174 | 0.61 m | 5.7 % |
| 10–20 m | 304 | 1.04 m | 5.4 % |
| 20–35 m | 129 | 2.25 m | 5.6 % |
| 35–60 m | 22 | 6.09 m | 10.7 % |

**2. On boxes projected from the 3D annotations** (2253 objects), which tests the
geometry alone, including objects the detector misses. Median relative error:
ground contact 9.3 %, known size 9.0 %, fused 7.3 %.

What this shows:

* **Fusion does not always win.** It is the most accurate on the annotation boxes,
  but known size alone is better on detected objects. The ground cue is weak far
  away, and it reads too far when an object stands above the vehicle's ground
  plane, such as on a verge or kerb. The weighting was not retuned on this data.
* **The ± range is kept at its Gaussian value.** It covered 87.2 % of detected
  objects in five held-out scenes (target 90 %). A factor calibrated on the other
  five covered only 70.2 %, so it is not applied.
* **The detector misses much of nuScenes.** At confidence 0.25 and IoU 0.4 it
  found 573 of 881 cones (65 %) and 71 of 1546 barriers (5 %). The errors in
  table 1 describe only the objects it found.
* **Expect more error with your own camera**, whose settings are usually less
  exact. Keyframes also show the same objects repeatedly, so the counts are not
  independent samples.

The next two checks do not use measured distances.

**3. Simulated error.** A Monte Carlo run perturbs camera pitch, camera height,
object height and box edges. Median relative error for a cone:

| True distance | Ground contact only | Known size only | Fused |
|---:|---:|---:|---:|
| 4 m | 4.6 % | 18.2 % | 4.5 % |
| 26 m | 17.4 % | 18.7 % | 13.8 % |
| 40 m | 26.1 % | 19.6 % | 18.1 % |

These figures follow from the assumed noise levels; they are not field accuracy.

**4. Horizon calibration on real footage.** With the default level camera, the two
cues disagreed badly on ROADWork. Cones in 279 training images place the horizon
at 59.9 % of the image height, which corresponds to a pitch of −4.5° under the
assumed 70° field of view. (The 861 qualifying images of the larger training set
give 59.6 % and −4.3°.) Effect on 367 validation images:

| Class | Pitch | Median size / ground ratio | Cues within 25 % | Flagged as disagreeing |
|---|---:|---:|---:|---:|
| Cone | 0° | 1.84 | 10.0 % | 21.4 % |
| Cone | −4.5° | 0.88 | 48.0 % | 1.3 % |
| Barrier | 0° | 1.40 | 35.0 % | 15.4 % |
| Barrier | −4.5° | 0.72 | 37.3 % | 10.4 % |

A ratio of 1 means the cues agree. Cones improve a lot; barriers still disagree,
which suggests that one height prior does not suit the many barrier shapes.
Agreement is a consistency check, not accuracy.

### Tracking

The tracker was run on the front camera of nuScenes v1.0-mini: 2342 frames of
driving at about 12 per second. nuScenes gives every cone a persistent identity
in its annotations, twice a second, so at those frames the tracker's numbers can
be compared with the truth. The detector (confidence 0.3) found 197 of the 264
annotated cones there. No tracker setting was tuned on this data.

The same detections went to the tracker with and without optical flow, first on
every frame and then on the annotated frames alone, about 2 per second.

**Identity**, over 46 cones detected in at least two annotated frames:

| Frames per second | Optical flow | Same ID at next sighting | Cones with one ID throughout | IDs per cone | IDs covering several cones |
|---:|---|---:|---:|---:|---:|
| 12 | **yes** | **88.0 %** | **69.6 %** | **1.37** | **3 of 69** |
| 12 | no | 34.5 % | 2.2 % | 3.02 | 16 of 127 |
| 2 | yes | 40.8 % | 10.9 % | 2.83 | 26 of 103 |
| 2 | no | 3.5 % | 0.0 % | 3.98 | 46 of 115 |

**Time to collision**, over 136 sightings of a cone that was closing at 0.5 m/s
or more and was less than 15 s from the camera plane. The reference is its
annotated depth divided by its speed over the previous second. The error columns
cover only the sightings that received an estimate.

| Frames per second | Optical flow | Estimate given | Median error | Median relative error | Within 25 % |
|---:|---|---:|---:|---:|---:|
| 12 | **yes** | **123 (90 %)** | **0.41 s** | **13.5 %** | **72.4 %** |
| 12 | no | 65 (48 %) | 0.54 s | 13.1 % | 66.2 % |
| 2 | yes | 32 (24 %) | 0.73 s | 20.4 % | 59.4 % |
| 2 | no | 2 (1 %) | 12.02 s | 539.6 % | 0.0 % |

What this shows:

* **Optical flow does the work.** At 12 frames per second it raises identity
  retention from 34.5 % to 88.0 % and gives a time to collision in 90 % of
  sightings instead of 48 %. Where an estimate exists, the typical error is
  similar with and without it.
* **The frame rate matters.** At 2 frames per second most identities are lost,
  even with optical flow.
* **Identities still break.** Of the cones seen more than once, 30 % changed
  number at least once.
* **The test is small.** Annotated cones appear in only four of the ten scenes,
  successive sightings of a cone are not independent, and the figures say nothing
  about cones the detector missed.

## Limitations

* Barrier recall on ROADWork is low (0.395).
* BDD100K training labels for the three classes are pseudo-labels, and its test
  labels are not independent human annotation ([details](#bdd100k)).
* Other red signs, above all "Do Not Enter", and the blank backs of signs can be
  reported as stop signs.
* Drums, tubular markers and vertical panels are deliberately not treated as
  cones, so tall narrow channelising posts that look like cones are often not
  reported.
* A wrong field of view, camera height or pitch biases every distance. Slopes and
  bumps move the horizon.
* The stereo module is derived and unit-tested only; no stereo imagery was used.
* Tracking was measured on 46 cones from one dataset: 30 % of them changed ID at
  least once, and most identities are lost at 2 frames per second
  ([details](#tracking)).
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

# BDD100K: 10,000 frames and their labels (samples.json), then stage 4
python scripts/download_data.py --out data/bdd_val --sources bdd --bdd 10000
curl -L -o data/bdd_val/samples.json https://huggingface.co/datasets/dgural/bdd100k/resolve/main/samples.json
python scripts/bdd_data.py split --bdd data/bdd_val --exclude data/manifest_bdd.json
python scripts/bdd_data.py trainset --bdd data/bdd_val --base data --out data/navdet_bdd
python scripts/train.py --data data/navdet_bdd/yolo/navdet.yaml --model weights/navdet_yolo26n.pt --name stage4 --epochs 15 --batch 8 --export-to weights/navdet_yolo26n.pt
python scripts/eval_bdd.py --bdd data/bdd_val --weights runs/stage3/weights/best.pt weights/navdet_yolo26n.pt --names "Stage 3" "Stage 4"

python scripts/export.py --data data/yolo
python scripts/evaluate.py --weights weights/navdet_yolo26n.pt --data data/yolo
python scripts/benchmark.py --data data/yolo
python scripts/prune.py --data data/yolo
python scripts/distance_sensitivity.py
python scripts/cue_agreement.py --images data/yolo/images/val_roadwork
python scripts/make_samples.py --data data
```

`eval_bdd.py` scores against the committed test labels. To build new ones, run
`bdd_data.py candidates`, check the proposals in the page opened by
`review_labels.py`, then run `eval_bdd.py --refreeze`.

Distance and tracking evaluation, after downloading nuScenes mini (about 4.2 GB,
its terms allow non-commercial use):

```bash
python scripts/eval_distance_nuscenes.py --nuscenes path/to/v1.0-mini.tgz
python scripts/eval_tracking_nuscenes.py --nuscenes path/to/v1.0-mini.tgz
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
| [BDD100K](https://www.vis.xyz/bdd100k/), via the `dgural/bdd100k` mirror | pseudo-labelled training frames and a test split | BDD100K licence |
| [nuScenes mini](https://www.nuscenes.org/nuscenes) | distance and tracking evaluation, not redistributed | non-commercial terms |
| [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) | detector | AGPL-3.0 |

Datasets are not committed. Credits for the sample images are in
`assets/samples/CREDITS.md`. Because the detector builds on Ultralytics, reuse
of this repository is subject to AGPL-3.0.
