# Design notes

The choices below build on established techniques. They are design decisions
for this project, not new research.

## 1. Datasets

BDD100K's detection labels have no cone or barrier class and only a generic
"traffic sign", so it cannot supervise this task by itself.

| Dataset | Role | Why |
|---|---|---|
| ROADWork | cone, barrier (incl. barricade) | vehicle-view work-zone images with box labels |
| COCO 2017 | stop sign | explicit `stop sign` class |
| BDD100K | pseudo-labelled and background training frames; a held-out test split | the target driving domain |
| nuScenes mini | distance and tracking ground truth, never used in training | 3D boxes with identities, calibrated cameras, video |

ROADWork's drums, tubular markers and vertical panels are deliberately not
mapped to "cone": a different physical height would break the size cue.

Two properties of BDD100K shape how it is used. Its "traffic sign" boxes do not
say which sign, but they mark where signs are, so a stop-sign pseudo-label is
accepted only where a COCO model agrees with one of them, and it takes that box.
Frames are split by file name prefix, which groups related clips, so that test
and training frames do not share a prefix. Test labels for the three classes
start as model proposals and are not independent human annotation.

## 2. Merging datasets with different label sets

An image from one dataset can contain an object that only another dataset
labels. Training on it unlabelled teaches the detector that the object is
background. Teachers fill these gaps:

1. A COCO-pretrained YOLO26s adds stop signs to ROADWork images.
2. The model from the previous training round adds cones and barriers to COCO and
   BDD100K images.

Only confident, non-overlapping boxes are added, validation images are never
touched, and `results/dataset_summary.json` records human and pseudo boxes
separately.

## 3. Detector

YOLO26 nano, transfer-learned from COCO weights. It is small and exports to ONNX
and OpenVINO. The architecture also carries an NMS-free head, but the library
version used here runs the head with non-maximum suppression by default. All
exports and measurements in this repository use that default.

## 4. Distance

Two cues with different failure modes are combined by inverse-variance
weighting; see the docstring of
[`navdet/geometry/distance.py`](../navdet/geometry/distance.py).

| Cue | Needs | Breaks when | Error growth |
|---|---|---|---|
| Ground contact | camera height and pitch | slope, bumps, hidden base | about `Z²` |
| Known size | physical height of the class | unusual object size | about `Z` for fixed relative box error |

The reported ± range is the fused standard deviation multiplied by a scale.
The nuScenes script chooses a scale by split-conformal calibration on half of the
scenes and measures its coverage on the other half. The guarantee of conformal
prediction assumes exchangeable data, and with ten scenes that does not hold: the
calibrated scale covered 70 % of held-out detections against a 90 % target, while
the Gaussian value 1.645 covered 87 %. The Gaussian value is therefore used. A
calibrated one is applied only on request, with `--apply-calibration`.

## 5. Horizon calibration

The ground cue is very sensitive to the horizon row. For objects of one height
`H` on flat ground, pixel height is a straight line in the row of the box bottom:

```
h_px = (H / h_cam) * (v_bottom - v_horizon)
```

Its intercept gives the horizon without knowing `H`, the camera height or the
focal length. `scripts/fit_horizon.py` fits the line robustly (Theil-Sen) to the
cones of each training image and takes the median over images. Turning that row
into a pitch angle does need the field of view, which is assumed to be 70°.
`scripts/cue_agreement.py` then compares both camera settings on validation
images.

## 6. Judging optimisation

Speed, size and mAP are reported for every variant, and the dashboard shows the
distances each variant produces on the same image. The nuScenes script also
reports distance error per variant when that dataset is available.

Two INT8 recipes are compared for ONNX Runtime: quantizing every operator, and
quantizing convolutions only so that box decoding stays in floating point. The
first fails because pixel coordinates and class scores share the output tensor,
and a single 8-bit scale rounds the scores to zero.

## 7. In-browser demo

[`demo/`](../demo/) runs the FP32 ONNX model with ONNX Runtime Web, so it can be
served as static files and an evaluator's images never leave their device. Its
post-processing and distance geometry are written again in JavaScript
(`demo/core.js`). Two things keep the copies together: `tests/test_demo.py`
compares both distance implementations on random boxes and cameras, and
`demo/config.json` is generated from the YAML settings, with a test that fails if
they differ.

The drive decision takes the nearest detected object whose box overlaps a strip
as wide as the robot's path, and compares its estimated distance with the stop
and slow thresholds. An object that is not detected cannot stop the robot, so
this illustrates how the estimates could be used and is not a safety function.
