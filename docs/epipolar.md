# Epipolar geometry and the disparity to depth relation

## Epipolar constraint

Two pinhole cameras with intrinsics `K1`, `K2` see a point `X`. In camera 1
coordinates it is `X1`; in camera 2 coordinates `X2 = R X1 + t`.

The vectors `X2`, `t` and `R X1` lie in one plane (the epipolar plane), so

```
X2 · (t × R X1) = 0      =>      X2ᵀ [t]× R X1 = 0
```

`E = [t]× R` is the **essential matrix**. With pixel coordinates
`x1 ~ K1 X1` and `x2 ~ K2 X2`:

```
x2ᵀ F x1 = 0,      F = K2⁻ᵀ E K1⁻¹
```

`F x1` is a line in image 2. The match of `x1` must lie on it, which turns a
two-dimensional correspondence search into a one-dimensional one.

## Rectified pair

For identical cameras, no relative rotation (`R = I`) and a purely horizontal
baseline `B` (camera 2 to the right, so `t = (-B, 0, 0)`):

```
        | 0   0   0 |                  | 0   0     0    |
[t]× =  | 0   0   B |        F ∝       | 0   0    B/f   |
        | 0  -B   0 |                  | 0  -B/f   0    |
```

`x2ᵀ F x1 = 0` reduces to `v1 = v2`: epipolar lines are image rows.

## Disparity to depth

A point at `(X, Y, Z)` in camera 1 projects to

```
u1 = f X / Z + cx
u2 = f (X - B) / Z + cx
```

Subtracting gives the **disparity** `d = u1 - u2 = f B / Z`, therefore

```
Z = f B / d
```

with `f` in pixels, `B` in metres and `d` in pixels.

## Depth resolution

Differentiating,

```
|∂Z/∂d| = f B / d² = Z² / (f B)      =>      σ_Z = Z² σ_d / (f B)
```

Error grows with the square of range. With `f = 700 px`, `B = 0.12 m` and
`σ_d = 0.25 px`:

| Range | Depth uncertainty |
|------:|------------------:|
| 2 m   | 0.01 m |
| 5 m   | 0.07 m |
| 10 m  | 0.30 m |
| 20 m  | 1.19 m |

## Link to the monocular ground cue

The ground-contact cue used in this project has the same structure. For a level
camera at height `h`, a ground point appears `Δv = v - v_horizon` rows below the
horizon and

```
Z = f h / Δv
```

The camera height plays the role of the baseline and `Δv` the role of the
disparity, so its uncertainty also grows as `Z²`. That is why the pipeline
leans on the known-size cue at long range.

Code: [`navdet/geometry/stereo.py`](../navdet/geometry/stereo.py), checked in
[`tests/test_extras.py`](../tests/test_extras.py). This project's datasets are
monocular, so stereo is provided as derivation and tested functions rather than
run on stereo imagery.
