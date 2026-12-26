# biomedcv (Python)

Motion and deformation in biomedical images, with a confidence for every result. The core is written in Rust.

## Install from source

```
pip install ".[video]"
```

## Movement between two images

```python
import biomedcv

found = biomedcv.track(first, second)      # grey, 8-bit
better = biomedcv.fill_unsure(found)       # unsure points follow trusted neighbours
```

## Stiff areas in ultrasound video

```
biomedcv-stiffness input.mp4 output.mp4 --roi 40 60 200 160
```

Or frame by frame:

```python
from biomedcv.video import StiffnessMap

state = StiffnessMap()
for frame in frames:
    relative = state.update(frame)         # None until the tissue has moved enough
area = biomedcv.outline(relative)
```

## Is an object coming closer?

```python
watch = biomedcv.Watch(first_frame, (top, left, height, width))
for frame in frames:
    contact = watch.update(frame)          # (earliest, likely, latest) in frames, or None
```

The first area comes from you or from any detector.

## Examples

| Script | What it shows |
|---|---|
| `examples/stiff_area.py` | Stiff area in synthetic ultrasound video |
| `examples/other_images.py` | Movement in CT, MRI, microscopy and retina images |
| `examples/approaching_car.py` | Time to contact against a rule based on size |

Tests: `pip install ".[test]"`, then `pytest`

Research code, not a medical device and not a safety system.
