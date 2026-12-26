# biomedcv (Python)

Computer vision for biomedical images. Where a result can be wrong, the library says how sure it is. The core is written in Rust.

## Install from source

```
pip install ".[video,files]"
```

## Movement between two images

```python
import biomedcv

found = biomedcv.track(first, second)      # grey, 8-bit
better = biomedcv.fill_unsure(found)       # unsure points follow trusted neighbours
```

## Cells

```python
labels, count, confidence = biomedcv.find_cells(image)
for cell in biomedcv.regions(labels, image):
    print(cell.area, cell.length, cell.width, cell.mean)
```

## CT and MRI in three dimensions

```python
from biomedcv import ct, io, mri, volume

scan = io.read_dicom("folder")             # or io.read_nifti("scan.nii.gz")
lungs = ct.lungs(scan)
lungs.millilitres
io.write_nifti(lungs, "lungs.nii.gz")

labels, confidence = mri.tissues(t1, brain_mask)
```

A `Volume` holds the values and the distance between voxels, so radii are in millimetres and sizes in millilitres.

## Two visits of one patient

```python
result = biomedcv.align(first_visit, second_visit)          # "shift", "rigid" or "affine"
overlay = biomedcv.warp(second_visit, result.matrix, first_visit.shape)
```

## How good is a segmentation?

```python
biomedcv.dice(found, truth)
biomedcv.counts(found, truth).sensitivity
biomedcv.border_distance(found, truth, spacing=(0.5, 0.5)).percentile_95   # millimetres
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
| `examples/align_volumes.py` | Alignment of real CT and MRI scans, next to SimpleITK |
| `examples/ct_and_mri.py` | Lungs in CT and tissues in MRI, compared with reference masks |
| `examples/align_images.py` | Alignment of CT, MRI, microscopy and retina images, next to OpenCV |
| `examples/count_cells.py` | Counting cells that touch each other |
| `examples/stiff_area.py` | Stiff area in synthetic ultrasound video |
| `examples/other_images.py` | Movement in CT, MRI, microscopy and retina images |
| `examples/approaching_car.py` | Time to contact against a rule based on size |

Tests: `pip install ".[test]"`, then `pytest`

Research code, not a medical device and not a safety system.
