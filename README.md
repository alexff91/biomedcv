# biomedcv

Computer vision for biomedical images. Where a result can be wrong, the library says how sure it is.

The repository has two subprojects:

| Folder | What it is |
|---|---|
| [`rust`](rust) | The core library. No C or C++ dependencies |
| [`python`](python) | The Python package. It uses the Rust core and adds video tools, test data and examples |

This is early research code. It is not a medical device and not a safety system.

## What it can do

| Module | Purpose |
|---|---|
| filter | Blur, median, speckle reduction, conversion of CT, MRI and 16-bit images to 8 bits |
| segment | Threshold, clean up, distance, labels, holes, separation of touching cells, size and shape |
| register | Align two images: shift, rotation, affine. Reports the expected error in pixels |
| volume | CT and MRI in three dimensions, in millimetres: alignment of two scans, volumes in millilitres, distances between surfaces, change of spacing |
| ct, mri (Python) | Lungs, body and dense areas in CT, tissues in MRI, viewing windows |
| io (Python) | Reads DICOM series and NIfTI, writes NIfTI |
| motion | Movement between two images. Every point has a confidence from 0 to 1 |
| strain | How much tissue is deformed, from many pairs of frames, and the outline of the stiffest area |
| approach | Is an object coming closer, and when would it arrive |
| measure | Dice, IoU, sensitivity, precision, AUC, border distance in millimetres, SSIM, PSNR |
| synth (Python) | Synthetic ultrasound-like video and cells with a known answer |

## Quick start

```
git clone https://github.com/alexff91/biomedcv
cd biomedcv/python
pip install ".[video,files]"
```

```python
import biomedcv

found = biomedcv.track(first, second)       # two grey 8-bit images
found.down, found.right, found.confidence

labels, count, confidence = biomedcv.find_cells(image)
for cell in biomedcv.regions(labels, image):
    print(cell.area, cell.centre, cell.mean)

result = biomedcv.align(first_visit, second_visit)
result.confidence, result.error             # error in pixels
overlay = biomedcv.warp(second_visit, result.matrix, first_visit.shape)
```

Two CT scans of one patient, in three dimensions:

```python
from biomedcv import ct, io, volume

before, after = io.read_dicom("scan_1"), io.read_dicom("scan_2")
result = volume.align(before, after)
result.error                               # expected error in millimetres
moved = volume.warp(after, result.matrix, like=before, outside=-1000)
io.write_nifti(moved, "scan_2_on_scan_1.nii.gz")

ct.lungs(before).millilitres
```

`read_dicom` stops with an error if slices are missing, double or tilted, because volumes and distances would be wrong. Names and other patient data are not read into the result.

The Rust compiler is needed to build the package. The packages are not on PyPI or crates.io yet.

## Tests

Basic functions are compared with independent libraries on random images: SciPy, scikit-image, scikit-learn and OpenCV. Files are compared with nibabel. The other tests use images with a known answer, strange input such as empty or flat images, and the rule that trusted results have smaller errors.

| Part | Tests | Lines covered |
|---|---|---|
| Rust | 36 | 97% |
| Python | 420 | 94% |

Many Python tests are the same check on different random images.

## Results

The numbers come from the scripts in `python/examples`. The movement is always synthetic, because only then the true answer is known.

### CT and MRI in three dimensions

Real scans, moved by a known amount, with 3 mm between slices, noise and a different brightness. 10 cases in each row. The error is measured at the corner of the scan where it is largest.

| Scan | Movement | Median error | Largest error | Expected error | Time | SimpleITK, median | SimpleITK, largest | SimpleITK, time |
|---|---|---|---|---|---|---|---|---|
| MRI, average brain | up to 10 mm, 5 degrees | 0.11 mm | 0.17 mm | 0.15 mm | 3.4 s | 0.82 mm | 1.81 mm | 5.1 s |
| MRI, average brain | up to 30 mm, 15 degrees | 0.12 mm | 0.17 mm | 0.15 mm | 3.1 s | 1.09 mm | 2.24 mm | 5.4 s |
| CT, example_ct | up to 10 mm, 5 degrees | 0.10 mm | 0.13 mm | 0.15 mm | 2.1 s | 1.33 mm | 1.71 mm | 1.3 s |
| CT, example_ct | up to 30 mm, 15 degrees | 0.12 mm | 0.17 mm | 0.15 mm | 2.2 s | 1.40 mm | 1.83 mm | 1.3 s |

SimpleITK was used with common settings that were not tuned for this task, so it can do better.

Lungs in a real abdominal CT that shows only the lower edge of the lungs, compared with the lobes from TotalSegmentator: Dice 0.87, 92 ml against 116 ml. The thin edges are missed. The rule that separates lungs from bowel gas was adjusted on this scan, so this is not an independent test.

Grey and white matter in the MNI152 average brain, compared with its tissue maps:

| Added noise | Blur before | Dice, grey matter | Dice, white matter | Confidence |
|---|---|---|---|---|
| 0% | no | 0.92 | 0.89 | 0.71 |
| 0% | 1 mm | 0.89 | 0.86 | 0.69 |
| 5% | no | 0.88 | 0.83 | 0.69 |
| 5% | 1 mm | 0.89 | 0.86 | 0.69 |
| 10% | no | 0.80 | 0.74 | 0.66 |
| 10% | 1 mm | 0.89 | 0.85 | 0.69 |

An average brain is smoother than the scan of one person, so a real patient will be harder.

### Alignment of flat images

Real images, moved by a known amount, with noise and a different brightness. Small: up to 5% of the image and 5 degrees. Large: up to 20% and 15 degrees. 20 cases for each. A result is correct if no corner is wrong by more than one pixel.

| Image | Small movement | Large movement | OpenCV, small | OpenCV, large | Wrong, and the expected error was below 0.5 |
|---|---|---|---|---|---|
| CT, body | 100% | 100% | 100% | 95% | 0 of 40 |
| MRI, small sample | 100% | 100% | 100% | 95% | 0 of 40 |
| MRI, brain | 100% | 100% | 100% | 90% | 0 of 40 |
| Microscopy, cell nuclei | 100% | 100% | 100% | 25% | 0 of 40 |
| Microscopy, dividing cells | 100% | 100% | 50% | 0% | 0 of 40 |
| Microscopy, one cell | 100% | 100% | 100% | 10% | 0 of 40 |
| Histology, stained tissue | 100% | 100% | 100% | 90% | 0 of 40 |
| Histology, skin | 100% | 100% | 100% | 5% | 0 of 40 |
| Retina photo | 100% | 100% | 45% | 35% | 0 of 40 |

OpenCV is `findTransformECC` without a starting guess. It is made for small movements, so a program with several scales would do better than this column.

The expected error includes a fixed part of 5% of a pixel (or voxel), because values between pixels are only an estimate. This part was measured on the images in these tables.

### Cells

20 synthetic images in each row.

| Share of touching cells | True number | Without separation | With separation | Mean error | Cells found (IoU above 0.5) |
|---|---|---|---|---|---|
| 0% | 60 | 56.1 | 60.0 | 0.0 | 100.0% |
| 40% | 60 | 37.2 | 59.2 | 0.8 | 97.1% |
| 70% | 60 | 24.6 | 57.6 | 2.4 | 90.8% |

Real image (human_mitosis from scikit-image): 297 nuclei, threshold confidence 0.77.

The real image has no reference count here, so this number is not checked.

### Stiff area in ultrasound-like video

20 videos in each row. AUC 0.5 is a guess and 1 is perfect. The stiff area is four times stiffer than the tissue around it.

| Strongest press | Noise | AUC | Dice of the outline, mean (lowest) |
|---|---|---|---|
| 3% | 20 dB | 0.98 | 0.88 (0.79) |
| 3% | 10 dB | 0.98 | 0.87 (0.78) |
| 3% | 5 dB | 0.97 | 0.84 (0.72) |
| 1% | 20 dB | 0.96 | 0.81 (0.63) |
| 1% | 10 dB | 0.93 | 0.76 (0.60) |
| 1% | 5 dB | 0.84 | 0.59 (0.17) |

### Movement in other images

Real images, moved by a known field, with noise. Numbers are the mean error in pixels, lower is better.

| Image | No tracking | All points | Trusted points | Share trusted | After filling | Optical flow |
|---|---|---|---|---|---|---|
| CT, body | 1.94 | 0.92 | 0.89 | 56% | 0.77 | 0.59 |
| MRI, small sample | 1.94 | 0.63 | 0.55 | 72% | 0.54 | 0.54 |
| MRI, brain | 1.94 | 3.52 | 1.07 | 35% | 0.92 | 1.27 |
| Microscopy, cell nuclei | 1.94 | 0.27 | 0.19 | 82% | 0.17 | 0.24 |
| Microscopy, dividing cells | 1.94 | 2.15 | 0.22 | 57% | 0.28 | 0.64 |
| Microscopy, one cell | 1.94 | 2.80 | 1.75 | 7% | 1.19 | 1.16 |
| Histology, stained tissue | 1.94 | 0.22 | 0.17 | 95% | 0.13 | 0.11 |
| Histology, skin | 1.94 | 1.07 | 0.24 | 59% | 0.59 | 0.38 |
| Retina photo | 1.94 | 3.19 | 1.13 | 18% | 1.00 | 1.02 |

Smooth images, such as the retina, are difficult: few points can be trusted, and ordinary optical flow is as good or better.

### Approaching object

Synthetic scenes with a flat textured object. The size rule warns when the object is wide, 200 or 100 pixels. The other column warns when contact is less than 3 seconds away.

| Scene | Scenes | Size rule warns (200 px) | Size rule warns (100 px) | Time to contact warns |
|---|---|---|---|---|
| contact within 3 s | 50 | 34% | 76% | 98% |
| contact in 4 to 10 s | 50 | 32% | 76% | 0% |
| same distance | 50 | 30% | 84% | 0% |
| drives away | 50 | 36% | 82% | 0% |

Median error of the time to contact, when contact is within 3 s: 1%.
The true time was between the earliest and the latest value in 100% of 100 answers.

These scenes are much easier than a real road: the object is flat, its first position is given, and nothing covers it.

## Known limits

- No test on real video with a known movement, and none on two real scans of one patient.
- The outline always shows the largest stiff area, even if it is only noise.
- The map is relative. It does not give stiffness in kilopascals.
- Dense groups of cells are still joined sometimes, when the gap between three cells is closed by the blur.
- The areas in `ct` come from simple rules, not from a trained model. `ct.dense` cannot tell bone from blood with contrast agent, and `ct.lungs` misses dense parts of a sick lung.
- `mri.tissues` needs a mask of the brain and does not correct uneven brightness.
- `split_touching`, `track` and `strain` work on flat images only.
- `align` works for images of the same kind. It does not align CT with MRI.
- A frame of 640 x 480 takes about 0.2 seconds for `track` on two processor cores.

## Background

The ideas come from two earlier programs in [sonarspring](https://github.com/alexff91/sonarspring): ultrasound elastography (2012 to 2014) and IDAS, a driver warning system (2017). The code here is new.

A. V. Fedorov, V. V. Potekhin. [Intelligent processing algorithm of ultrasound images in biomedicine](https://infocom.spbstu.ru/userfiles/files/articles/2014/1/2_fedorov.pdf). 2014, in Russian.

## License

Apache License 2.0
