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
| motion | Movement between two images. Every point has a confidence from 0 to 1 |
| strain | How much tissue is deformed, from many pairs of frames, and the outline of the stiffest area |
| approach | Is an object coming closer, and when would it arrive |
| measure | Dice, IoU, sensitivity, precision, AUC, border distance in millimetres, SSIM, PSNR |
| synth (Python) | Synthetic ultrasound-like video and cells with a known answer |

It works on two-dimensional grey images. Three-dimensional volumes and file formats such as DICOM are not covered: use pydicom or nibabel to read files.

## Quick start

```
git clone https://github.com/alexff91/biomedcv
cd biomedcv/python
pip install ".[video]"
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

The Rust compiler is needed to build the package. The packages are not on PyPI or crates.io yet.

## Tests

Basic functions are compared with independent libraries on random images: SciPy, scikit-image, scikit-learn and OpenCV. The other tests use images with a known answer, strange input such as empty or flat images, and the rule that trusted results have smaller errors.

| Part | Tests | Lines covered |
|---|---|---|
| Rust | 28 | 98% |
| Python | 319 | 94% |

Many Python tests are the same check on different random images.

## Results

The numbers come from the scripts in `python/examples`. The movement is always synthetic, because only then the true answer is known.

### Alignment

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

On smooth images, such as the retina, the expected error is too small: about 0.03 pixels where the true error is about 0.1.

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

- No test on real video with a known movement yet. This is the next step.
- The outline always shows the largest stiff area, even if it is only noise.
- The map is relative. It does not give stiffness in kilopascals.
- Dense groups of cells are still joined sometimes, when the gap between three cells is closed by the blur.
- `align` works for images of the same kind. It does not align CT with MRI.
- A frame of 640 x 480 takes about 0.2 seconds for `track` on two processor cores.

## Background

The ideas come from two earlier programs in [sonarspring](https://github.com/alexff91/sonarspring): ultrasound elastography (2012 to 2014) and IDAS, a driver warning system (2017). The code here is new.

A. V. Fedorov, V. V. Potekhin. [Intelligent processing algorithm of ultrasound images in biomedicine](https://infocom.spbstu.ru/userfiles/files/articles/2014/1/2_fedorov.pdf). 2014, in Russian.

## License

Apache License 2.0
