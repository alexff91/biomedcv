import nibabel
import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy import ndimage

from biomedcv import ct, io, mri, volume as vol
from biomedcv.volume import Volume


def chest(seed=0):
    """A made-up chest: body, table, two lungs with vessels, spine, and gas in the bowel."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:40, 0:120, 0:140]
    ball = lambda cz, cy, cx, rz, ry, rx: ((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1
    values = np.full(z.shape, -1000.0)
    values[((y - 58) / 42) ** 2 + ((x - 70) / 60) ** 2 <= 1] = 40
    values[(y > 108) & (y < 112)] = 150  # table
    lungs = ball(26, 55, 42, 12, 25, 17) | ball(26, 55, 98, 12, 25, 17)
    values[lungs] = -820
    values[lungs & (np.hypot(y - 55, x - 42) < 2.5)] = 45  # vessel
    values[np.hypot(y - 88, x - 70) < 7] = 400  # spine
    values[ball(6, 45, 70, 4, 10, 16)] = -1000  # gas
    values = ndimage.gaussian_filter(values, 0.6) + rng.normal(0, 15, values.shape)
    return Volume(values.astype(np.float32), (5, 2, 2)), lungs


@pytest.mark.parametrize("seed", range(3))
def test_lungs_body_and_dense_areas(seed):
    scan, truth = chest(seed)
    truth = scan.with_values(truth)
    found = ct.lungs(scan)
    assert vol.dice(found, truth) > 0.95 and found.millilitres == pytest.approx(truth.millilitres, rel=0.05)
    assert not found.values[:11].any()  # the gas is left out
    body = ct.body(scan)
    assert not body.values[:, 106:].any() and body.values[truth.values].all()  # no table, lungs inside
    dense = ct.dense(scan)
    assert dense.values[:, 88, 70].all() and not dense.values[:, 106:].any()


def test_window():
    v = Volume(np.array([[[-1000, -160, 40, 240, 3000]]]))
    assert ct.window(v, "soft").values.tolist() == [[[0, 0, 128, 255, 255]]]
    assert ct.window(v, 0, 2000).values[0, 0, 0] == 0
    for wrong in (("skin",), (0, 0)):
        with pytest.raises(ValueError):
            ct.window(v, *wrong)


def test_values_that_are_not_ct_are_an_error():
    with pytest.raises(ValueError, match="Hounsfield"):
        ct.lungs(Volume(np.zeros((5, 5, 5))))


def test_ct_without_a_patient():
    empty = Volume(np.full((5, 20, 20), -1000.0))
    assert not ct.body(empty).values.any() and not ct.lungs(empty).values.any() and not ct.dense(empty).values.any()


@pytest.mark.parametrize("seed", range(4))
def test_tissues(seed):
    rng = np.random.default_rng(seed)
    truth = np.digitize(ndimage.gaussian_filter(rng.normal(size=(20, 40, 40)), 3), (-0.02, 0.02)) + 1
    values = np.choose(truth - 1, (300, 700, 1100)) + rng.normal(0, 60, truth.shape)
    scan, mask = Volume(values), Volume(np.ones(truth.shape, bool))
    mask.values[:, :3] = False
    labels, confidence = mri.tissues(scan, mask)
    assert (labels.values == truth)[mask.values].mean() > 0.99 and confidence > 0.9
    assert (labels.values[~mask.values] == 0).all()
    _, noise = mri.tissues(scan.with_values(rng.normal(size=truth.shape)), mask, 2)
    assert noise < 0.75
    with pytest.raises(ValueError):
        mri.tissues(scan, scan.with_values(np.zeros(truth.shape, bool)))


def test_classes_agree_with_scikit_image():
    from skimage.filters import threshold_multiotsu
    rng = np.random.default_rng(0)
    for classes in (2, 3, 4):
        a = np.clip(np.concatenate([rng.normal(c, 12, 900) for c in np.linspace(40, 210, classes)]), 0, 255).round()
        scan = Volume(a.reshape(1, 1, -1))
        labels, _ = mri.tissues(scan, scan.with_values(np.ones(scan.values.shape, bool)), classes)
        low, high = np.percentile(a.astype(np.float32), (0.5, 99.5))
        scaled = np.clip((a - low) / (high - low) * 255, 0, 255).round().astype(np.uint8)
        assert np.array_equal(labels.values.ravel(), 1 + np.digitize(scaled, threshold_multiotsu(scaled, classes), right=True))


def test_nifti_there_and_back(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.integers(-1000, 2000, (12, 20, 30)).astype(np.int16)
    # Stored from right to left, as many scanners do.
    affine = np.array([[-0.8, 0, 0, 90], [0, 0.9, 0, -70], [0, 0, 2.5, 11], [0, 0, 0, 1.0]])
    nibabel.save(nibabel.Nifti1Image(values, affine), tmp_path / "scan.nii.gz")
    v = io.read_nifti(tmp_path / "scan.nii.gz")
    assert v.values.shape == (30, 20, 12) and v.spacing == pytest.approx((2.5, 0.9, 0.8))
    # The same voxel is at the same place in the patient.
    for index in ((3, 4, 5), (29, 0, 11)):
        there = v.affine @ [*index, 1]
        i, j, k = np.round(np.linalg.solve(affine, there)[:3]).astype(int)
        assert v.values[index] == values[i, j, k]
    io.write_nifti(v.with_values(v.values > 0), tmp_path / "mask.nii.gz")
    again = io.read_nifti(tmp_path / "mask.nii.gz")
    assert np.array_equal(again.values > 0, v.values > 0) and np.allclose(again.affine, v.affine, atol=1e-4)
    nibabel.save(nibabel.Nifti1Image(np.zeros((3, 3, 3, 2), np.float32), np.eye(4)), tmp_path / "four.nii")
    with pytest.raises(ValueError, match="dimensions"):
        io.read_nifti(tmp_path / "four.nii")


def write_series(folder, values, places, series="1", spacing=(0.7, 0.6), orientation=(1, 0, 0, 0, 1, 0), uid=None):
    uid = uid or generate_uid()
    names = np.random.default_rng(0).permutation(len(places))  # the names do not follow the order
    for name, plane, place in zip(names, values, places):
        d = pydicom.Dataset()
        d.file_meta = FileMetaDataset()
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.file_meta.MediaStorageSOPClassUID = d.SOPClassUID = CTImageStorage
        d.file_meta.MediaStorageSOPInstanceUID = d.SOPInstanceUID = generate_uid()
        d.SeriesInstanceUID, d.SeriesNumber, d.Modality = uid, series, "CT"
        d.ImagePositionPatient, d.ImageOrientationPatient = [float(p) for p in place], list(orientation)
        d.PixelSpacing, d.RescaleSlope, d.RescaleIntercept = list(spacing), 2, -1024
        d.Rows, d.Columns = plane.shape
        d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit, d.PixelRepresentation = 15, 0
        d.PixelData = plane.astype(np.uint16).tobytes()
        d.save_as(folder / f"{series}-{name}.dcm", enforce_file_format=True)


def stack(count=8):
    return np.random.default_rng(1).integers(0, 1500, (count, 10, 12))


def test_dicom(tmp_path):
    values = stack()
    write_series(tmp_path, values, [(-30, -40, 5 + 2.5 * k) for k in range(8)])
    (tmp_path / "notes.txt").write_text("not an image")
    v = io.read_dicom(tmp_path)
    assert np.array_equal(v.values, values * 2 - 1024) and v.spacing == pytest.approx((2.5, 0.7, 0.6))
    # Slice 3, row 4, column 5 in DICOM: x = -30 + 5 * 0.6, y = -40 + 4 * 0.7, z = 12.5. NIfTI turns x and y.
    assert v.affine @ [3, 4, 5, 1] == pytest.approx([27, 37.2, 12.5, 1])


def test_dicom_and_nifti_agree(tmp_path):
    write_series(tmp_path, stack(), [(-30, -40, 5 + 2.5 * k) for k in range(8)])
    v = io.read_dicom(tmp_path)
    io.write_nifti(v, tmp_path / "scan.nii")
    again = io.read_nifti(tmp_path / "scan.nii")
    here = again.affine @ [2, 3, 4, 1]
    i, j, k = np.round(np.linalg.solve(v.affine, here)[:3]).astype(int)
    assert again.values[2, 3, 4] == v.values[i, j, k]


def test_dicom_from_the_side(tmp_path):
    values = stack(5)
    write_series(tmp_path, values, [(3 * k, 0, 0) for k in range(5)], orientation=(0, 1, 0, 0, 0, -1))
    v = io.read_dicom(tmp_path)
    assert v.spacing[0] == pytest.approx(3)
    first_place = v.affine @ [0, 0, 0, 1]
    k = int(round(-first_place[0] / 3))
    assert np.array_equal(v.values[0], values[k] * 2 - 1024)


@pytest.mark.parametrize("places, message", [
    ([(0, 0, z) for z in (0, 2, 4, 8, 10)], "evenly"),
    ([(0, 0, z) for z in (0, 2, 2, 4, 6)], "same position"),
    ([(0, z, 2 * z) for z in range(5)], "tilt"),
])
def test_dicom_with_problems(tmp_path, places, message):
    write_series(tmp_path, stack(5), places)
    with pytest.raises(ValueError, match=message):
        io.read_dicom(tmp_path)


def test_dicom_with_several_series(tmp_path):
    for series in ("1", "2"):
        write_series(tmp_path, stack(4), [(0, 0, k) for k in range(4)], series)
    with pytest.raises(ValueError, match="several series"):
        io.read_dicom(tmp_path)
    assert io.read_dicom(tmp_path, series=2).values.shape == (4, 10, 12)
    with pytest.raises(ValueError, match="no slices"):
        io.read_dicom(tmp_path, series=7)


def test_dicom_with_mixed_sizes(tmp_path):
    uid = generate_uid()
    write_series(tmp_path, stack(3), [(0, 0, k) for k in range(3)], "1", uid=uid)
    write_series(tmp_path, stack(3)[:, :8], [(0, 0, 3 + k) for k in range(3)], "2", uid=uid)
    with pytest.raises(ValueError, match="different sizes"):
        io.read_dicom(tmp_path)
