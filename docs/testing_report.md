# NeuroSeg - Phase 6 test report

Date: 17 November 2026. Tested on Linux with Python 3.11 and the exact versions in
`requirements.txt`. Windows 11 was **not** run directly; see section 6 for the manual
checklist to run on your own machine.

> These are software tests. They check that the code behaves correctly. They are
> **not** research results and contain no accuracy figures. No ground-truth masks
> were available for the real sample files, so Dice / IoU / sensitivity /
> specificity could not be calculated for them.

## 1. Summary

| Area | Result |
| --- | --- |
| Automated test suite (`pytest -q`) | **72 passed**, 0 failed, 0 warnings from project code |
| Windows / Python 3.11 wheels for every pinned package | All available |
| Random-parameter fuzz (120 combinations, all 4 algorithms) | No crashes; every failure is a clear user-facing message |
| Real public sample files | All loaded and processed without crashes |
| Streamlit pages (AppTest) | All 9 pages render with no data; full workflow passes |
| Browser walkthrough (Playwright, headless Chromium) | Upload, preprocess, segment, compare, evaluate, save, PDF, download, history, delete: no errors |

## 2. Windows wheel check

`pip download --only-binary=:all: --platform win_amd64 --python-version 3.11` was run for
every package in `requirements.txt`. A pre-built Windows wheel exists for each one, so
`pip install -r requirements.txt` needs no C compiler on Windows. OpenCV is pinned to
`opencv-python-headless 4.14.0.94` (`cp37-abi3-win_amd64`), not 5.x.

## 3. Automated tests

| File | What it checks |
| --- | --- |
| `test_image_loader.py` | PNG/JPG/TIFF/NIfTI decoding, multi-page TIFF as volume, 3D never treated as 2D, 4D volume choice, channel choice, renamed/corrupt files, ground-truth shape check |
| `test_preprocessing.py` | Each filter, step order, odd-kernel validation |
| `test_segmentation.py` | Global, adaptive, Otsu, watershed (incl. splitting two touching discs), polarity |
| `test_region_analysis.py` | Area, perimeter, circularity <= 1, contrast ring, filtering and ranking |
| `test_metrics.py` | Dice, IoU, sensitivity, specificity, undefined cases return "undefined", never 0 or 1 |
| `test_database.py` | Save, list, delete with cascade, shared uploads kept, relative paths |
| `test_report.py` | PDF builds with and without ground truth and comparison |
| `test_robustness.py` (new) | 16-bit, float, RGBA, 3-identical-channel, 1x1 and 8x8 images, constant images, 120 random parameter sets, head-coverage check |
| `test_app_pages.py` (new) | Streamlit AppTest: every page with an empty session, then a full workflow with a temporary database |

## 4. Real public sample files

| File (source) | Type | Outcome |
| --- | --- | --- |
| `brain.tiff` (scikit-image data) | 16-bit multi-page TIFF, CT-like head | Loaded as a volume, slice picker shown. See limitation L1. |
| `anatomical.nii` (NiBabel test data) | 3D NIfTI-1 | Loaded, all three axes sliceable |
| `example4d.nii.gz` (NiBabel) | 4D NIfTI-1 | Volume picker shown before slice picker |
| `example_nifti2.nii.gz` (NiBabel) | 4D NIfTI-2 | Loaded (checked again after the in-memory loader change) |
| `standard.nii.gz` (NiBabel) | Tiny test volume | Clear error message for slices with one value |
| MNI152 T1 template (nilearn) | Skull-stripped 3D NIfTI | Brain region correct with brain extraction off |

## 5. Bugs found and fixed in this phase

| # | Problem | Fix |
| --- | --- | --- |
| 1 | NIfTI files were written to a temporary file with `delete=False`. On Windows these files were never removed and piled up in the temp folder. | NIfTI is now decoded fully in memory (`gzip` + `Nifti1Image/Nifti2Image.from_bytes`). No temporary files. |
| 2 | A NumPy 2 deprecation warning when reading NIfTI data. | Data is read with `get_fdata(dtype=float32)`. |
| 3 | On images where brain extraction keeps the skull, nothing told the user. | New `head_coverage()` check; the Preprocessing page warns when the brain region covers more than 97% of the head. |

## 6. Limitations found (for the paper's discussion)

* **L1 - bright skull (CT-like images).** Brain extraction assumes MRI, where the skull is
  dark or thin. On `brain.tiff` the bright skull was kept, or on top slices only a fragment
  (1.4% of the image) survived, which raises a clear error. The new warning flags the first case.
* **L2 - healthy tissue gives candidates.** On a healthy brain (MNI template), Otsu and
  watershed mark white-matter areas as candidate regions. Thresholding finds bright areas,
  not abnormal ones; this is expected classical behaviour and must be stated in the paper.
* **L3 - no ground truth in the samples.** None of the files above has a tumour mask, so no
  quantitative accuracy could be calculated. Quantitative evaluation needs a dataset with
  masks, such as the LGG Segmentation dataset (see `data/samples/README.md`).

## 7. Windows 11 manual test checklist

Tick each line on your own PC.

**Install**
- [ ] `py -3.11 --version` shows Python 3.11.x (64-bit)
- [ ] `py -3.11 -m venv .venv` then `.venv\Scripts\activate` works (if PowerShell blocks it: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)
- [ ] `pip install -r requirements.txt` finishes with no compiler errors
- [ ] `pytest -q` shows 72 passed

**App**
- [ ] `streamlit run app.py` opens http://localhost:8501
- [ ] Dashboard shows zero analyses on first start
- [ ] Upload a PNG/JPG: preview and image details appear
- [ ] Upload an LGG `.tif`: a channel selector appears
- [ ] Upload a `.nii.gz`: axis and slice selectors appear, and nothing runs before a slice is chosen
- [ ] Upload a renamed text file (e.g. `notes.txt` renamed to `x.png`): a clear error, no crash
- [ ] Preprocessing: each toggle changes the "Preprocessed" image; Reset restores defaults
- [ ] Segmentation: all four algorithms run; the overlay and candidate count update
- [ ] Region Analysis: table, zoom view and CSV download work
- [ ] Algorithm Comparison: four results side by side with timings
- [ ] Research Evaluation without a mask: the "accuracy cannot be calculated" message is shown
- [ ] Research Evaluation with the matching `_mask.tif`: Dice, IoU, sensitivity, specificity shown
- [ ] Save analysis to history: success message; `data\neuroseg.db` exists
- [ ] Report Generation: PDF downloads and opens in a PDF reader
- [ ] Analysis History: the saved row opens; delete (with the confirmation box) removes it and its files
- [ ] Close and reopen the app: history is still there
- [ ] After NIfTI uploads, `%TEMP%` has no leftover `.nii` files
