# NeuroSeg

**Brain Tumour Region Detection and Segmentation Using Traditional Image Processing Techniques**

NeuroSeg is a B.Tech CSE research prototype that investigates how far classical
image processing can go in isolating suspicious regions in 2D brain MRI slices,
and compares four standard segmentation methods. An **optional AI (U-Net)**
model, trained by the author on the Kaggle LGG dataset, can be run next to
them for comparison; everything else is classical image processing.

### Optional AI (U-Net)

1. `pip install -r requirements-ai.txt` (CPU PyTorch, no graphics card needed).
2. Copy your trained `model.pth` into the `models/` folder (`NeuroSeg/models/model.pth`).
3. Restart the app. "AI (U-Net)" now runs on the Segmentation and Comparison pages.

Reported by the author: Dice 0.747 on tumour-containing FLAIR slices of 20
held-out LGG patients. This is a validation figure on that dataset only, not a
clinical accuracy. Without PyTorch or the weights the app works as before and the
U-Net option explains what is missing.

> **Academic research prototype. Not a medical device. Not for diagnosis or
> clinical decisions.** Detected areas are *candidate regions* for review,
> never confirmed tumours.

## Project status

| Phase | Content | Status |
| --- | --- | --- |
| 1 | Scope, architecture, workflow, folder structure | Done |
| 2 | Module roles and interfaces | Done |
| 3 | Backend image-processing modules, tests, command-line scripts | Done |
| 4 | Streamlit interface (animated landing page + 9 pages) | Done |
| 5 | SQLite history and PDF reports | Done |
| 6 | Full application testing (see `docs/testing_report.md`) | Done |
| 7 | Research methodology and paper draft (see `docs/research/paper_draft.md`) | **Draft done (this version); results pending a dataset run** |

## Pipeline

1. **Load and validate** - PNG, JPG, TIFF (incl. multichannel and multi-page), NIfTI `.nii` / `.nii.gz` (one slice at a time)
2. **Preprocess** - median filter, Gaussian filter, contrast stretch, CLAHE, normalisation
3. **Brain extraction** - Otsu + erosion + largest component + hole filling (skull removal)
4. **Segmentation** - global threshold, adaptive threshold, Otsu threshold or marker-controlled watershed
5. **Morphological refinement** - opening, closing, hole filling, small-object removal
6. **Contour detection and region analysis** - area, perimeter, centroid, bounding box, circularity, solidity, eccentricity, extent, intensity, contrast
7. **Evaluation** - Dice, IoU, sensitivity, specificity, *only* when a ground-truth mask is supplied

## Installation (Windows 11, VS Code)

1. Install **Python 3.11 (64-bit)** from python.org. During setup tick *"Add python.exe to PATH"*.
2. Open the `NeuroSeg` folder in VS Code, then open a terminal (**Terminal > New Terminal**).
3. Create and activate a virtual environment, then install the packages:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell refuses to run `activate`, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

4. In VS Code press `Ctrl+Shift+P` > **Python: Select Interpreter** and pick the `.venv` interpreter.

## Running the application

```bat
.venv\Scripts\activate
streamlit run app.py
```

Your browser opens at http://localhost:8501 on the **landing page**: a
scroll-driven introduction built around an animated 3D brain. Click
*Open the app* (or any feature on the page) to enter the app. The landing page
needs a browser with WebGL (any recent Chrome, Edge or Firefox); it respects the
operating system's "reduce motion" setting.

Inside the app, work through the sidebar in order:
**MRI Upload → Preprocessing → Segmentation → Region Analysis**, then
**Algorithm Comparison** and **Research Evaluation** (upload the ground-truth
mask of the same image to get Dice, IoU, sensitivity and specificity).
Stop the app with `Ctrl+C` in the terminal.

**Colour mode.** The *Colour mode* switch in the sidebar offers **Dark** (the default,
matching the landing page), **Light** (warm ivory pages) and **Mixed** (light pages
with the dark sidebar). The page reloads once to apply it, and the choice is kept
until the app is stopped.

**Saving and reports.** On the Segmentation page, *Save analysis to history*
stores the analysis in `data\neuroseg.db` (SQLite) and its images in
`data\processed\<id>\`; the original upload is kept once in `data\uploads\`.
*Report Generation* builds a PDF in `data\reports\` (saving the analysis first
if needed) and offers it for download. *Analysis History* lists, filters,
shows and deletes saved analyses; deleting also removes their files.
To start with an empty history, close the app and delete `data\neuroseg.db`.

### Landing page (optional: only if you change it)

The app uses the already built file `assets/landing/landing.js`, so Node.js is
**not** needed to run NeuroSeg. To edit the landing page, install Node.js 20+, then:

```bat
cd frontend\landing
npm install
npm run build
```

Its MRI pictures are made by NeuroSeg's own pipeline from the MNI ICBM152 2009
template (an averaged atlas brain, not a patient): `pip install nilearn` and run
`python scripts\make_landing_assets.py`. Segmentation pictures and example metrics
use NeuroSeg's synthetic test phantom; they are demonstrations, not research results.

## Testing the backend

```bat
pytest -v
```

All 72 tests should pass. The tests use synthetic images generated in code (a
bright ellipse inside a brain-like disc with a skull ring); they check that
the code is correct and are not research results.

Run the full pipeline on one image:

```bat
python scripts\analyse_image.py path\to\image.tif --channel 1 --algorithm otsu
python scripts\analyse_image.py path\to\image.tif --channel 1 --mask path\to\image_mask.tif --compare
```

Output images are written to `data\processed\cli\`.

Evaluate all algorithms on a dataset with masks:

```bat
python scripts\batch_evaluate.py --help
```

See `data\samples\README.md` for where to obtain legitimate datasets.

## Folder structure

```
NeuroSeg/
├── config.py                 paths, limits, default parameters
├── core/                     image processing (no Streamlit imports)
│   ├── models.py             shared dataclasses
│   ├── errors.py             user-facing exceptions
│   ├── image_loader.py       stage 1
│   ├── preprocessing_engine.py  stage 2
│   ├── brain_mask.py         stage 3
│   ├── threshold_segmentation.py, watershed_segmentation.py  stage 4
│   ├── morphological_processing.py  stage 5
│   ├── region_analysis.py    stage 6
│   ├── metrics.py            stage 7
│   ├── pipeline.py           runs stages 2-7, algorithm registry
│   └── comparison_engine.py  all algorithms on one image
├── utils/                    image helpers, validation
├── scripts/                  analyse_image.py, batch_evaluate.py, make_landing_assets.py
├── tests/                    pytest suite
├── data/                     uploads, processed outputs, reports (git-ignored)
├── app.py                    Streamlit entry point and sidebar navigation
├── app_pages/                landing page + the nine pages
├── ui/                       theme, shared components, session state, page glue
├── assets/                   styles.css, logo.svg, head_mri.svg
│   └── landing/              built landing page (landing.js, landing.css) and its MRI images
├── frontend/landing/         landing page source (React Three Fiber, Drei, GSAP, Framer Motion)
├── .streamlit/config.toml    navy / white / soft-blue theme
├── database/                 schema.sql, db_manager.py (SQLite history)
├── reporting/                pdf_generator.py (ReportLab), figures.py (Matplotlib)
├── docs/testing_report.md    Phase 6 test report and Windows checklist
└── docs/research/            paper_draft.md and pipeline.png (Phase 7)
```
