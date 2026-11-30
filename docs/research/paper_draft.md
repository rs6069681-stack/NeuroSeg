# NeuroSeg: Brain Tumour Candidate-Region Segmentation in MRI Using Traditional Image Processing

Draft · Nov 17, 2026 · @Aryan

> **Status of this draft.** Sections 1 to 4, 6 and 7 are complete. Section 5 (Results) has no numbers yet: no dataset with ground-truth masks could be downloaded while writing, so every value must come from running `scripts/batch_evaluate.py` on such a dataset. No result in this paper may be estimated or copied from other work. Reference details are checked in the verification table at the end.

## Abstract

Accurate delineation of brain tumours in magnetic resonance imaging (MRI) is a prerequisite for treatment planning and follow-up, yet manual outlining is slow and varies between experts. Most recent automatic methods rely on deep learning, which needs large labelled datasets, GPU hardware and offers limited transparency. This work asks how far *traditional* image processing can go on the same task. We present **NeuroSeg**, an open, interactive prototype that segments candidate abnormal regions in 2D brain MRI slices without any machine learning. The pipeline combines median and Gaussian denoising, contrast-limited adaptive histogram equalisation (CLAHE), a threshold-and-morphology brain extraction step, four interchangeable segmentation methods (global, adaptive and Otsu thresholding, and marker-controlled watershed), morphological refinement and contour-based region analysis. When a ground-truth mask is available, it reports the Dice coefficient, Jaccard index (IoU), sensitivity and specificity, with specificity computed inside the brain region only. We describe the method, the evaluation protocol and the software design, and we report the limitations observed during testing on public sample images: brain extraction fails on images with a bright skull, and thresholding marks bright healthy tissue as candidate regions. Quantitative results on the LGG Segmentation dataset are pending \[fill in after evaluation\]. NeuroSeg is a research and teaching tool, not a diagnostic device.

**Keywords:** brain MRI, tumour segmentation, Otsu thresholding, watershed transform, mathematical morphology, CLAHE, skull stripping, Dice coefficient

## 1. Introduction

MRI is the main imaging method for brain tumours because it shows soft tissue at high contrast and offers several sequences (T1, T2, FLAIR, contrast-enhanced T1) that show different tumour parts \[3, 4\]. Outlining the tumour by hand is slow, and experts do not fully agree with each other: in the BRATS benchmark, Dice overlap between human raters ranged from roughly 74% to 85% \[5\]. This variation motivates automatic tools.

Recent automatic methods are dominated by deep learning. They need large labelled training sets and GPUs, and their decisions are hard to explain. Classical image processing makes every step visible and every parameter adjustable, runs on an ordinary laptop, and needs no training data. These properties make it useful as a baseline, a teaching tool and a pre-processing stage, even where it is less accurate.

This paper studies one question: **how well can a fully classical, training-free pipeline isolate candidate tumour regions in 2D brain MRI slices, and how do four standard segmentation methods compare on the same images?** We break this into three research questions:

- **RQ1.** How do global, adaptive, Otsu and watershed segmentation compare in overlap with expert masks (Dice, IoU) under one shared preprocessing pipeline?
- **RQ2.** How much do the preprocessing and brain-extraction stages change the result?
- **RQ3.** In which kinds of image do classical methods fail, and why?

The contributions of this work are:

1. A documented, reproducible pipeline that uses only filtering, thresholding, morphology, watershed and contour analysis, with every parameter exposed.
2. An evaluation protocol that computes specificity inside the brain region, so that the empty background does not inflate it, and that reports a metric as undefined rather than 0 or 1 when its denominator is zero.
3. NeuroSeg, an open-source Streamlit application with analysis history, PDF reports and a batch-evaluation script, released for teaching and further research.
4. An honest account of failure cases found during testing.

**Scope.** NeuroSeg works on single 2D slices; a 3D volume is processed one chosen slice at a time. It outputs *candidate regions* for human review. It does not diagnose, grade or classify tumours, and it has not been validated for clinical use.

Section 2 reviews published work. Sections 3 and 4 describe our own method and evaluation protocol. Section 5 holds the results, Section 6 discusses limitations and Section 7 concludes.

## 2. Literature review

This section reports only what the cited works themselves state. Our own design choices are described separately in Section 3.

### 2.1 Surveys of brain tumour segmentation

Gordillo, Montseny and Sobrevilla \[3\] review MRI brain tumour segmentation. They separate tumour tissue (active tumour, oedema, necrosis) from normal tissue (grey matter, white matter, cerebrospinal fluid), note that tumours are usually easy to spot but hard to outline accurately and reproducibly, and expect interactive methods to stay dominant where errors are unacceptable. Bauer et al. \[4\] survey MRI-based segmentation, registration and modelling for brain tumours, with a focus on gliomas and routine clinical scans. They name tumour-induced changes in brain shape and the outlining of tumour sub-regions as key open challenges.

### 2.2 Benchmarks and datasets

The BRATS benchmark \[5\] compared 20 segmentation algorithms on 65 multi-contrast MR scans of glioma patients plus 65 simulated scans. Human raters disagreed noticeably (Dice about 74% to 85%). No single algorithm ranked first on every tumour sub-region, and a majority vote of several good algorithms beat each individual one. Buda, Saha and Mazurowski \[16\] studied lower-grade gliomas in 110 patients from The Cancer Genome Atlas. The FLAIR images and manual abnormality masks from that study are published as the *LGG Segmentation* dataset on Kaggle, which we adopt in Section 4. That study used deep learning; we use only its data and masks.

### 2.3 Thresholding

Otsu \[1\] proposed choosing the grey-level threshold that maximises the between-class variance of the histogram. The method needs no parameters and is the standard automatic global threshold. Sezgin and Sankur \[2\] group thresholding methods by the information they use (histogram shape, clustering, entropy, spatial correlation, local properties) and compare 40 methods on non-destructive testing and document images. Their benchmark does not include MRI, so their rankings cannot be assumed to carry over to brain images.

### 2.4 Contrast enhancement

Pizer et al. \[6\] describe adaptive histogram equalisation, which equalises contrast in local regions instead of over the whole image, and its variants. Contrast-limited AHE (CLAHE) clips each local histogram to limit noise amplification; Zuiderveld \[7\] published a widely used implementation. Standard textbook treatments of spatial filtering, histogram processing and morphology are given by Gonzalez and Woods \[8\].

### 2.5 Watershed and morphology

Vincent and Soille \[9\] give an efficient watershed algorithm based on simulating immersion of the image surface. Meyer and Beucher \[10\] describe morphological segmentation in which the watershed is computed from markers. Markers limit the over-segmentation that a plain watershed produces on noisy gradients. Suzuki and Abe \[17\] describe the border-following algorithm used to extract region contours; it is the algorithm implemented by OpenCV \[19\].

### 2.6 Brain extraction

Removing the skull and scalp is a common first step, because they can be as bright as lesions. Smith \[11\] introduced BET, which grows a deformable triangle mesh from inside the brain until it fits the brain surface. BET is a model-based method; the simpler threshold-and-morphology approach we use is discussed in Section 3.3.

### 2.7 Evaluation metrics

The Dice coefficient \[12\] and Jaccard index \[13\] both measure overlap. Taha and Hanbury \[14\] show that Jaccard is always lower than Dice except at 0 and 1, and that the two give the same ranking of systems, so reporting both adds little information. They also group specificity with metrics that count true negatives, which depend on how much background is included. Maier-Hein et al. \[15\] provide consensus recommendations (Metrics Reloaded) for choosing validation metrics according to the properties of the problem, and warn of common pitfalls.

### 2.8 Gap addressed

The surveys \[3, 4\] describe classical families in general terms, and benchmarks such as BRATS \[5\] focus on the strongest available methods. We found few openly available tools that put several classical methods side by side under one shared pipeline, with every parameter visible and with a clear statement of where they fail. NeuroSeg is built to fill that gap for teaching and baseline comparison. This is a claim about our own search, not a systematic review.

## 3. Methodology (our implementation)

Everything in this section describes NeuroSeg as built. It applies the published techniques of Section 2, but the combination, parameter defaults and evaluation rules are our own choices and are not taken from any one paper. Default values are those in `config.py`.

![NeuroSeg pipeline: 1 Load, 2 Preprocess, 3 Skull removal, 4 Segment, 5 Refine, 6 Region analysis, 7 Evaluate (with optional expert mask)](pipeline.png)

Stage 3 produces the brain region that limits stages 4 to 7; every algorithm in stage 4 receives the same preprocessed image, and stage 7 runs only when an expert mask is supplied.

### 3.1 Input and slice selection

NeuroSeg reads PNG, JPEG, TIFF (including multichannel and multi-page) and NIfTI (`.nii`, `.nii.gz`) files. A 3D or 4D volume is never treated as an image: the user must choose a volume, an axis and a slice. Multichannel TIFFs, such as the LGG dataset where three MRI sequences are stored as colour channels, let the user choose one channel instead of averaging them. Intensities of 8-bit images are divided by 255; other types are clipped to the 1st to 99th percentile of non-zero pixels and scaled to \[0, 1\], because raw MRI values have no fixed unit.

### 3.2 Preprocessing

Steps run in a fixed order, and each can be switched off: median filter (3 × 3) to remove impulse noise; Gaussian filter (5 × 5, σ = 1.0); optional linear contrast stretch (1st to 99th percentile); CLAHE (clip limit 2.0, 8 × 8 tiles) \[6, 7\]; and min-max normalisation.

### 3.3 Brain extraction

The skull and scalp are removed by a threshold-and-morphology method: Gaussian smoothing (σ = 2), Otsu threshold \[1\] to separate head from air, erosion with a disc of radius 5 px to cut thin links between brain and skull, keeping the largest 8-connected component, hole filling, and dilation by the same disc, limited to the filled head. If less than 5% of the image remains, the step stops with an error instead of returning a fragment. For data that are already skull-stripped (such as the LGG FLAIR images \[16\]) this step is switched off and the non-zero area of the image is used. The result is the **brain region (ROI)**. All later steps and all measurements are restricted to it.

### 3.4 Segmentation

Four methods are available. Each has a *polarity*: bright regions (the default, suited to FLAIR and T2) or dark regions.

| Method | Rule | Default parameters |
| --- | --- | --- |
| Global threshold | Pixels above a fixed grey level T | T = 170 (on a 0 to 255 scale) |
| Adaptive threshold | Pixel above its local Gaussian-weighted mean minus C | Block 51 × 51 px, C = −10 |
| Otsu threshold | T chosen by Otsu's criterion \[1\], computed only over ROI pixels | none |
| Marker-controlled watershed | Otsu mask → distance transform → markers → watershed on the Sobel gradient \[9, 10\] | Marker fraction 0.5, background dilation 3 px |

Otsu's threshold maximises the between-class variance, where ω₀ and ω₁ are the class probabilities and μ₀ and μ₁ the class means:

```latex
T^{*} = \arg\max_{T} \; \omega_0(T)\,\omega_1(T)\,\big[\mu_0(T) - \mu_1(T)\big]^2
```

For the watershed, sure-foreground markers are pixels whose distance to the background exceeds half of the maximum distance *within their own connected component*. Using the per-component maximum, rather than one global maximum, keeps small regions from losing their markers. Sure background is the complement of the Otsu mask dilated by 3 px. The watershed then floods the Sobel gradient from these markers, which can split touching regions.

### 3.5 Morphological refinement

The binary mask is cleaned by opening (disc, radius 2) to remove specks, closing (radius 3) to bridge small gaps, hole filling, and removal of components smaller than 50 px \[8\].

### 3.6 Region analysis

Each connected component is a *candidate region*. Its outer contour is found by border following \[17\] (OpenCV `findContours`). For each region we measure area (pixels, and mm² when the file gives pixel spacing), perimeter, centroid, bounding box, circularity 4πA / P² (capped at 1, since pixel perimeters are approximate), solidity, eccentricity, extent, mean and maximum intensity, and **contrast**: mean intensity inside the region minus the mean of a 5-pixel ring around it, inside the ROI and excluding other regions. Regions smaller than 50 px, or larger than half of the brain region (usually a sign of a failed threshold), are discarded. The remaining regions are ranked by area and numbered.

### 3.7 Implementation

NeuroSeg is written in Python 3.11 with NumPy, SciPy, scikit-image \[18\], OpenCV \[19\] and NiBabel. The interface uses Streamlit and Plotly; reports use ReportLab and Matplotlib; history is stored in SQLite. The core image-processing package has no user-interface code, so the same pipeline runs from the app, from the command line and from the batch-evaluation script. No machine-learning library is imported anywhere, including clustering methods such as k-means. The code is covered by 72 automated tests (Section 6.3).

## 4. Experimental setup and evaluation protocol

### 4.1 Dataset

The planned primary dataset is the LGG Segmentation dataset, the FLAIR images and manual FLAIR abnormality masks of 110 lower-grade glioma patients from The Cancer Imaging Archive (TCGA-LGG collection) released with Buda et al. \[16\] at [kaggle.com/mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/mateuszbuda/lgg-mri-segmentation). The images are already skull-stripped, so brain extraction is switched off (`--no-brain-mask`). Each `.tif` stores three sequences as colour channels; the FLAIR channel is used because the masks were drawn on FLAIR. Which channel holds FLAIR must be confirmed by inspecting a few images before the full run and stated in the final paper. \[Fill in: number of slices used, image size, and the licence terms on the Kaggle page.\]

### 4.2 Ground truth and slice groups

Many slices contain no abnormality. They are reported as a separate group, because Dice is 0 for any false detection and undefined when both masks are empty, so mixing them with tumour slices would distort the averages.

- **Group A, tumour slices** (mask not empty): Dice, IoU, sensitivity and specificity are reported.
- **Group B, empty slices** (mask empty): we report the share of slices with at least one candidate region and the mean false-positive area. These come from the `regions` and `fp` columns of the per-image results.

### 4.3 Metrics

With TP, FP, FN and TN counted per pixel, and TN counted **only inside the brain region**:

```latex
\mathrm{Dice} = \frac{2TP}{2TP + FP + FN} \qquad \mathrm{IoU} = \frac{TP}{TP + FP + FN} \qquad \mathrm{Sens} = \frac{TP}{TP + FN} \qquad \mathrm{Spec} = \frac{TN}{TN + FP}
```

If TN also counted the air around the head, specificity would be close to 1 for almost any result, because the background is so large \[14\]. Restricting TN to the brain region makes specificity measure false alarms in brain tissue. When a denominator is zero, the metric is recorded as *undefined* and left out of averages; the number of undefined cases is reported. Following \[14\], Dice is the main metric. IoU is reported for comparability with other work, but adds no ranking information.

### 4.4 Procedure

1. Every algorithm receives the identical preprocessed image and brain region for each slice, so differences come only from the segmentation method.
2. Default parameters (Section 3) are used for the main comparison. They were set on synthetic test images during development, not tuned on the dataset, so the results show out-of-the-box behaviour. Any later tuning must use a separate tuning subset of patients, and the results must be reported on the remaining patients.
3. For each algorithm we report mean, standard deviation and median of each metric over Group A. Per-patient averages are also reported, because slices from one patient are not independent.
4. Run time is the median of 5 repeated runs per slice (`timing_repeats`), measured with a high-resolution timer on a stated CPU.
5. RQ2 is answered by an ablation that switches off CLAHE, then the median filter, then morphological refinement, one at a time, on the same slices.
6. Paired differences between algorithms on the same slices are tested with the Wilcoxon signed-rank test, because Dice values are bounded and usually skewed.

### 4.5 Reproducing the experiment

```
python scripts\batch_evaluate.py --images path\to\lgg --pattern "*.tif" --recursive --mask-suffix _mask --channel 1 --no-brain-mask --out results\lgg.csv
```

The script writes per-slice results (`lgg.csv`), the per-algorithm summary (`lgg_summary.csv`) and the exact parameters used (`lgg_config.json`). These three files are the only allowed source for the numbers in Section 5. The script computes slice-level summaries only; per-patient averages, the ablation runs and the Wilcoxon tests must be computed separately from \`lgg.csv\`.

## 5. Results

**No quantitative results are reported yet.** The LGG dataset could not be downloaded in the environment where this draft was written. The tables below are templates: every cell must be filled from the files produced in Section 4.5, and none may be estimated. If the experiment is not run, this section must say that accuracy could not be measured, and the paper must not claim any.

### 5.1 Overlap with expert masks (Group A, tumour slices)

n = \[number of slices\] from \[number of patients\] patients. Values are mean ± SD (median).

| Algorithm | Dice | IoU | Sensitivity | Specificity (in brain) | Undefined cases | Median time (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| Global threshold | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| Adaptive threshold | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| Otsu threshold | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| Watershed | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |

### 5.2 False detections on slices without abnormality (Group B)

| Algorithm | Slices with any candidate (%) | Mean false-positive area (px) |
| --- | --- | --- |
| Global threshold | \[ \] | \[ \] |
| Adaptive threshold | \[ \] | \[ \] |
| Otsu threshold | \[ \] | \[ \] |
| Watershed | \[ \] | \[ \] |

### 5.3 Ablation (RQ2)

Mean Dice on Group A for the best algorithm from 5.1, with one stage switched off at a time: full pipeline \[ \], without CLAHE \[ \], without median filter \[ \], without morphological refinement \[ \].

### 5.4 Qualitative examples

&#91;Insert three figures exported from NeuroSeg: one slice where most methods agree with the mask, one where they over-segment, and one where they miss the region. Caption each with its slice name and Dice values from `lgg.csv`.\]

### 5.5 Observations from testing on public sample images

These are qualitative observations from software testing, not accuracy results, because none of these images has a tumour mask.

| Image (source) | Observation |
| --- | --- |
| `brain.tiff`, scikit-image sample data; 16-bit multi-slice head image with a bright skull, CT-like in appearance | Brain extraction kept the skull on middle slices, and on top slices kept only 1.4% of the image, which stopped the run with an error message |
| MNI152 T1 template (from nilearn), skull-stripped healthy brain | With brain extraction off, the brain region was correct. Otsu and watershed marked white-matter areas as candidate regions |
| NiBabel test volumes (3D and 4D NIfTI-1 and NIfTI-2) | All loaded; slice and volume selection behaved as designed |

## 6. Discussion and limitations

&#91;Fill in after Section 5: which algorithm scored highest, by how much, and whether the difference is significant. Interpret only the numbers measured.\]

### 6.1 Limitations observed during testing

1. **Bright skull.** Brain extraction assumes that the skull separates from the brain after Otsu thresholding and erosion. On an image with a bright skull (Section 5.5) this failed. NeuroSeg now warns the user when the brain region covers more than 97% of the head, but it does not fix the mask. Model-based methods such as BET \[11\] are designed for this problem and are a possible replacement.
2. **Intensity is not abnormality.** Thresholding finds bright pixels, not abnormal ones. On a healthy brain, Otsu and watershed marked white matter as candidates (Section 5.5). The output is therefore a set of bright regions to review, and false detections on normal tissue are expected. Group B in Section 4.2 is designed to measure how often this happens.
3. **Fixed global threshold.** The global threshold of 170 assumes a stable intensity scale. MRI intensities differ between scanners and sequences, so this method is expected to be the most sensitive to the dataset.
4. **2D only.** Each slice is processed alone, so information from neighbouring slices is not used and results can change abruptly between slices.
5. **One sequence at a time.** Tumour sub-regions (enhancing tumour, oedema, necrosis) appear differently in different sequences \[3, 5\]. NeuroSeg uses a single channel, so it cannot separate sub-regions.

### 6.2 Threats to validity

- **Parameter choice.** Defaults were set on synthetic images. Results with other parameters may differ, so the exact configuration file must be published with the results.
- **Dataset.** The LGG dataset contains one tumour type from one collection, with masks drawn on FLAIR. Results may not generalise to other tumours, sequences or scanners.
- **Correlated slices.** Slices from the same patient are not independent. Per-patient averages (Section 4.4) reduce this problem.
- **Single annotator.** Each mask is one reference outline. Inter-rater variation of the size reported in \[5\] limits how precisely any method can be judged.

### 6.3 Software verification

The 72 automated tests check correctness on synthetic images, edge cases and every interface page. They show that the code does what this section describes. They say nothing about clinical accuracy.

## 7. Conclusion and future work

We built NeuroSeg, a training-free pipeline and application that finds candidate tumour regions in 2D brain MRI using only filtering, thresholding, morphology, watershed and contour analysis. It compares four classical segmentation methods under identical preprocessing and evaluates them with Dice, IoU, sensitivity and brain-restricted specificity whenever a ground-truth mask is provided. Testing exposed two clear limits: threshold-based skull removal fails on images with a bright skull, and intensity thresholds mark bright healthy tissue. \[Add one sentence with the main measured result from Section 5.\]

Future work, all within classical image processing:

- Replace threshold-based skull removal with a model-based method such as BET \[11\] for images that still show the skull.
- Use left-right brain symmetry to suppress candidates that appear on both sides, which are more likely to be normal tissue.
- Extend the 2D pipeline to 3D connected components across slices.
- Combine two sequences (for example FLAIR and T1) with simple rules to separate oedema from the tumour core.
- Evaluate on BraTS data \[5\] for comparison with published methods.

**Disclaimer.** NeuroSeg is an academic research prototype. It is not a medical device and must not be used for diagnosis or clinical decisions.

## References

1. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979. doi:10.1109/TSMC.1979.4310076
2. M. Sezgin and B. Sankur, "Survey over image thresholding techniques and quantitative performance evaluation," *J. Electronic Imaging*, vol. 13, no. 1, pp. 146–168, 2004. doi:10.1117/1.1631315
3. N. Gordillo, E. Montseny and P. Sobrevilla, "State of the art survey on MRI brain tumor segmentation," *Magnetic Resonance Imaging*, vol. 31, no. 8, pp. 1426–1438, 2013. doi:10.1016/j.mri.2013.05.002
4. S. Bauer, R. Wiest, L.-P. Nolte and M. Reyes, "A survey of MRI-based medical image analysis for brain tumor studies," *Physics in Medicine and Biology*, vol. 58, no. 13, pp. R97–R129, 2013. doi:10.1088/0031-9155/58/13/R97
5. B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE Trans. Medical Imaging*, vol. 34, no. 10, pp. 1993–2024, 2015. doi:10.1109/TMI.2014.2377694
6. S. M. Pizer, E. P. Amburn, J. D. Austin et al., "Adaptive histogram equalization and its variations," *Computer Vision, Graphics, and Image Processing*, vol. 39, no. 3, pp. 355–368, 1987. doi:10.1016/S0734-189X(87)80186-X
7. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. Morgan Kaufmann, 1994, pp. 474–485.
8. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
9. L. Vincent and P. Soille, "Watersheds in digital spaces: an efficient algorithm based on immersion simulations," *IEEE Trans. Pattern Analysis and Machine Intelligence*, vol. 13, no. 6, pp. 583–598, 1991. doi:10.1109/34.87344
10. F. Meyer and S. Beucher, "Morphological segmentation," *J. Visual Communication and Image Representation*, vol. 1, no. 1, pp. 21–46, 1990. doi:10.1016/1047-3203(90)90014-M
11. S. M. Smith, "Fast robust automated brain extraction," *Human Brain Mapping*, vol. 17, no. 3, pp. 143–155, 2002. doi:10.1002/hbm.10062
12. L. R. Dice, "Measures of the amount of ecologic association between species," *Ecology*, vol. 26, no. 3, pp. 297–302, 1945. doi:10.2307/1932409
13. P. Jaccard, "The distribution of the flora in the alpine zone," *New Phytologist*, vol. 11, no. 2, pp. 37–50, 1912.
14. A. A. Taha and A. Hanbury, "Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool," *BMC Medical Imaging*, vol. 15, art. 29, 2015. doi:10.1186/s12880-015-0068-x
15. L. Maier-Hein, A. Reinke, P. Godau et al., "Metrics reloaded: recommendations for image analysis validation," *Nature Methods*, vol. 21, no. 2, pp. 195–212, 2024. doi:10.1038/s41592-023-02151-z
16. M. Buda, A. Saha and M. A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm," *Computers in Biology and Medicine*, vol. 109, pp. 218–225, 2019. doi:10.1016/j.compbiomed.2019.05.002
17. S. Suzuki and K. Abe, "Topological structural analysis of digitized binary images by border following," *Computer Vision, Graphics, and Image Processing*, vol. 30, no. 1, pp. 32–46, 1985. doi:10.1016/0734-189X(85)90016-7
18. S. van der Walt, J. L. Schönberger, J. Nunez-Iglesias et al., "scikit-image: image processing in Python," *PeerJ*, vol. 2, e453, 2014. doi:10.7717/peerj.453
19. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.

### Reference verification (remove before submission)

Each reference was checked on 17 November 2026 against a bibliographic record or publisher page. Details not confirmed there are listed here; check them in your library before submitting.

| Ref | Checked against | Still to confirm |
| --- | --- | --- |
| 1 | [Scilit record](https://www.scilit.net/publications/e8d46ae32d16168862672c390a1ef80a) | none |
| 2 | [Scilit record](https://scilit.net/publications/286af9a6f7d4892956e9d4c1d04aceb8) | none (pages are 146–168, not 146–165 as often quoted) |
| 3 | [SciSpace record](https://scispace.com/papers/state-of-the-art-survey-on-mri-brain-tumor-segmentation-4sz7za3erm) | co-author names (record shows first author only) |
| 4 | [University of Bern repository](https://boris.unibe.ch/15734) | none |
| 5 | [MIT DSpace](https://dspace.mit.edu/handle/1721.1/110992) | none |
| 6 | [TU Eindhoven record](https://research.tue.nl/en/publications/adaptive-histogram-equalization-and-its-variations/) | none |
| 7 | [Graphics Gems database](https://gameenginegems.com/gemsdb/article.php?id=970) | none |
| 8 | [Pearson catalogue](https://pearson.com/en-us/subject-catalog/p/digital-image-processing/P200000003224/9780133356724) | year of the printing you use |
| 9 | [Scilit record](https://www.scilit.net/publications/ce33299e826fa26e0c08d4f10ce668bc) | none |
| 10 | [BibBase record](https://bibbase.org/network/publication/meyer-beucher-morphologicalsegmentation-1990) | none |
| 11 | [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC6871816) | none |
| 12 | [Scilit record](https://www.scilit.net/publications/322de3855a77678969ba1c4fc19c2920) | none |
| 13 | [JCI reference record](https://www.jci.org/references/scholar/44082/B30) | volume, issue and pages |
| 14 | [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC4533825/) | none |
| 15 | [Warwick repository](https://wrap.warwick.ac.uk/183654) | none |
| 16 | [arXiv 1906.03720](https://arxiv.org/abs/1906.03720v1) | volume and pages |
| 17 | [GitHub reference list](https://github.com/bimalka98/TSA-of-Digitized-Binary-Images) | confirm on the publisher page (a secondary source) |
| 18 | [DOAJ record](https://doaj.org/article/59ac72e7050e49868f3124aa944829e4) | none |
| 19 | [Dr. Dobb's archive](https://jacobfilipp.com/DrDobbs/articles/DDJ/2000/0011/0011k/0011k.htm) | issue (November 2000) |

Dataset description: [dataset author's page](https://mateuszbuda.com/2017/12/01/brainseg).
