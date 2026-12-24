# Gatekeeping Facial Recognition in Irish Policing: A Quality-Aware Multi-Stage Pipeline with Auditable Reliability Thresholds


- **Author:** Jamie Buckett (L00196573)
- **Programme:** MSc in Computing in Big Data Analytics and Artificial Intelligence, Atlantic Technological University (ATU)
- **Supervisor:** Dr. Shagufta Henna
- **Submission:** January 2027

## Project Summary

This repository holds the code, evaluation outputs, and LaTeX source for my MSc dissertation on automated facial recognition reliability under degraded imaging conditions in an Irish policing context.

The experiments evaluate 297,690 degraded variants of the Labeled Faces in the Wild (LFW) dataset across four steps:
1. **Face detection:** Measuring MTCNN detection rates across 10 degradation types.
2. **Quality scoring:** Computing FaceQnet quality scores on detected crops and checking for survivorship bias where failed detections inflate mean quality scores.
3. **Verification:** Evaluating an EfficientNet-B0 Siamese network using Euclidean distance, ROC-AUC, and Equal Error Rate (EER).
4. **Threshold mapping:** Mapping FaceQnet quality scores against NIST's 0.710% False Match Rate (FMR) benchmark to identify minimum quality cut-offs relevant to the Garda Síochána (Recording Devices) (Amendment) Act 2026 and the EU AI Act.

## Repository Layout

### `notebooks/`
Core pipeline notebooks executed in sequence:
- `Kaggle Data Ingestion.ipynb` and `Data_Ingestion.ipynb`: LFW dataset download, directory indexing, and pair split setup.
- `EDA.ipynb`: Baseline LFW image counts, class distributions, and initial checks.
- `FaceQnet_Setup.ipynb`: Baseline FaceQnet scoring and interquartile/Q1 filtering.
- `Degradation_Index_Scoring.ipynb`: Combines MTCNN detection results and FaceQnet scores across all 297,690 degraded images.
- `Siamese_Architecture.ipynb`: EfficientNet-B0 Siamese model definition, contrastive loss, and training loop.
- `Siamese_Evaluation.ipynb`: Pairwise Euclidean distances, ROC-AUC, EER, and NIST 0.710% FMR threshold mapping.

### `notebooks/degradations/`
Notebooks used to generate the 10 degraded versions of the LFW dataset:
- `Degradation_Function_CCTV.ipynb`: Low-resolution downsampling and CCTV compression noise.
- `Degradation_Function_Compression.ipynb`: Heavy JPEG compression across multiple quality settings.
- `Degradation_Function_CV_Dazzle.ipynb`: High-contrast anti-facial-recognition makeup/pattern occlusion.
- `Degradation_Function_Illegal_Face_Mask.ipynb`: Full lower-face and balaclava-style occlusion.
- `Degradation_Function_ISO_Noise.ipynb`: High-ISO sensor grain and low-light noise.
- `Degradation_Function_Legal_Face_Covering.ipynb`: Standard surgical and cloth face masks.
- `Degradation_Function_Motion.ipynb`: Linear motion blur simulating camera or subject movement.
- `Degradation_Function_Poor_Lighting.ipynb`: Underexposure and low-illumination contrast loss.
- `Degradation_Function_Rain.ipynb`: Synthetic rain streaks and weather distortion.
- `Degradation_Function_Wide_Angle.ipynb`: Barrel lens distortion from wide-field and body-worn cameras.

### Other Directories
- `data_raw/`: Official LFW train/test split and pair CSVs (`pairs.csv`, `matchpairsDevTrain.csv`, `matchpairsDevTest.csv`, `mismatchpairsDevTrain.csv`, `mismatchpairsDevTest.csv`, `people.csv`, `peopleDevTrain.csv`, `peopleDevTest.csv`).
- `data_processed/`: Filtered LFW indices (`lfw_index.csv`, `lfw_index_iqr_filtered.csv`, `lfw_index_Q1_filtered.csv`), baseline scores, summary statistics, and full-run boxplots/barplots.
- `models/`: Final trained PyTorch Siamese weights (`3rd_tuned_siamese_model.pt`).
- `evaluation_results/`: Per-degradation ROC curves, metric heatmaps, `euclidean_distances.csv`, and FaceQnet-to-FMR threshold tables (`minimum_safe_full_thresholds.csv`, `faceqnet_full_fpr_mapping.csv`, `merged_full_faceqnet_operational_results.csv`).
- `dissertation/`: LaTeX source files and compiled dissertation PDF.

## Running the Pipeline

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Regenerate the degraded dataset:** Download `lfw-deepfunneled` into `data_raw/`, run the 10 notebooks in `notebooks/degradations/`, and run `notebooks/Degradation_Index_Scoring.ipynb` to rebuild the 297,690 degraded images locally.
3. **Large artifacts:** The raw LFW archive (115 MB), full per-image CSVs (`full_master_quality_scores.csv`, `full_degraded_quality_scores.csv`, `degraded_index.csv`, 62 to 97 MB each), and pretrained `FaceQnet` `.h5` weights exceed GitHub's file size limits and are attached to the repository's GitHub Release instead of Git history.
