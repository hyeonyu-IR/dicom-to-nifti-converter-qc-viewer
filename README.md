# DICOM to NIfTI Converter & QC Viewer (Streamlit)

## Purpose
This project converts a folder of extensionless Abdomen CT DICOM files into a single 3D NIfTI volume (`.nii.gz`) to support downstream segmentation workflows (for example, L3-level sarcopenia analysis).

## Recommended Project Naming
- Suggested directory/project title: `dicom-to-nifti-converter-qc-viewer`
- Rationale: general-purpose naming that reflects conversion objective and built-in quality control viewer.
- Current working directory in this repository is `dicom-to-nifti-converter-qc-viewer`.

## What Was Implemented and Why
1. `app.py`
- Streamlit app for folder-based DICOM ingestion.
- Supports extensionless DICOM files.
- Lets you pick a CT series when multiple series exist.
- Uses upload-based ingestion only for stability.
- Auto-clears uploads after successful conversion for a fresh next-case start.
- Keeps naming inputs (prefix/serial) across cases for consistent study labeling.
- Optional safeguard can skip corrupted slices and continue conversion with logging in JSON report.
- Exports both NIfTI and a structured JSON conversion report.
- Includes NIfTI integrity inspection with an axial slice slider (post-conversion and uploaded NIfTI).

2. `dicom_to_nifti.py`
- Core reconstruction module to:
  - detect/read DICOM regardless of file extension,
  - group by `SeriesInstanceUID`,
  - sort slices by geometric position,
  - apply HU scaling (`RescaleSlope`, `RescaleIntercept`),
  - build NIfTI affine from DICOM orientation and spacing,
  - write a conversion report for traceability.

3. `docs/USAGE.md`
- Short operational manual with run steps and quality checks.

## Install
```bash
cd dicom-to-nifti-converter-qc-viewer
pip install -r requirements.txt
```

## Run Streamlit App
```bash
cd dicom-to-nifti-converter-qc-viewer
streamlit run app.py
```

## CLI Conversion (Optional)
```bash
cd dicom-to-nifti-converter-qc-viewer
python dicom_to_nifti.py \
  --dicom-folder /path/to/dicom_folder \
  --out-nifti /path/to/output/ct_axial.nii.gz \
  --out-report /path/to/output/ct_axial_conversion_report.json \
  --skip-corrupted-slices
```

## Outputs
- NIfTI volume: `*.nii.gz`
- Structured report: `*_conversion_report.json`
- Default output name format: `<input-folder-name>-YYYYMMDD`
- Report includes skipped-slice auditing fields (`n_input_slices`, `n_skipped_slices`, `skipped_slices`) when safeguard is enabled.

## Constructive Criticism and Recommendations
1. Folder upload in browser can be heavy for large CT studies; allow upload to complete before starting conversion.
2. This app currently converts one selected series at a time; batch conversion by patient can be added next.
3. Before segmentation, always verify z-order and voxel spacing in a NIfTI viewer to avoid quantitative bias in sarcopenia metrics.
4. For research publication quality, add a small QC sheet (patient ID, series UID, slices, spacing, conversion timestamp, operator).

## Suggested Next Enhancement
- Add automatic L3 slice candidate detection and direct handoff to a segmentation model pipeline.
