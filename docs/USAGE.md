# Usage Manual

## 1. Launch
```bash
cd dicom-to-nifti-converter-qc-viewer
streamlit run app.py
```

## 2. Provide DICOM Input
1. `Upload DICOM files`
- Select all files from one DICOM series folder (extensionless files are supported).
- Include subfolder files if your export structure is nested.
- Before a new patient/case, click `Start next case (clear uploads)` to reset uploader state and avoid cumulative file lists.

## 3. Select CT Series
- If multiple CT series are detected, choose the correct abdominal axial series from the dropdown.
- Default ordering is by slice count (largest first).

## 4. Convert
- Set `Filename prefix` and optional `Serial number` in the `Naming (Persisted Across Cases)` section.
- Generated naming format is:
  - `<prefix>-YYYYMMDD`, or
  - `<prefix>-<serial>-YYYYMMDD`.
- Set output directory and output base filename (manual override is optional).
- Optional safeguard: enable `Safeguard: skip corrupted slices (recommended)` to continue conversion when one or more files are damaged.
- Click `Convert to NIfTI`.
- After successful conversion, upload state is auto-cleared for the next case.
- `Filename prefix` and `Serial number` remain visible and are kept across cases, so you can reuse prefix and increment serial manually.

## 5. Export
- Download generated `*.nii.gz` and `*_conversion_report.json`.
- Files are also written to your output directory.
- You can inspect the just-converted NIfTI with an axial slice slider before downloading/storing.
- In the inspector, use CT window controls:
  - `Abdomen` preset (WC 50, WW 350),
  - or adjust `Window Center` and `Window Width` manually.
- Use display orientation controls if needed:
  - `Rotate (display only)`: 0/90/180/270
  - `Flip R-L (display only)`

## 6. Quality Checks (Recommended)
1. Confirm superior-inferior slice ordering in a viewer (e.g., 3D Slicer).
2. Confirm voxel spacing is plausible in the JSON report.
3. Confirm full abdominal coverage includes the L3 region before segmentation.
4. Exclude non-axial or mixed-phase/duplicate series prior to model input.

## 7. CLI Alternative
```bash
python dicom_to_nifti.py \
  --dicom-folder /path/to/dicom_folder \
  --out-nifti /path/to/output/ct_axial.nii.gz \
  --out-report /path/to/output/ct_axial_conversion_report.json \
  --skip-corrupted-slices
```

## 8. Known Limitations
- Gantry tilt and irregular spacing are only partially handled; manual QC remains necessary.
- Multi-series batch mode is not yet included in this version.
- In-app preview is a fast QC step and does not replace full review in a dedicated 3D viewer.
- Browser upload can be slow for very large studies; wait for all files to finish uploading before conversion.
