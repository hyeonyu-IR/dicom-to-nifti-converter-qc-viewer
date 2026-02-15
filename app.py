from __future__ import annotations

import tempfile
from datetime import datetime
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st

from dicom_to_nifti import (
    DicomConversionError,
    convert_series_to_nifti,
    list_series,
)

st.set_page_config(page_title="Abdomen CT DICOM to NIfTI", layout="wide")
st.markdown(
    """
    <style>
    html, body, [class*="css"]  {
        font-size: 14px;
    }
    .stCaption {
        font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Abdomen CT DICOM to NIfTI Converter")
st.caption(
    "Convert extensionless DICOM axial CT slices into one 3D NIfTI volume for L3 sarcopenia segmentation workflows."
)


def _show_nifti_inspector(nii: nib.Nifti1Image, key_prefix: str) -> None:
    data = np.asarray(nii.get_fdata(dtype=np.float32))
    if data.ndim != 3:
        st.warning(f"NIfTI is not 3D (shape={data.shape}). Slice inspector currently supports 3D volumes.")
        return

    shape = data.shape
    zooms = nii.header.get_zooms()[:3]
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Slices", int(shape[0]))
    g2.metric("Rows x Cols", f"{int(shape[1])} x {int(shape[2])}")
    g3.metric("Voxel XY (mm)", f"{float(zooms[0]):.3f}, {float(zooms[1]):.3f}")
    g4.metric("Voxel Z (mm)", f"{float(zooms[2]):.3f}")
    st.caption(
        f"Data type: {data.dtype} | Global HU range: "
        f"{float(np.nanmin(data)):.1f} to {float(np.nanmax(data)):.1f}"
    )

    slider_key = f"{key_prefix}_slice_slider"
    if slider_key not in st.session_state:
        st.session_state[slider_key] = int(shape[0] // 2)
    if st.session_state[slider_key] < 0 or st.session_state[slider_key] > int(shape[0] - 1):
        st.session_state[slider_key] = int(shape[0] // 2)

    s1, s2 = st.columns(2)
    if s1.button("Prev slice", key=f"{key_prefix}_slice_prev"):
        st.session_state[slider_key] = max(0, int(st.session_state[slider_key]) - 1)
    if s2.button("Next slice", key=f"{key_prefix}_slice_next"):
        st.session_state[slider_key] = min(int(shape[0] - 1), int(st.session_state[slider_key]) + 1)

    axis0_label = st.slider(
        "Axial slice index (axis 0)",
        min_value=0,
        max_value=int(shape[0] - 1),
        key=slider_key,
    )
    st.caption(f"Current slice: {axis0_label + 1}/{shape[0]}")

    st.markdown("Window settings")
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Abdomen", key=f"{key_prefix}_preset_abdomen"):
        st.session_state[f"{key_prefix}_wc"] = 50
        st.session_state[f"{key_prefix}_ww"] = 350
    if c2.button("Lung", key=f"{key_prefix}_preset_lung"):
        st.session_state[f"{key_prefix}_wc"] = -600
        st.session_state[f"{key_prefix}_ww"] = 1500
    if c3.button("Bone", key=f"{key_prefix}_preset_bone"):
        st.session_state[f"{key_prefix}_wc"] = 300
        st.session_state[f"{key_prefix}_ww"] = 1500
    if c4.button("Reset Auto", key=f"{key_prefix}_preset_auto"):
        p01 = float(np.nanpercentile(data, 1.0))
        p99 = float(np.nanpercentile(data, 99.0))
        st.session_state[f"{key_prefix}_wc"] = (p01 + p99) / 2.0
        st.session_state[f"{key_prefix}_ww"] = max(p99 - p01, 1.0)

    if f"{key_prefix}_wc" not in st.session_state:
        st.session_state[f"{key_prefix}_wc"] = 50.0
    if f"{key_prefix}_ww" not in st.session_state:
        st.session_state[f"{key_prefix}_ww"] = 350.0

    w1, w2 = st.columns(2)
    with w1:
        wc = st.slider(
            "Window Center (HU)",
            min_value=-300,
            max_value=300,
            value=int(st.session_state[f"{key_prefix}_wc"]),
            key=f"{key_prefix}_wc_slider",
        )
    with w2:
        ww = st.slider(
            "Window Width (HU)",
            min_value=50,
            max_value=1000,
            value=int(st.session_state[f"{key_prefix}_ww"]),
            key=f"{key_prefix}_ww_slider",
        )
    st.session_state[f"{key_prefix}_wc"] = float(wc)
    st.session_state[f"{key_prefix}_ww"] = float(ww)

    o1, o2 = st.columns(2)
    rotation_deg = o1.selectbox(
        "Rotate (display only)",
        options=[0, 90, 180, 270],
        index=0,
        key=f"{key_prefix}_rotate",
    )
    flip_rl = o2.checkbox("Flip R-L (display only)", value=False, key=f"{key_prefix}_flip_rl")

    img2d = data[axis0_label, :, :]
    low = float(wc - ww / 2.0)
    high = float(wc + ww / 2.0)
    if high <= low:
        high = low + 1.0
    img2d_win = np.clip(img2d, low, high)
    img2d_norm = (img2d_win - low) / (high - low)
    img2d_u8 = np.clip(img2d_norm * 255.0, 0, 255).astype(np.uint8)
    if rotation_deg:
        img2d_u8 = np.rot90(img2d_u8, k=rotation_deg // 90)
    if flip_rl:
        img2d_u8 = np.fliplr(img2d_u8)

    st.caption(
        f"Slice HU range: {float(np.nanmin(img2d)):.1f} to {float(np.nanmax(img2d)):.1f} | "
        f"Window: {low:.1f} to {high:.1f}"
    )

    st.image(
        img2d_u8,
        caption=f"Slice {axis0_label}/{shape[0] - 1} (WC={wc}, WW={ww})",
        clamp=False,
    )


def _save_uploaded_files(uploaded_files: list, destination: Path) -> int:
    saved = 0
    for uf in uploaded_files:
        rel_name = Path(uf.name)
        out_path = destination / rel_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(uf.getbuffer())
        saved += 1
    return saved


def _infer_uploaded_root_name(uploaded_files: list) -> str:
    if not uploaded_files:
        return "uploaded_dicom"
    first = Path(uploaded_files[0].name)
    if len(first.parts) > 1:
        return first.parts[0]
    return "uploaded_dicom"


st.subheader("Input")
working_dicom_dir: Path | None = None
temp_upload_dir: tempfile.TemporaryDirectory | None = None
source_folder_name = "uploaded_dicom"
date_tag = datetime.now().strftime("%Y%m%d")

if "uploader_nonce" not in st.session_state:
    st.session_state["uploader_nonce"] = 0
if "name_prefix_persist" not in st.session_state:
    st.session_state["name_prefix_persist"] = ""
if "serial_number_persist" not in st.session_state:
    st.session_state["serial_number_persist"] = ""

if st.button("Start next case (clear uploads)"):
    st.session_state["uploader_nonce"] += 1
    st.rerun()

st.markdown("Upload all DICOM files from one series folder (extensionless files supported).")
uploaded_files = st.file_uploader(
    "Upload DICOM files",
    accept_multiple_files=True,
    key=f"dicom_upload_{st.session_state['uploader_nonce']}",
)
if uploaded_files:
    temp_upload_dir = tempfile.TemporaryDirectory(prefix="streamlit_dicom_")
    working_dicom_dir = Path(temp_upload_dir.name)
    n_saved = _save_uploaded_files(uploaded_files, working_dicom_dir)
    source_folder_name = _infer_uploaded_root_name(uploaded_files)
    if source_folder_name != "uploaded_dicom" and not st.session_state["name_prefix_persist"].strip():
        st.session_state["name_prefix_persist"] = source_folder_name
    st.success(f"Loaded {n_saved} files into temporary workspace.")

st.subheader("Naming (Persisted Across Cases)")
n1, n2 = st.columns(2)
with n1:
    st.text_input("Filename prefix", key="name_prefix_persist", placeholder="e.g., ANONMUKOOK12N")
with n2:
    st.text_input("Optional serial number", key="serial_number_persist", placeholder="e.g., 001")

if st.session_state.pop("next_case_auto_cleared", False):
    st.info("Conversion completed. Uploaded files cleared.")

if working_dicom_dir is None:
    pass
elif not working_dicom_dir.exists() or not working_dicom_dir.is_dir():
    st.error(f"Folder not found: {working_dicom_dir}")
else:
    try:
        series = list_series(working_dicom_dir)
    except DicomConversionError as e:
        st.error(str(e))
    else:
        if not series:
            st.error("No CT series detected.")
        else:
            st.subheader("Series Selection")
            series_labels = [
                f"{s.n_slices} slices | {s.series_description or 'NoDescription'} | UID: {s.series_uid}"
                for s in series
            ]
            selected_idx = st.selectbox(
                "Choose series to convert (default sorted by slice count)",
                options=list(range(len(series))),
                format_func=lambda i: series_labels[i],
                index=0,
            )
            selected_series = series[selected_idx]

            col1, col2 = st.columns(2)
            with col1:
                st.write("Patient ID:", selected_series.patient_id or "N/A")
                st.write("Study date:", selected_series.study_date or "N/A")
            with col2:
                st.write("Modality:", selected_series.modality or "N/A")
                st.write("Slice count:", selected_series.n_slices)

            st.subheader("Output")
            resolved_prefix = st.session_state["name_prefix_persist"].strip() or "ct_axial"
            resolved_serial = st.session_state["serial_number_persist"].strip()
            if resolved_serial:
                default_base = f"{resolved_prefix}-{resolved_serial}-{date_tag}"
            else:
                default_base = f"{resolved_prefix}-{date_tag}"

            out_dir = st.text_input("Output directory", value=str(Path.cwd() / "outputs"))
            skip_corrupt = st.checkbox(
                "Safeguard: skip corrupted slices (recommended)",
                value=True,
                help="If enabled, conversion continues by skipping unreadable slices and logs them in JSON report.",
            )
            auto_name = st.checkbox("Use generated name format", value=True)
            if auto_name:
                st.text_input("Output base filename", value=default_base, disabled=True)
                out_name = default_base
            else:
                out_name = st.text_input("Output base filename", value=default_base)

            if st.button("Convert to NIfTI", type="primary"):
                try:
                    output_dir = Path(out_dir)
                    nifti_path = output_dir / f"{out_name}.nii.gz"
                    report_path = output_dir / f"{out_name}_conversion_report.json"

                    with st.spinner("Converting DICOM series to NIfTI..."):
                        result = convert_series_to_nifti(
                            dicom_folder=working_dicom_dir,
                            output_nifti_path=nifti_path,
                            output_report_path=report_path,
                            series_uid=selected_series.series_uid,
                            skip_corrupted_slices=skip_corrupt,
                        )

                    st.session_state["latest_nifti_path"] = str(nifti_path)
                    st.session_state["latest_report_path"] = str(report_path)
                    st.session_state["latest_conversion_summary"] = asdict(result)
                    st.session_state["uploader_nonce"] += 1
                    st.session_state["next_case_auto_cleared"] = True
                    st.rerun()
                except DicomConversionError as e:
                    st.error(f"Conversion failed: {e}")
                except Exception as e:
                    st.exception(e)

latest_nifti_path_str = st.session_state.get("latest_nifti_path", "")
latest_report_path_str = st.session_state.get("latest_report_path", "")
if latest_nifti_path_str and latest_report_path_str:
    latest_nifti_file = Path(latest_nifti_path_str)
    latest_report_file = Path(latest_report_path_str)
    if latest_nifti_file.exists() and latest_report_file.exists():
        st.subheader("Downloads")
        st.caption("Latest converted files")
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                label="Download NIfTI (.nii.gz)",
                data=latest_nifti_file.read_bytes(),
                file_name=latest_nifti_file.name,
                mime="application/gzip",
                key="download_latest_nifti",
            )
        with c2:
            st.download_button(
                label="Download conversion report (.json)",
                data=latest_report_file.read_bytes(),
                file_name=latest_report_file.name,
                mime="application/json",
                key="download_latest_report",
            )

st.subheader("NIfTI Integrity Inspection")

if latest_nifti_path_str:
    latest_nifti_path = Path(latest_nifti_path_str)
else:
    latest_nifti_path = None

if latest_nifti_path is not None and latest_nifti_path.exists():
    st.markdown("**Inspect most recently converted NIfTI**")
    try:
        latest_nii = nib.load(str(latest_nifti_path))
        _show_nifti_inspector(latest_nii, key_prefix="latest")
    except Exception as e:
        st.error(f"Failed to inspect latest converted NIfTI: {e}")

st.markdown("**Or inspect an existing NIfTI file**")
uploaded_nifti = st.file_uploader(
    "Upload NIfTI (.nii or .nii.gz) for preview",
    type=["nii", "gz"],
    accept_multiple_files=False,
)
if uploaded_nifti is not None:
    try:
        suffix = ".nii.gz" if uploaded_nifti.name.endswith(".nii.gz") else ".nii"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmpf:
            tmpf.write(uploaded_nifti.getbuffer())
            tmpf.flush()
            uploaded_nii = nib.load(tmpf.name)
            _show_nifti_inspector(uploaded_nii, key_prefix="uploaded")
    except Exception as e:
        st.error(f"Failed to read uploaded NIfTI: {e}")

st.markdown("---")
st.caption(
    "Recommendation: visually verify superior/inferior ordering and spacing in a NIfTI viewer before segmentation analysis."
)
