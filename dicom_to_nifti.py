from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import Dataset


@dataclass
class SeriesSummary:
    series_uid: str
    series_description: str
    modality: str
    n_slices: int
    study_date: str
    patient_id: str


@dataclass
class ConversionReport:
    output_nifti: str
    output_report_json: str
    patient_id: str
    study_instance_uid: str
    series_instance_uid: str
    series_description: str
    n_input_slices: int
    n_slices: int
    n_skipped_slices: int
    volume_shape_zyx: list[int]
    voxel_spacing_xyz_mm: list[float]
    skipped_slices: list[dict[str, str]]
    warnings: list[str]


class DicomConversionError(RuntimeError):
    pass


def _safe_get(ds: Dataset, key: str, default: Any = "") -> Any:
    return getattr(ds, key, default)


def is_probable_dicom(path: Path) -> bool:
    """Fast check for extensionless/non-standard DICOM files."""
    try:
        with path.open("rb") as f:
            preamble = f.read(132)
        return len(preamble) >= 132 and preamble[128:132] == b"DICM"
    except OSError:
        return False


def discover_files(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        raise DicomConversionError(f"Folder does not exist or is not a directory: {folder}")
    files = [p for p in folder.rglob("*") if p.is_file()]
    if not files:
        raise DicomConversionError(f"No files found in folder: {folder}")
    return files


def load_dicom_headers(files: Iterable[Path]) -> list[tuple[Path, Dataset]]:
    out: list[tuple[Path, Dataset]] = []
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            if not hasattr(ds, "SeriesInstanceUID"):
                continue
            modality = str(_safe_get(ds, "Modality", ""))
            if modality and modality.upper() != "CT":
                continue
            out.append((path, ds))
        except Exception:
            continue
    if not out:
        raise DicomConversionError("No readable CT DICOM files were detected.")
    return out


def summarize_series(headers: list[tuple[Path, Dataset]]) -> list[SeriesSummary]:
    grouped: dict[str, list[Dataset]] = {}
    for _, ds in headers:
        uid = str(_safe_get(ds, "SeriesInstanceUID", ""))
        grouped.setdefault(uid, []).append(ds)

    summaries: list[SeriesSummary] = []
    for uid, dsets in grouped.items():
        if not uid:
            continue
        first = dsets[0]
        summaries.append(
            SeriesSummary(
                series_uid=uid,
                series_description=str(_safe_get(first, "SeriesDescription", "")),
                modality=str(_safe_get(first, "Modality", "")),
                n_slices=len(dsets),
                study_date=str(_safe_get(first, "StudyDate", "")),
                patient_id=str(_safe_get(first, "PatientID", "")),
            )
        )

    summaries.sort(key=lambda x: x.n_slices, reverse=True)
    if not summaries:
        raise DicomConversionError("No valid DICOM series were found.")
    return summaries


def _sort_key_by_position(ds: Dataset, normal: np.ndarray) -> float:
    ipp = _safe_get(ds, "ImagePositionPatient", None)
    if ipp is None or len(ipp) < 3:
        return float(_safe_get(ds, "InstanceNumber", 0))
    return float(np.dot(np.asarray(ipp, dtype=np.float64), normal))


def _get_orientation(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
    iop = _safe_get(ds, "ImageOrientationPatient", None)
    if iop is None or len(iop) != 6:
        row = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        col = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return row, col
    row = np.asarray(iop[:3], dtype=np.float64)
    col = np.asarray(iop[3:], dtype=np.float64)
    row /= np.linalg.norm(row)
    col /= np.linalg.norm(col)
    return row, col


def _slice_spacing_mm(sorted_slices: list[Dataset], normal: np.ndarray) -> float:
    if len(sorted_slices) > 1:
        positions = []
        for ds in sorted_slices:
            ipp = _safe_get(ds, "ImagePositionPatient", None)
            if ipp is not None and len(ipp) >= 3:
                positions.append(float(np.dot(np.asarray(ipp, dtype=np.float64), normal)))
        if len(positions) > 1:
            diffs = np.diff(np.asarray(positions, dtype=np.float64))
            diffs = np.abs(diffs[np.abs(diffs) > 1e-6])
            if diffs.size > 0:
                return float(np.median(diffs))

    first = sorted_slices[0]
    spacing = _safe_get(first, "SpacingBetweenSlices", None)
    if spacing is not None:
        return float(spacing)
    thickness = _safe_get(first, "SliceThickness", None)
    if thickness is not None:
        return float(thickness)
    return 1.0


def _pixel_spacing_mm(ds: Dataset) -> tuple[float, float]:
    ps = _safe_get(ds, "PixelSpacing", None)
    if ps is None or len(ps) < 2:
        return 1.0, 1.0
    return float(ps[0]), float(ps[1])


def _apply_hu_scaling(pixel_array: np.ndarray, ds: Dataset) -> np.ndarray:
    slope = float(_safe_get(ds, "RescaleSlope", 1.0))
    intercept = float(_safe_get(ds, "RescaleIntercept", 0.0))
    return pixel_array.astype(np.float32) * slope + intercept


def _build_affine(first_ds: Dataset, sorted_slices: list[Dataset]) -> np.ndarray:
    row, col = _get_orientation(first_ds)
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)

    row_spacing, col_spacing = _pixel_spacing_mm(first_ds)
    z_spacing = _slice_spacing_mm(sorted_slices, normal)

    origin = np.asarray(_safe_get(first_ds, "ImagePositionPatient", [0.0, 0.0, 0.0]), dtype=np.float64)

    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = row * row_spacing
    affine[:3, 1] = col * col_spacing
    affine[:3, 2] = normal * z_spacing
    affine[:3, 3] = origin
    return affine


def load_sorted_slices(headers: list[tuple[Path, Dataset]], series_uid: str) -> list[tuple[Path, Dataset]]:
    selected = [(p, ds) for p, ds in headers if str(_safe_get(ds, "SeriesInstanceUID", "")) == series_uid]
    if not selected:
        raise DicomConversionError(f"Series UID not found: {series_uid}")

    row, col = _get_orientation(selected[0][1])
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)

    selected.sort(key=lambda item: _sort_key_by_position(item[1], normal))
    return selected


def convert_series_to_nifti(
    dicom_folder: str | Path,
    output_nifti_path: str | Path,
    output_report_path: str | Path,
    series_uid: str | None = None,
    skip_corrupted_slices: bool = False,
) -> ConversionReport:
    dicom_folder = Path(dicom_folder)
    output_nifti_path = Path(output_nifti_path)
    output_report_path = Path(output_report_path)

    files = discover_files(dicom_folder)
    headers = load_dicom_headers(files)
    summaries = summarize_series(headers)

    chosen_uid = series_uid or summaries[0].series_uid
    selected = load_sorted_slices(headers, chosen_uid)
    dsets = [ds for _, ds in selected]

    warnings: list[str] = []
    skipped_slices: list[dict[str, str]] = []
    if len(dsets) < 20:
        warnings.append("Low slice count (<20): confirm this is a full abdominal axial series.")

    first = dsets[0]
    affine = _build_affine(first, dsets)

    slices = []
    reference_shape = None
    for path, ds in selected:
        try:
            full_ds = pydicom.dcmread(str(path), force=True)
        except Exception as e:
            if skip_corrupted_slices:
                skipped_slices.append({"file": path.name, "reason": f"dicom_read_error: {e}"})
                continue
            raise DicomConversionError(f"Failed to read DICOM file {path.name}: {e}") from e
        if not hasattr(full_ds, "PixelData"):
            if skip_corrupted_slices:
                skipped_slices.append({"file": path.name, "reason": "missing_pixel_data"})
                continue
            continue
        try:
            arr = _apply_hu_scaling(full_ds.pixel_array, full_ds)
        except Exception as e:
            if skip_corrupted_slices:
                skipped_slices.append({"file": path.name, "reason": f"pixel_decode_error: {e}"})
                continue
            raise DicomConversionError(f"Failed to decode pixel data in {path.name}: {e}") from e
        if reference_shape is None:
            reference_shape = arr.shape
        if arr.shape != reference_shape:
            if skip_corrupted_slices:
                skipped_slices.append(
                    {
                        "file": path.name,
                        "reason": f"inconsistent_shape: {arr.shape} != {reference_shape}",
                    }
                )
                continue
            raise DicomConversionError(
                f"Inconsistent slice matrix size in {path.name}: {arr.shape} != {reference_shape}"
            )
        slices.append(arr)

    if skipped_slices:
        warnings.append(
            f"Skipped {len(skipped_slices)} slice(s) due to corruption/compatibility issues. "
            "See skipped_slices in this report."
        )

    if not slices:
        raise DicomConversionError("No valid pixel data slices found for selected series.")

    volume_zyx = np.stack(slices, axis=0).astype(np.float32)
    nii = nib.Nifti1Image(volume_zyx, affine=affine)

    output_nifti_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.parent.mkdir(parents=True, exist_ok=True)

    nib.save(nii, str(output_nifti_path))

    row_spacing, col_spacing = _pixel_spacing_mm(first)
    row, col = _get_orientation(first)
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)
    z_spacing = _slice_spacing_mm(dsets, normal)

    report = ConversionReport(
        output_nifti=str(output_nifti_path),
        output_report_json=str(output_report_path),
        patient_id=str(_safe_get(first, "PatientID", "")),
        study_instance_uid=str(_safe_get(first, "StudyInstanceUID", "")),
        series_instance_uid=str(_safe_get(first, "SeriesInstanceUID", "")),
        series_description=str(_safe_get(first, "SeriesDescription", "")),
        n_input_slices=int(len(selected)),
        n_slices=int(volume_zyx.shape[0]),
        n_skipped_slices=int(len(skipped_slices)),
        volume_shape_zyx=[int(v) for v in volume_zyx.shape],
        voxel_spacing_xyz_mm=[float(row_spacing), float(col_spacing), float(z_spacing)],
        skipped_slices=skipped_slices,
        warnings=warnings,
    )

    output_report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def list_series(folder: str | Path) -> list[SeriesSummary]:
    files = discover_files(Path(folder))
    headers = load_dicom_headers(files)
    return summarize_series(headers)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert DICOM CT series to a NIfTI volume")
    parser.add_argument("--dicom-folder", required=True, type=str)
    parser.add_argument("--out-nifti", required=True, type=str)
    parser.add_argument("--out-report", required=True, type=str)
    parser.add_argument("--series-uid", default=None, type=str)
    parser.add_argument(
        "--skip-corrupted-slices",
        action="store_true",
        help="Skip corrupted/non-decodable slices and continue conversion",
    )
    args = parser.parse_args()

    result = convert_series_to_nifti(
        dicom_folder=args.dicom_folder,
        output_nifti_path=args.out_nifti,
        output_report_path=args.out_report,
        series_uid=args.series_uid,
        skip_corrupted_slices=args.skip_corrupted_slices,
    )
    print(json.dumps(asdict(result), indent=2))
