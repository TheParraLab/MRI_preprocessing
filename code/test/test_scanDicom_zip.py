"""
Zip-archive support tests for 01_scanDicom.py (MSSM-style compressed sources).

Every session in the MSSM raw data arrives as a single ``.zip`` directory.
These tests verify that 01's new extraction stage (``expand_zips``) plus the
unchanged discovery/selection machinery produces a correct
``Data_table.csv`` end-to-end, and that the no-zip path is untouched.

Running
-------
::

    pytest test/test_scanDicom_zip.py -v

Test matrix
-----------
+-------------------------------------------+---------------------------------------+
| Test                                      | Validates                             |
+-------------------------------------------+---------------------------------------+
| ``test_expand_zips_layout_and_marker``    | zips unpack into staging tree with    |
|                                           | ``.expanded.json`` marker             |
+-------------------------------------------+---------------------------------------+
| ``test_expand_zips_idempotent``           | re-run skips already-expanded zips    |
|                                           | (marker match) and leaves files intact|
+-------------------------------------------+---------------------------------------+
| ``test_expand_zips_noop_without_zips``    | no zips -> returns None, no staging   |
|                                           | dir created                           |
+-------------------------------------------+---------------------------------------+
| ``test_expand_zips_rejects_zip_slip``     | malicious ``../`` member is rejected; |
|                                           | staging stays clean; failed zip's     |
|                                           | partial dir is removed                |
+-------------------------------------------+---------------------------------------+
| ``test_main_end_to_end_zips_only``        | full ``main()`` over a zips-only tree |
|                                           | yields one row per series with paths  |
|                                           | inside the staging tree               |
+-------------------------------------------+---------------------------------------+
| ``test_main_mixed_zips_and_loose``        | zips + loose .dcm tree together:      |
|                                           | every series appears exactly once (no |
|                                           | double count)                         |
+-------------------------------------------+---------------------------------------+
"""

import importlib.util
import io
import logging
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from conftest import make_minimal_dcm

# ---- Module loading setup (same pattern as test_scanDicom_unit.py) ----
proj_root = Path(__file__).resolve().parents[2]
scan_path = proj_root / "code" / "preprocessing" / "01_scanDicom.py"
spec = importlib.util.spec_from_file_location("scan_module", str(scan_path))
scan = importlib.util.module_from_spec(spec)

sys.path.insert(0, str(proj_root / "code" / "preprocessing"))

test_save_dir = Path(tempfile.mkdtemp(prefix="scan_zip_save_"))
_orig_argv = sys.argv
sys.argv = [str(scan_path.name), "--save_dir", str(test_save_dir)]
try:
    spec.loader.exec_module(scan)
finally:
    sys.argv = _orig_argv

_tmp_test_dir = tempfile.mkdtemp(prefix="scan_zip_")


def _make_cfg(scan_dir: str, save_dir: str, **kw) -> scan.ScanConfig:
    cfg = scan.ScanConfig(save_dir=save_dir, scan_dir=scan_dir, **kw)
    return cfg


def _make_logger(save_dir: str = _tmp_test_dir):
    return scan.create_logger(scan.ScanConfig(save_dir=save_dir))


def _make_zip_session(zpath: Path, session_id: str, series=2, slices_per=2,
                      modality='MR', subdir='studies') -> None:
    """Create a zip with ``series`` sessions:
    ``subdir/<session_id>-<k>/series<k>_<t>.dcm`` for k in 1..series."""
    import io as _io
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as zf:
        for s in range(1, series + 1):
            for t in range(1, slices_per + 1):
                ds = _make_dcm_bytes(session_id, series=s, slice_idx=t, modality=modality)
                arcname = f'{subdir}/{session_id}/series{s}_{t:02d}.dcm'
                zf.writestr(arcname, ds)


def _make_dcm_bytes(patient_id, series=1, slice_idx=1, modality='MR'):
    """Build a minimal in-memory DICOM byte string (pydicom)."""
    import datetime
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ImplicitVRLittleEndian, generate_uid

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.ImplementationClassUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ImplicitVRLittleEndian

    ds = FileDataset('', {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.PatientID = str(patient_id)
    ds.Modality = modality
    ds.SeriesNumber = series
    ds.StudyDate = datetime.datetime.now().strftime('%Y%m%d')
    ds.BodyPartExamined = 'BREAST'

    import io as _io
    buf = _io.BytesIO()
    ds.save_as(buf, write_like_original=False, enforce_file_format=True)
    return buf.getvalue()


# ---------------------------------------------------------------------
# expand_zips unit behavior
# ---------------------------------------------------------------------

def test_expand_zips_layout_and_marker(tmp_path):
    scan_dir = tmp_path / "raw"
    save_dir = tmp_path / "out"
    scan_dir.mkdir()
    save_dir.mkdir()
    _make_zip_session(scan_dir / "sessionA.zip", "SID_A", series=2, slices_per=2)

    cfg = _make_cfg(str(scan_dir), str(save_dir))
    logger = _make_logger(str(save_dir))
    staging = scan.expand_zips(cfg, logger)

    assert staging is not None
    staging_p = Path(staging)
    assert staging_p == scan_dir / "_dicom_extracted"
    files = sorted(p.name for p in (staging_p / "sessionA" / "studies" / "SID_A").glob("*.dcm"))
    assert len(files) == 4
    marker = staging_p / "sessionA" / ".expanded.json"
    assert marker.is_file()

    # re-run: idempotent
    cfg2 = _make_cfg(str(scan_dir), str(save_dir))
    staging2 = scan.expand_zips(cfg2, _make_logger(str(save_dir)))
    assert staging2 == staging
    assert len(list((staging_p / "sessionA" / "studies" / "SID_A").glob("*.dcm"))) == 4


def test_expand_zips_noop_without_zips(tmp_path):
    scan_dir = tmp_path / "raw"
    save_dir = tmp_path / "out"
    scan_dir.mkdir()
    save_dir.mkdir()
    make_minimal_dcm(str(scan_dir / "loose.dcm"), modality='MR')

    cfg = _make_cfg(str(scan_dir), str(save_dir))
    staging = scan.expand_zips(cfg, _make_logger(str(save_dir)))
    assert staging is None
    assert not (scan_dir / "_dicom_extracted").exists()


def test_expand_zips_rejects_zip_slip(tmp_path):
    scan_dir = tmp_path / "raw"
    save_dir = tmp_path / "out"
    scan_dir.mkdir()
    save_dir.mkdir()

    evil = scan_dir / "evil.zip"
    with zipfile.ZipFile(evil, 'w') as zf:
        zf.writestr("../escaped.dcm", b"not a dicom")

    cfg = _make_cfg(str(scan_dir), str(save_dir))
    staging = scan.expand_zips(cfg, _make_logger(str(save_dir)))

    # Nothing escaped the staging root
    assert not (tmp_path / "escaped.dcm").exists()
    # Partial dir from the failed zip was cleaned up
    if staging is not None:
        assert not (Path(staging) / "evil").exists()


# ---------------------------------------------------------------------
# main() end-to-end
# ---------------------------------------------------------------------

def _run_main(cfg, save_dir, out_name='Data_table.csv'):
    logger = _make_logger(str(save_dir))
    # main() logs into the named logger; keep stdout quiet
    scan.main(cfg, logger, out_name=out_name)
    return pd.read_csv(os.path.join(save_dir, out_name))


def test_main_end_to_end_zips_only(tmp_path):
    scan_dir = tmp_path / "raw"
    save_dir = tmp_path / "out"
    scan_dir.mkdir()
    save_dir.mkdir()
    _make_zip_session(scan_dir / "sessionA.zip", "SID_A", series=2, slices_per=2)
    _make_zip_session(scan_dir / "sessionB.zip", "SID_B", series=1, slices_per=3)

    cfg = _make_cfg(str(scan_dir), str(save_dir))
    table = _run_main(cfg, str(save_dir))

    assert len(table) == 3, f'expected 3 series rows, got {len(table)}'
    paths = table['PATH'].astype(str).tolist()
    staging = str(scan_dir / "_dicom_extracted")
    assert all(staging in p for p in paths), f'PATHs must point into staging: {paths}'
    # per-series representative: one row per (session, series)
    keys = set()
    for p in paths:
        base = os.path.basename(p)
        series_part = base.split('_')[0].lstrip('series')
        sess = 'SID_A' if 'SID_A' in p else ('SID_B' if 'SID_B' in p else '?')
        keys.add((sess, series_part))
    assert len(keys) == 3


def test_main_mixed_zips_and_loose(tmp_path):
    scan_dir = tmp_path / "raw"
    save_dir = tmp_path / "out"
    scan_dir.mkdir()
    save_dir.mkdir()

    # loose tree
    loose = scan_dir / "loose_session"
    loose.mkdir()
    make_minimal_dcm(str(loose / "series7_1.dcm"), modality='MR', series_number=7)
    make_minimal_dcm(str(loose / "series7_2.dcm"), modality='MR', series_number=7)

    # zip tree with a single series, distinct number from the loose one
    _make_zip_session(scan_dir / "sessionC.zip", "SID_C", series=1, slices_per=3)

    cfg = _make_cfg(str(scan_dir), str(save_dir))
    table = _run_main(cfg, str(save_dir))

    paths = table['PATH'].astype(str).tolist()
    assert len(table) == 2, f'expected exactly 2 rows (no double count), got {len(table)}: {paths}'
    assert any('loose_session' in p for p in paths)
    assert any('sessionC' in p for p in paths)
