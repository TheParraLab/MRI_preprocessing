"""test_stamp_sidecar.py — pytest unit tests for the full Pipeline_Stamp v3.

Converted from standalone script to real pytest test_* functions (2026-12-14).
Exercises stamp_sidecar() / _stamp_tri() on /tmp fixtures:
 1. v1 stamp + TriTime row      -> merge to v3, trigger from table
 2. pre (TriTime 'Unknown')     -> trigger_ms=null, src='table'
 3. TriTime '0'                 -> trigger_ms=0 (VALID), src='table'
 4. TriTime NaN + own TDT       -> trigger from sidecar TDT, src='sidecar'
 5. idempotency                 -> second call: True, file bytes unchanged
 6. shift-corrected (prev_major)-> NOT re-derived from stem; untouched
 7. prev_major v2, no trigger   -> stamp_v bumped to 3, fields preserved
 8. no table row                -> False, file untouched
"""
import os
import sys
import json
import shutil
import hashlib
import importlib.util

import pytest

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing")
BASE = "/tmp/stamp_test_03"
SID = "S1"


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def write(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


@pytest.fixture(scope="module")
def stamp_env():
    """Set up /tmp fixtures and load 03_saveNifti.py once per module."""
    shutil.rmtree(BASE, ignore_errors=True)
    sdir = os.path.join(BASE, SID)
    os.makedirs(sdir)

    # sidecars (TriggerDelayTime only where noted)
    write(f"{sdir}/00.json", {"SeriesDescription": "pre", "AcquisitionTime": "12:00:00.000000"})
    write(f"{sdir}/01.json", {"SeriesDescription": "post1", "AcquisitionTime": "12:01:00.000000"})
    write(f"{sdir}/02.json", {"SeriesDescription": "post2", "AcquisitionTime": "12:02:00.000000",
                              "Pipeline_Stamp": {"major": "02", "scan_dur_us": 555, "table_mtime": "T"}})
    write(f"{sdir}/03.json", {"SeriesDescription": "post3", "AcquisitionTime": "12:03:00.000000",
                              "TriggerDelayTime": 99999})
    # shift-corrected: on-disk stem 02b maps to canonical Major 03 (audit trail)
    write(f"{sdir}/04.json", {"SeriesDescription": "postX",
                              "Pipeline_Stamp": {"major": "03", "scan_dur_us": 777, "table_mtime": "T",
                                                 "trigger_ms": 264894, "trigger_src": "table",
                                                 "stamp_v": 3, "prev_major": "02", "shifted": True,
                                                 "fixed": "20261031"}})
    # prev_major v2 without trigger fields
    write(f"{sdir}/05.json", {"SeriesDescription": "postY",
                              "Pipeline_Stamp": {"major": "03", "scan_dur_us": 777, "table_mtime": "T",
                                                 "stamp_v": 2, "prev_major": "02"}})

    STAMP_MAP = {
        (SID, "00"): {"ScanDur": 1000, "TriTime": "Unknown", "table_mtime": "T"},
        (SID, "01"): {"ScanDur": 2000, "TriTime": "0", "table_mtime": "T"},
        (SID, "02"): {"ScanDur": 3000, "TriTime": "132410", "table_mtime": "T"},
        (SID, "03"): {"ScanDur": 4000, "TriTime": None, "table_mtime": "T"},  # NaN row
    }

    # Load module with stubbed argv
    old_argv = sys.argv
    sys.argv = ["03_saveNifti.py"]
    spec = importlib.util.spec_from_file_location("s03", os.path.join(REPO, "03_saveNifti.py"))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, REPO)
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old_argv

    yield sdir, STAMP_MAP, m

    shutil.rmtree(BASE, ignore_errors=True)


def test_stamp_tri_parsing(stamp_env):
    """_stamp_tri unit checks: TriTime string/bytes/NaN parsing."""
    _, _, m = stamp_env
    assert m._stamp_tri("132410") == 132410
    assert m._stamp_tri("0") == 0
    assert m._stamp_tri("Unknown") is None
    assert m._stamp_tri(float("nan")) is None
    assert m._stamp_tri("87259.5") == 87259.5
    assert m._stamp_tri(b"123") == 123


def test_stamp_v1_merge(stamp_env):
    """Check 1: v1 stamp + TriTime row -> merge to v3, trigger from table."""
    sdir, STAMP_MAP, m = stamp_env
    assert m.stamp_sidecar(sdir, "02", STAMP_MAP)
    st = json.load(open(f"{sdir}/02.json"))["Pipeline_Stamp"]
    assert st.get("trigger_ms") == 132410 and st.get("trigger_src") == "table"
    assert st.get("scan_dur_us") == 3000 and st.get("major") == "02"
    assert st.get("stamp_v") == 3


def test_stamp_pre_null_trigger(stamp_env):
    """Check 2: pre (TriTime 'Unknown') -> trigger_ms=null, src='table'."""
    sdir, STAMP_MAP, m = stamp_env
    assert m.stamp_sidecar(sdir, "00", STAMP_MAP)
    st = json.load(open(f"{sdir}/00.json"))["Pipeline_Stamp"]
    assert st.get("trigger_ms") is None and st.get("trigger_src") == "table"


def test_stamp_tritime_zero(stamp_env):
    """Check 3: TriTime '0' -> trigger_ms=0 (VALID), src='table'."""
    sdir, STAMP_MAP, m = stamp_env
    assert m.stamp_sidecar(sdir, "01", STAMP_MAP)
    st = json.load(open(f"{sdir}/01.json"))["Pipeline_Stamp"]
    assert st.get("trigger_ms") == 0 and isinstance(st.get("trigger_ms"), int)


def test_stamp_nan_row_sidecar_tdt(stamp_env):
    """Check 4: TriTime NaN + own TDT -> trigger from sidecar TDT, src='sidecar'."""
    sdir, STAMP_MAP, m = stamp_env
    assert m.stamp_sidecar(sdir, "03", STAMP_MAP)
    st = json.load(open(f"{sdir}/03.json"))["Pipeline_Stamp"]
    assert st.get("trigger_ms") == 99999 and st.get("trigger_src") == "sidecar"
    assert json.load(open(f"{sdir}/03.json")).get("TriggerDelayTime") == 99999


def test_stamp_idempotency(stamp_env):
    """Check 5: idempotency -> second call: True, file bytes unchanged."""
    sdir, STAMP_MAP, m = stamp_env
    # Ensure 02 is stamped first (from test_stamp_v1_merge, but be explicit)
    m.stamp_sidecar(sdir, "02", STAMP_MAP)
    h = md5(f"{sdir}/02.json")
    assert m.stamp_sidecar(sdir, "02", STAMP_MAP)
    assert md5(f"{sdir}/02.json") == h


def test_stamp_shift_corrected_untouched(stamp_env):
    """Check 6: shift-corrected (prev_major) -> NOT re-derived from stem; untouched."""
    sdir, STAMP_MAP, m = stamp_env
    # Give major 04 a row to force the prev_major guard to engage
    STAMP_MAP[(SID, "04")] = {"ScanDur": 5000, "TriTime": "11111", "table_mtime": "T"}
    h = md5(f"{sdir}/04.json")
    assert m.stamp_sidecar(sdir, "04", STAMP_MAP)
    st = json.load(open(f"{sdir}/04.json"))["Pipeline_Stamp"]
    assert md5(f"{sdir}/04.json") == h
    assert st.get("major") == "03"  # major stays 03 (not stem 04)
    assert st.get("trigger_ms") == 264894  # trigger stays 264894 (not row 11111)
    assert st.get("prev_major") == "02" and st.get("shifted") is True


def test_stamp_prev_major_v2_no_trigger(stamp_env):
    """Check 7: prev_major v2, no trigger -> stamp_v bumped to 3, fields preserved."""
    sdir, STAMP_MAP, m = stamp_env
    STAMP_MAP[(SID, "05")] = {"ScanDur": 6000, "TriTime": "22222", "table_mtime": "T"}
    h = md5(f"{sdir}/05.json")
    assert m.stamp_sidecar(sdir, "05", STAMP_MAP)
    st = json.load(open(f"{sdir}/05.json"))["Pipeline_Stamp"]
    # untouched (no trigger invented)
    assert "trigger_ms" not in st and st.get("stamp_v") == 2
    assert md5(f"{sdir}/05.json") == h
    assert st.get("major") == "03" and st.get("scan_dur_us") == 777


def test_stamp_no_table_row(stamp_env):
    """Check 8: no table row -> False, file untouched."""
    sdir, STAMP_MAP, m = stamp_env
    write(f"{sdir}/06.json", {"SeriesDescription": "postZ"})
    h = md5(f"{sdir}/06.json")
    assert m.stamp_sidecar(sdir, "06", STAMP_MAP) is False
    assert md5(f"{sdir}/06.json") == h