#!/usr/bin/env python3
"""stamp_03_test.py — synthetic unit tests for the full Pipeline_Stamp v3.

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
import os, sys, json, shutil, hashlib, importlib.util

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing")  # repo code/preprocessing
BASE = "/tmp/stamp_test_03"
SID = "S1"

def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def write(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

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

sys.argv = ["03_saveNifti.py"]
spec = importlib.util.spec_from_file_location("s03", os.path.join(REPO, "03_saveNifti.py"))
m = importlib.util.module_from_spec(spec)
sys.path.insert(0, REPO)
spec.loader.exec_module(m)

ok = fail = 0
def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  PASS {name}")
    else:
        fail += 1
        print(f"  FAIL {name} {detail}")

# _stamp_tri unit checks
check("tri '132410' -> 132410 (int)", m._stamp_tri("132410") == 132410)
check("tri '0' -> 0 (VALID)", m._stamp_tri("0") == 0)
check("tri 'Unknown' -> None", m._stamp_tri("Unknown") is None)
check("tri NaN -> None", m._stamp_tri(float("nan")) is None)
check("tri 87259.5 -> 87259.5 (float kept)", m._stamp_tri("87259.5") == 87259.5)
check("tri b'123' bytes -> 123", m._stamp_tri(b"123") == 123)

# 1. v1 merge
check("1: stamp v1 file", m.stamp_sidecar(sdir, "02", STAMP_MAP))
st = json.load(open(f"{sdir}/02.json"))["Pipeline_Stamp"]
check("1: trigger 132410 from table", st.get("trigger_ms") == 132410 and st.get("trigger_src") == "table", str(st))
check("1: major preserved, scan_dur refreshed from row", st.get("scan_dur_us") == 3000 and st.get("major") == "02", str(st))
check("1: stamp_v 3", st.get("stamp_v") == 3)

# 2. pre -> null trigger
check("2: stamp pre", m.stamp_sidecar(sdir, "00", STAMP_MAP))
st = json.load(open(f"{sdir}/00.json"))["Pipeline_Stamp"]
check("2: trigger_ms null, src table", st.get("trigger_ms") is None and st.get("trigger_src") == "table", str(st))

# 3. TriTime '0'
check("3: stamp 01", m.stamp_sidecar(sdir, "01", STAMP_MAP))
st = json.load(open(f"{sdir}/01.json"))["Pipeline_Stamp"]
check("3: trigger_ms == 0 (int)", st.get("trigger_ms") == 0 and isinstance(st.get("trigger_ms"), int), str(st))

# 4. NaN row + own TDT
check("4: stamp 03", m.stamp_sidecar(sdir, "03", STAMP_MAP))
st = json.load(open(f"{sdir}/03.json"))["Pipeline_Stamp"]
check("4: trigger 99999 from sidecar TDT", st.get("trigger_ms") == 99999 and st.get("trigger_src") == "sidecar", str(st))
check("4: dcm2niix TDT key preserved", json.load(open(f"{sdir}/03.json")).get("TriggerDelayTime") == 99999)

# 5. idempotency
h = md5(f"{sdir}/02.json")
check("5: re-stamp returns True", m.stamp_sidecar(sdir, "02", STAMP_MAP))
check("5: bytes unchanged", md5(f"{sdir}/02.json") == h)

# 6. shift-corrected untouched (stem '04' -> major '04' NOT in map; use a map hit instead)
#    give major 04 a row to force the prev_major guard to engage
STAMP_MAP[(SID, "04")] = {"ScanDur": 5000, "TriTime": "11111", "table_mtime": "T"}
h = md5(f"{sdir}/04.json")
check("6: shift-corrected returns True", m.stamp_sidecar(sdir, "04", STAMP_MAP))
st = json.load(open(f"{sdir}/04.json"))["Pipeline_Stamp"]
check("6: bytes unchanged", md5(f"{sdir}/04.json") == h)
check("6: major stays 03 (not stem 04)", st.get("major") == "03")
check("6: trigger stays 264894 (not row 11111)", st.get("trigger_ms") == 264894)
check("6: prev_major/shifted preserved", st.get("prev_major") == "02" and st.get("shifted") is True)

# 7. prev_major v2 without trigger fields -> left untouched (never invent
# trigger from the stem row; the shift bug is exactly stem-row != canonical row)
STAMP_MAP[(SID, "05")] = {"ScanDur": 6000, "TriTime": "22222", "table_mtime": "T"}
h = md5(f"{sdir}/05.json")
check("7: v2 prev_major returns True", m.stamp_sidecar(sdir, "05", STAMP_MAP))
st = json.load(open(f"{sdir}/05.json"))["Pipeline_Stamp"]
check("7: untouched (no trigger invented)", "trigger_ms" not in st and st.get("stamp_v") == 2, str(st))
check("7: bytes unchanged", md5(f"{sdir}/05.json") == h)
check("7: major/scan_dur preserved", st.get("major") == "03" and st.get("scan_dur_us") == 777)

# 8. no row
write(f"{sdir}/06.json", {"SeriesDescription": "postZ"})
h = md5(f"{sdir}/06.json")
check("8: no-row returns False", m.stamp_sidecar(sdir, "06", STAMP_MAP) is False)
check("8: file untouched", md5(f"{sdir}/06.json") == h)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
