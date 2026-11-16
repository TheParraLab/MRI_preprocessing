#!/usr/bin/env python3
"""test_sidecar_carry.py — unit tests for sidecar propagation in 04/05 and
sidecar-primary timing selection in 06.

Exercises, on /tmp fixtures:
 04 _carry_sidecar:
  1. pre-scan session        -> sidecar copied under same stem, bytes-identical
  2. no-pre-scan renumber    -> 01.json -> 00.json, major='00', prev_major='01',
                                provenance fields (ras_major/shifted/fixed/
                                trigger_ms/trigger_src) preserved
  3. 00a -> 00 merge         -> 00a.json -> 00.json with prev_major='00a'
  4. existing dst            -> never overwritten (idempotent resume)
  5. missing src             -> no-op
  6. unreadable sidecar      -> no-op, no partial file
  7. no Pipeline_Stamp       -> file carried through unchanged
 04 RAS_convert end-to-end (contiguity audit, Option A 2026-11-12):
 15. gap signature 00+02..04 -> compacted 00..03, warnings + sidecar prev_major
 16. bad gap (00,01,03)      -> loud abort, no outputs
 17. contiguous 00..03       -> identity, no renumber
 18. no pre-scan 01..04      -> legacy decrement preserved
 05 _carry_sidecars:
  8. copies missing sidecars into coreg dir (content-identical)
  9. existing dst            -> not overwritten
 10. missing src             -> skipped, count correct
 06 generate_slopes (timing source selection):
 11. full sidecars + no CSV  -> session completes (sidecar-primary,
                                pre resolved via sidecar scan_dur_us)
 12. full sidecars + WRONG CSV -> session completes, CSV never consulted
                                ('Timing source: sidecars', no fallback)
 13. missing sidecar + CSV   -> CSV fallback used (warning logged)
 14. missing sidecar + no CSV-> session skipped, no output
"""
import os, sys, json, shutil, hashlib, importlib.util
import numpy as np
import nibabel as nib

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing")
BASE = "/tmp/sidecar_carry_test"

def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def read(path):
    with open(path, "r") as f:
        return json.load(f)

shutil.rmtree(BASE, ignore_errors=True)
os.makedirs(BASE)

# ---------------------------------------------------------------------------
# Module loading (scripts parse argv at import; stub a clean argv)
# ---------------------------------------------------------------------------
def load(name, argv):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, argv))
    m = importlib.util.module_from_spec(spec)
    old_argv = sys.argv
    sys.argv = [argv]
    sys.path.insert(0, REPO)
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old_argv
    return m

class Rec:
    """Recorder standing in for the toolbox LOGGER proxy."""
    def __init__(self):
        self.msgs = []
    def _log(self, level, msg):
        self.msgs.append((level, str(msg)))
    def debug(self, msg):   self._log("D", msg)
    def info(self, msg):    self._log("I", msg)
    def warning(self, msg): self._log("W", msg)
    def error(self, msg):   self._log("E", msg)

m04 = load("s04", "04_saveRAS.py")
m05 = load("s05", "05_alignScans.py")
m06 = load("s06", "06_genInputs.py")
r04, r05, r06 = Rec(), Rec(), Rec()
m04.LOGGER = r04
m05.LOGGER = r05
m06.LOGGER = r06

ok = fail = 0
def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  PASS {name}")
    else:
        fail += 1
        print(f"  FAIL {name} {detail}")

PROV = {"major": "01", "scan_dur_us": 101315, "table_mtime": "T",
        "trigger_ms": 87259, "trigger_src": "table", "stamp_v": 3,
        "shifted": True, "fixed": "20261031", "ras_major": "00", "tol_sec": 60}

# ---------------------------------------------------------------------------
# 04 fixtures
# ---------------------------------------------------------------------------
N4 = os.path.join(BASE, "nifti_04")     # no-pre-scan: 01..04
R4 = os.path.join(BASE, "ras_04")
NP4 = os.path.join(BASE, "nifti_04_pre")  # with pre-scan: 00..03
RP4 = os.path.join(BASE, "ras_04_pre")
N0a = os.path.join(BASE, "nifti_04_00a")  # pre-scan present, 00a survivor
R0a = os.path.join(BASE, "ras_04_00a")
for d in (N4, R4, NP4, RP4, N0a, R0a):
    os.makedirs(d, exist_ok=True)
write(f"{N4}/01.json", {"SeriesDescription": "post1", "AcquisitionTime": "12:01:00.000000",
                        "Pipeline_Stamp": dict(PROV)})
write(f"{N4}/02.json", {"SeriesDescription": "post2", "AcquisitionTime": "12:02:00.000000",
                        "Pipeline_Stamp": dict(PROV, **{"major": "02", "trigger_ms": 174518})})
write(f"{NP4}/00.json", {"SeriesDescription": "pre", "AcquisitionTime": "12:00:00.000000",
                         "Pipeline_Stamp": {"major": "00", "scan_dur_us": 130651856,
                                             "trigger_ms": None, "trigger_src": "table",
                                             "stamp_v": 3}})
write(f"{NP4}/01.json", {"SeriesDescription": "post1", "AcquisitionTime": "12:01:00.000000"})
write(f"{N0a}/00.json", {"SeriesDescription": "pre FS", "AcquisitionTime": "12:00:00.000000",
                          "Pipeline_Stamp": {"major": "00", "trigger_ms": None, "stamp_v": 3}})
write(f"{N0a}/00a.json", {"SeriesDescription": "pre FS", "AcquisitionTime": "12:00:30.000000",
                           "Pipeline_Stamp": {"major": "00a", "trigger_ms": None, "stamp_v": 3}})
write(f"{N0a}/01.json", {"SeriesDescription": "post1", "AcquisitionTime": "12:01:00.000000"})
# unreadable sidecar
with open(f"{N4}/99.json", "w") as f:
    f.write("{not json")

print("== 04 _carry_sidecar ==")
# 1. with pre-scan: same stem, content unchanged
m04._carry_sidecar(NP4, RP4, "00", "00")
check("04a same-stem copy", os.path.exists(f"{RP4}/00.json")
      and read(f"{RP4}/00.json") == read(f"{NP4}/00.json"))
m04._carry_sidecar(NP4, RP4, "01", "01")
check("04b no-stamp sidecar carried", os.path.exists(f"{RP4}/01.json")
      and read(f"{RP4}/01.json") == read(f"{NP4}/01.json"))

# 2. no-pre-scan renumber 01 -> 00
m04._carry_sidecar(N4, R4, "01", "00")
d = read(f"{R4}/00.json")
s = d.get("Pipeline_Stamp", {})
check("04c renamed 01->00", os.path.exists(f"{R4}/00.json"))
check("04d major updated", s.get("major") == "00", f"got {s.get('major')}")
check("04e prev_major kept", s.get("prev_major") == "01", f"got {s.get('prev_major')}")
check("04f provenance preserved",
      s.get("ras_major") == "00" and s.get("shifted") is True
      and s.get("fixed") == "20261031" and s.get("trigger_ms") == 87259
      and s.get("trigger_src") == "table" and s.get("tol_sec") == 60)
# 3. 00a -> 00 merge
m04._carry_sidecar(N0a, R0a, "00a", "00")
s = read(f"{R0a}/00.json").get("Pipeline_Stamp", {})
check("04g 00a->00 merge", os.path.exists(f"{R0a}/00.json")
      and s.get("major") == "00" and s.get("prev_major") == "00a")

# 4. idempotency: existing dst untouched
before = md5(f"{R4}/00.json")
write(f"{N4}/01.json", {"SeriesDescription": "MUTATED", "Pipeline_Stamp": {"major": "99"}})
m04._carry_sidecar(N4, R4, "01", "00")
check("04h existing dst not overwritten", md5(f"{R4}/00.json") == before)

# 5. missing src
m04._carry_sidecar(N4, R4, "77", "76")
check("04i missing src no-op", not os.path.exists(f"{R4}/76.json"))

# 6. unreadable sidecar
m04._carry_sidecar(N4, R4, "99", "98")
check("04j unreadable no-op", not os.path.exists(f"{R4}/98.json")
      and not os.path.exists(f"{R4}/98.json.tmp"))

# ---------------------------------------------------------------------------
# 04 RAS_convert end-to-end: contiguity audit + gap compaction (Option A)
# ---------------------------------------------------------------------------
def mk_niftis(d, stems):
    os.makedirs(d, exist_ok=True)
    for s in stems:
        img = nib.Nifti1Image(np.random.RandomState(int(s) + 1).rand(4, 4, 2).astype("float32"),
                              np.eye(4))
        nib.save(img, f"{d}/{s}.nii.gz")
        write(f"{d}/{s}.json", {"SeriesDescription": f"sc{s}",
                                "Pipeline_Stamp": {"major": s, "trigger_ms": 1000 * int(s),
                                                   "trigger_src": "table", "stamp_v": 3}})

def run04(d, out):
    os.makedirs(out, exist_ok=True)
    pf = os.path.join(m04.LOG_DIR, ".progress", "04_saveRAS.txt")
    if os.path.exists(pf):          # fresh progress state per run
        os.remove(pf)
    old_save = m04.SAVE_DIR
    m04.SAVE_DIR = out              # check_disk_space reads the module global
    r04.msgs.clear()
    res = m04.RAS_convert(d, save_path=out)
    m04.SAVE_DIR = old_save
    return res

NG, RG = os.path.join(BASE, "nifti_04_gap"), os.path.join(BASE, "ras_04_gap")
NB, RB = os.path.join(BASE, "nifti_04_badgap"), os.path.join(BASE, "ras_04_badgap")
NC, RC = os.path.join(BASE, "nifti_04_contig"), os.path.join(BASE, "ras_04_contig")
ND, RD = os.path.join(BASE, "nifti_04_nopre"), os.path.join(BASE, "ras_04_nopre")
mk_niftis(NG, ["00", "02", "03", "04"])   # renumber signature: 00 + 02..04
mk_niftis(NB, ["00", "01", "03"])         # bad gap: 02 missing
mk_niftis(NC, ["00", "01", "02", "03"])   # contiguous: identity
mk_niftis(ND, ["01", "02", "03", "04"])   # no pre-scan: legacy decrement

def ras_outs(d):
    return {f[:-len("_RAS.nii.gz")] for f in os.listdir(d) if f.endswith("_RAS.nii.gz")}

def outdir(d, out):
    # RAS_convert nests outputs under <save_path>/<basename(input dir)>
    # (04_saveRAS.py: save_path = os.path.join(save_path, dir.split(os.sep)[-1]))
    return os.path.join(out, os.path.basename(d))

print("== 04 RAS_convert: contiguity audit (Option A) ==")
# 15. gap signature -> compacted 00..03
res = run04(NG, RG)
check("04k gap signature compacted", res == 'completed' and ras_outs(outdir(NG, RG)) == {"00", "01", "02", "03"},
      f"res={res} got {sorted(ras_outs(outdir(NG, RG)))}")
check("04l renumber warnings logged",
      any("01 missing (renumber signature" in m for _, m in r04.msgs)
      and any("Renaming 02.nii.gz → 01.nii.gz" in m for _, m in r04.msgs),
      f"msgs={[m for _, m in r04.msgs if 'Renam' in m or 'signature' in m]}")
s = read(f"{outdir(NG, RG)}/01.json").get("Pipeline_Stamp", {})
check("04m compacted sidecar major/prev", s.get("major") == "01" and s.get("prev_major") == "02",
      f"got {s}")
s0 = read(f"{outdir(NG, RG)}/00.json").get("Pipeline_Stamp", {})
check("04n anchor 00 untouched", s0.get("major") == "00" and "prev_major" not in s0, f"got {s0}")

# 16. bad gap -> loud abort, no outputs
res = run04(NB, RB)
check("04o bad gap aborts loudly", res is None and ras_outs(outdir(NB, RB)) == set()
      and any(lvl == "E" and "Non-contiguous numeric stems" in m for lvl, m in r04.msgs),
      f"res={res} outs={sorted(ras_outs(outdir(NB, RB)))} errs={[m for lvl, m in r04.msgs if lvl == 'E']}")

# 17. contiguous -> identity, no renumber
run04(NC, RC)
check("04p contiguous identity", ras_outs(outdir(NC, RC)) == {"00", "01", "02", "03"}
      and not any("Renaming" in m for _, m in r04.msgs), f"got {sorted(ras_outs(outdir(NC, RC)))}")

# 18. no pre-scan -> legacy decrement preserved
run04(ND, RD)
check("04q no-pre-scan decrement kept", ras_outs(outdir(ND, RD)) == {"00", "01", "02", "03"}
      and any("Pre-scan 00 missing" in m for _, m in r04.msgs), f"got {sorted(ras_outs(outdir(ND, RD)))}")

# ---------------------------------------------------------------------------
# 05 fixtures
# ---------------------------------------------------------------------------
N5 = os.path.join(BASE, "ras_05")       # session dir (RAS) with sidecars
C5 = os.path.join(BASE, "coreg_05")
os.makedirs(f"{N5}/S1", exist_ok=True)
os.makedirs(f"{C5}/S1", exist_ok=True)
write(f"{N5}/S1/00.json", {"Pipeline_Stamp": {"major": "00"}})
write(f"{N5}/S1/01.json", {"Pipeline_Stamp": {"major": "01"}})
# pre-existing coreg sidecar with DIFFERENT content (must not be clobbered)
write(f"{C5}/S1/00.json", {"Pipeline_Stamp": {"major": "00", "sentinel": True}})

print("== 05 _carry_sidecars ==")
n = m05._carry_sidecars(f"{N5}/S1", f"{C5}/S1", ["00", "01", "02"])
check("05a carries missing only", n == 1 and os.path.exists(f"{C5}/S1/01.json"))
check("05b content identical", read(f"{C5}/S1/01.json") == read(f"{N5}/S1/01.json"))
check("05c existing untouched",
      read(f"{C5}/S1/00.json").get("Pipeline_Stamp", {}).get("sentinel") is True)
check("05d missing src skipped", not os.path.exists(f"{C5}/S1/02.json"))

# ---------------------------------------------------------------------------
# 06 fixtures: synthetic coreg session (4 volumes + sidecars)
# ---------------------------------------------------------------------------
def mk_vols(sid):
    d = os.path.join(BASE, "coreg_06", sid)
    os.makedirs(d, exist_ok=True)
    for i in range(4):
        img = nib.Nifti1Image(np.random.RandomState(i).rand(4, 4, 2).astype("float32"),
                              np.eye(4))
        nib.save(img, f"{d}/{i:02d}_RAS.nii.gz")
    return d

STAMP_OK = {
    "00": {"major": "00", "scan_dur_us": 130651856, "trigger_ms": None, "trigger_src": "table", "stamp_v": 3},
    "01": {"major": "01", "scan_dur_us": 973654,   "trigger_ms": 87259,  "trigger_src": "table", "stamp_v": 3},
    "02": {"major": "02", "scan_dur_us": 951204,   "trigger_ms": 174518, "trigger_src": "table", "stamp_v": 3},
    "03": {"major": "03", "scan_dur_us": 962331,   "trigger_ms": 261737, "trigger_src": "table", "stamp_v": 3},
}

def mk_sidecars(sid, drop=()):
    d = os.path.join(BASE, "coreg_06", sid)
    for i in range(4):
        stem = f"{i:02d}"
        if stem in drop:
            continue
        write(f"{d}/{stem}.json",
              {"SeriesDescription": f"sc{stem}", "AcquisitionTime": f"12:{i:02d}:00.000000",
               "Pipeline_Stamp": dict(STAMP_OK[stem])})

def wrong_df(sid):
    rows = []
    for i in range(4):
        rows.append({"SessionID": sid, "Major": str(i), "Series_desc": f"s{i}",
                     "TriTime": "999999", "ScanDur": 1.0,
                     "AcqTime": "23:59:00.000000"})
    return m06.pd.DataFrame(rows)

def good_df(sid):
    rows = []
    tt = ["Unknown", "87259", "174518", "261737"]
    dur = [130651856.0, 973654.0, 951204.0, 962331.0]
    for i in range(4):
        rows.append({"SessionID": sid, "Major": str(i), "Series_desc": f"s{i}",
                     "TriTime": tt[i], "ScanDur": dur[i],
                     "AcqTime": f"12:{i:02d}:00.000000"})
    return m06.pd.DataFrame(rows)

def run06(sid, df):
    mk_vols(sid)
    mk_sidecars(sid, drop=("02",) if "missing" in sid else ())
    out = os.path.join(BASE, "inputs_06", sid)
    os.makedirs(os.path.dirname(out), exist_ok=True)  # SAVE_DIR must exist
    m06.LOAD_DIR = os.path.join(BASE, "coreg_06")
    m06.SAVE_DIR = os.path.join(BASE, "inputs_06")
    m06.Data_table = df
    r06.msgs.clear()
    m06.generate_slopes(sid)
    return out

print("== 06 timing source selection ==")
# 11. sidecars + no CSV
out = run06("S1_sidecar", None)
check("06a sidecar-only completes",
      os.path.exists(f"{out}/pre.nii") and os.path.exists(f"{out}/slope1.nii"),
      f"msgs={r06.msgs[-3:]}")
check("06b sidecar branch logged",
      any("Timing source: sidecars" in m for _, m in r06.msgs))
check("06c pre via sidecar scan_dur",
      any("pre via ScanDur" in m for _, m in r06.msgs),
      f"msgs={r06.msgs[-3:]}")

# 12. sidecars + WRONG csv -> csv never consulted
out = run06("S2_sidecar_csv", wrong_df("S2_sidecar_csv"))
check("06d csv ignored w/ full sidecars",
      os.path.exists(f"{out}/pre.nii")
      and not any("CSV fallback" in m for _, m in r06.msgs)
      and any("Timing source: sidecars" in m for _, m in r06.msgs))

# 13. missing sidecar + csv -> fallback
out = run06("S3_missing", good_df("S3_missing"))
check("06e csv fallback used",
      os.path.exists(f"{out}/pre.nii")
      and any("CSV fallback" in m for _, m in r06.msgs),
      f"msgs={r06.msgs[-3:]}")

# 14. missing sidecar + no csv -> skipped
out = run06("S4_missing", None)
check("06f no csv no sidecars -> skip",
      not os.path.exists(f"{out}/pre.nii")
      and any("no timing table" in m for _, m in r06.msgs),
      f"msgs={r06.msgs[-3:]}")

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
