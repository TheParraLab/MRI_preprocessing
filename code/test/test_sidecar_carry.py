"""test_sidecar_carry.py — pytest unit tests for sidecar propagation in 04/05 and
sidecar-primary timing selection in 06.

Converted from standalone script to real pytest test_* functions (2026-12-14).
Every check from the original script is preserved 1:1 (one check -> one assert,
assert message = original check name). Module-level setup/side effects moved into
a module-scoped fixture so importing the file is clean (no sys.exit at import).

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

NOTE: tests intentionally run in definition order (pytest default); coupled
checks (e.g. renumber -> idempotency) share state within one test function.
"""
import os
import sys
import json
import shutil
import hashlib
import importlib.util
from types import SimpleNamespace

import numpy as np
import nibabel as nib
import pytest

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


PROV = {"major": "01", "scan_dur_us": 101315, "table_mtime": "T",
        "trigger_ms": 87259, "trigger_src": "table", "stamp_v": 3,
        "shifted": True, "fixed": "20261031", "ras_major": "00", "tol_sec": 60}

STAMP_OK = {
    "00": {"major": "00", "scan_dur_us": 130651856, "trigger_ms": None, "trigger_src": "table", "stamp_v": 3},
    "01": {"major": "01", "scan_dur_us": 973654,   "trigger_ms": 87259,  "trigger_src": "table", "stamp_v": 3},
    "02": {"major": "02", "scan_dur_us": 951204,   "trigger_ms": 174518, "trigger_src": "table", "stamp_v": 3},
    "03": {"major": "03", "scan_dur_us": 962331,   "trigger_ms": 261737, "trigger_src": "table", "stamp_v": 3},
}


@pytest.fixture(scope="module")
def env():
    """Build all /tmp fixtures and load 04/05/06 modules once per module."""
    shutil.rmtree(BASE, ignore_errors=True)
    os.makedirs(BASE)

    # --- module loading (scripts parse argv at import; stub a clean argv) ---
    def load(name, argv):
        spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, argv))
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        old_argv = sys.argv
        sys.argv = [argv]
        sys.path.insert(0, REPO)
        try:
            spec.loader.exec_module(m)
        finally:
            sys.argv = old_argv
        return m

    m04 = load("s04", "04_saveRAS.py")
    m05 = load("s05", "05_alignScans.py")
    m06 = load("s06", "06_genInputs.py")
    r04, r05, r06 = Rec(), Rec(), Rec()
    m04.LOGGER = r04
    m05.LOGGER = r05
    m06.LOGGER = r06

    # --- 04 _carry_sidecar fixtures ---
    N4 = os.path.join(BASE, "nifti_04")       # no-pre-scan: 01..04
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

    # --- 04 RAS_convert fixtures: contiguity audit + gap compaction (Option A) ---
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

    def ras_outs(d):
        return {f[:-len("_RAS.nii.gz")] for f in os.listdir(d) if f.endswith("_RAS.nii.gz")}

    def outdir(d, out):
        # RAS_convert nests outputs under <save_path>/<basename(input dir)>
        # (04_saveRAS.py: save_path = os.path.join(save_path, dir.split(os.sep)[-1]))
        return os.path.join(out, os.path.basename(d))

    NG, RG = os.path.join(BASE, "nifti_04_gap"), os.path.join(BASE, "ras_04_gap")
    NB, RB = os.path.join(BASE, "nifti_04_badgap"), os.path.join(BASE, "ras_04_badgap")
    NC, RC = os.path.join(BASE, "nifti_04_contig"), os.path.join(BASE, "ras_04_contig")
    ND, RD = os.path.join(BASE, "nifti_04_nopre"), os.path.join(BASE, "ras_04_nopre")
    mk_niftis(NG, ["00", "02", "03", "04"])   # renumber signature: 00 + 02..04
    mk_niftis(NB, ["00", "01", "03"])         # bad gap: 02 missing
    mk_niftis(NC, ["00", "01", "02", "03"])   # contiguous: identity
    mk_niftis(ND, ["01", "02", "03", "04"])   # no pre-scan: legacy decrement

    # --- 05 _carry_sidecars fixtures ---
    N5 = os.path.join(BASE, "ras_05")       # session dir (RAS) with sidecars
    C5 = os.path.join(BASE, "coreg_05")
    os.makedirs(f"{N5}/S1", exist_ok=True)
    os.makedirs(f"{C5}/S1", exist_ok=True)
    write(f"{N5}/S1/00.json", {"Pipeline_Stamp": {"major": "00"}})
    write(f"{N5}/S1/01.json", {"Pipeline_Stamp": {"major": "01"}})
    # pre-existing coreg sidecar with DIFFERENT content (must not be clobbered)
    write(f"{C5}/S1/00.json", {"Pipeline_Stamp": {"major": "00", "sentinel": True}})

    # --- 06 helpers: synthetic coreg session (4 volumes + sidecars) ---
    def mk_vols(sid):
        d = os.path.join(BASE, "coreg_06", sid)
        os.makedirs(d, exist_ok=True)
        for i in range(4):
            img = nib.Nifti1Image(np.random.RandomState(i).rand(4, 4, 2).astype("float32"),
                                  np.eye(4))
            nib.save(img, f"{d}/{i:02d}_RAS.nii.gz")
        return d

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

    yield SimpleNamespace(
        m04=m04, m05=m05, m06=m06, r04=r04, r05=r05, r06=r06,
        N4=N4, R4=R4, NP4=NP4, RP4=RP4, N0a=N0a, R0a=R0a,
        NG=NG, RG=RG, NB=NB, RB=RB, NC=NC, RC=RC, ND=ND, RD=RD,
        N5=N5, C5=C5, BASE=BASE,
        run04=run04, ras_outs=ras_outs, outdir=outdir,
        run06=run06, wrong_df=wrong_df, good_df=good_df,
    )

    shutil.rmtree(BASE, ignore_errors=True)


# ---------------------------------------------------------------------------
# 04 _carry_sidecar
# ---------------------------------------------------------------------------
def test_04_carry_same_stem(env):
    """04a/04b: with pre-scan -> same stem, content unchanged (incl. no-stamp)."""
    env.m04._carry_sidecar(env.NP4, env.RP4, "00", "00")
    assert (os.path.exists(f"{env.RP4}/00.json")
            and read(f"{env.RP4}/00.json") == read(f"{env.NP4}/00.json")), "04a same-stem copy"
    env.m04._carry_sidecar(env.NP4, env.RP4, "01", "01")
    assert (os.path.exists(f"{env.RP4}/01.json")
            and read(f"{env.RP4}/01.json") == read(f"{env.NP4}/01.json")), "04b no-stamp sidecar carried"


def test_04_carry_renumber_and_idempotency(env):
    """04c-04f + 04h: renumber 01->00 with provenance preserved; dst never overwritten."""
    env.m04._carry_sidecar(env.N4, env.R4, "01", "00")
    d = read(f"{env.R4}/00.json")
    s = d.get("Pipeline_Stamp", {})
    assert os.path.exists(f"{env.R4}/00.json"), "04c renamed 01->00"
    assert s.get("major") == "00", f"04d major updated, got {s.get('major')}"
    assert s.get("prev_major") == "01", f"04e prev_major kept, got {s.get('prev_major')}"
    assert (s.get("ras_major") == "00" and s.get("shifted") is True
            and s.get("fixed") == "20261031" and s.get("trigger_ms") == 87259
            and s.get("trigger_src") == "table" and s.get("tol_sec") == 60), "04f provenance preserved"
    # 04h: existing dst untouched even when src is mutated (idempotent resume)
    before = md5(f"{env.R4}/00.json")
    write(f"{env.N4}/01.json", {"SeriesDescription": "MUTATED", "Pipeline_Stamp": {"major": "99"}})
    env.m04._carry_sidecar(env.N4, env.R4, "01", "00")
    assert md5(f"{env.R4}/00.json") == before, "04h existing dst not overwritten"


def test_04_carry_00a_merge(env):
    """04g: 00a -> 00 merge with prev_major='00a'."""
    env.m04._carry_sidecar(env.N0a, env.R0a, "00a", "00")
    s = read(f"{env.R0a}/00.json").get("Pipeline_Stamp", {})
    assert (os.path.exists(f"{env.R0a}/00.json")
            and s.get("major") == "00" and s.get("prev_major") == "00a"), "04g 00a->00 merge"


def test_04_carry_missing_src(env):
    """04i: missing src -> no-op."""
    env.m04._carry_sidecar(env.N4, env.R4, "77", "76")
    assert not os.path.exists(f"{env.R4}/76.json"), "04i missing src no-op"


def test_04_carry_unreadable(env):
    """04j: unreadable sidecar -> no-op, no partial file."""
    env.m04._carry_sidecar(env.N4, env.R4, "99", "98")
    assert (not os.path.exists(f"{env.R4}/98.json")
            and not os.path.exists(f"{env.R4}/98.json.tmp")), "04j unreadable no-op"


# ---------------------------------------------------------------------------
# 04 RAS_convert end-to-end: contiguity audit + gap compaction (Option A)
# ---------------------------------------------------------------------------
def test_04_ras_gap_signature(env):
    """04k-04n: gap signature 00+02..04 -> compacted 00..03, warnings + prev_major."""
    res = env.run04(env.NG, env.RG)
    assert (res == 'completed' and env.ras_outs(env.outdir(env.NG, env.RG)) == {"00", "01", "02", "03"}), \
        f"04k gap signature compacted, res={res} got {sorted(env.ras_outs(env.outdir(env.NG, env.RG)))}"
    assert (any("01 missing (renumber signature" in m for _, m in env.r04.msgs)
            and any("Renaming 02.nii.gz → 01.nii.gz" in m for _, m in env.r04.msgs)), \
        f"04l renumber warnings logged, msgs={[m for _, m in env.r04.msgs if 'Renam' in m or 'signature' in m]}"
    s = read(f"{env.outdir(env.NG, env.RG)}/01.json").get("Pipeline_Stamp", {})
    assert s.get("major") == "01" and s.get("prev_major") == "02", f"04m compacted sidecar major/prev, got {s}"
    s0 = read(f"{env.outdir(env.NG, env.RG)}/00.json").get("Pipeline_Stamp", {})
    assert s0.get("major") == "00" and "prev_major" not in s0, f"04n anchor 00 untouched, got {s0}"


def test_04_ras_bad_gap(env):
    """04o: bad gap (00,01,03) -> loud abort, no outputs."""
    res = env.run04(env.NB, env.RB)
    assert (res is None and env.ras_outs(env.outdir(env.NB, env.RB)) == set()
            and any(lvl == "E" and "Non-contiguous numeric stems" in m for lvl, m in env.r04.msgs)), \
        f"04o bad gap aborts loudly, res={res} outs={sorted(env.ras_outs(env.outdir(env.NB, env.RB)))} errs={[m for lvl, m in env.r04.msgs if lvl == 'E']}"


def test_04_ras_contiguous(env):
    """04p: contiguous 00..03 -> identity, no renumber."""
    env.run04(env.NC, env.RC)
    assert (env.ras_outs(env.outdir(env.NC, env.RC)) == {"00", "01", "02", "03"}
            and not any("Renaming" in m for _, m in env.r04.msgs)), \
        f"04p contiguous identity, got {sorted(env.ras_outs(env.outdir(env.NC, env.RC)))}"


def test_04_ras_no_pre_scan(env):
    """04q: no pre-scan 01..04 -> legacy decrement preserved."""
    env.run04(env.ND, env.RD)
    assert (env.ras_outs(env.outdir(env.ND, env.RD)) == {"00", "01", "02", "03"}
            and any("Pre-scan 00 missing" in m for _, m in env.r04.msgs)), \
        f"04q no-pre-scan decrement kept, got {sorted(env.ras_outs(env.outdir(env.ND, env.RD)))}"


# ---------------------------------------------------------------------------
# 05 _carry_sidecars
# ---------------------------------------------------------------------------
def test_05_carry_sidecars(env):
    """05a-05d: copies missing sidecars only, content-identical, dst not clobbered."""
    n = env.m05._carry_sidecars(f"{env.N5}/S1", f"{env.C5}/S1", ["00", "01", "02"])
    assert n == 1 and os.path.exists(f"{env.C5}/S1/01.json"), "05a carries missing only"
    assert read(f"{env.C5}/S1/01.json") == read(f"{env.N5}/S1/01.json"), "05b content identical"
    assert read(f"{env.C5}/S1/00.json").get("Pipeline_Stamp", {}).get("sentinel") is True, \
        "05c existing untouched"
    assert not os.path.exists(f"{env.C5}/S1/02.json"), "05d missing src skipped"


# ---------------------------------------------------------------------------
# 06 generate_slopes: timing source selection
# ---------------------------------------------------------------------------
def test_06_sidecar_primary(env):
    """06a-06c: full sidecars + no CSV -> sidecar-primary, pre via sidecar scan_dur."""
    out = env.run06("S1_sidecar", None)
    assert (os.path.exists(f"{out}/pre.nii.gz") and os.path.exists(f"{out}/slope1.nii.gz")), \
        f"06a sidecar-only completes, msgs={env.r06.msgs[-3:]}"
    assert any("Timing source: sidecars" in m for _, m in env.r06.msgs), "06b sidecar branch logged"
    assert any("pre via ScanDur" in m for _, m in env.r06.msgs), f"06c pre via sidecar scan_dur, msgs={env.r06.msgs[-3:]}"


def test_06_sidecar_ignores_wrong_csv(env):
    """06d: full sidecars + WRONG csv -> csv never consulted, no fallback."""
    out = env.run06("S2_sidecar_csv", env.wrong_df("S2_sidecar_csv"))
    assert (os.path.exists(f"{out}/pre.nii.gz")
            and not any("CSV fallback" in m for _, m in env.r06.msgs)
            and any("Timing source: sidecars" in m for _, m in env.r06.msgs)), "06d csv ignored w/ full sidecars"


def test_06_csv_fallback_when_sidecar_missing(env):
    """06e: missing sidecar + csv -> CSV fallback used."""
    out = env.run06("S3_missing", env.good_df("S3_missing"))
    assert (os.path.exists(f"{out}/pre.nii.gz")
            and any("CSV fallback" in m for _, m in env.r06.msgs)), f"06e csv fallback used, msgs={env.r06.msgs[-3:]}"


def test_06_skip_when_no_timing_source(env):
    """06f: missing sidecar + no csv -> session skipped, no output."""
    out = env.run06("S4_missing", None)
    assert (not os.path.exists(f"{out}/pre.nii.gz")
            and any("no timing table" in m for _, m in env.r06.msgs)), f"06f no csv no sidecars -> skip, msgs={env.r06.msgs[-3:]}"