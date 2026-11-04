import os
#import pydicom as pyd
import json
import glob
import pickle
import numpy as np
import nibabel as nib
import pandas as pd
from multiprocessing import cpu_count, Lock, Event
import threading
import signal
import subprocess
import argparse
import sys
import time
from typing import Callable, List, Any
from functools import partial
# Custom imports
from toolbox import ProgressBar, get_logger, run_function, ensure_dir_writable, resolve_dir, get_log_dir, WORKER_TIMEOUT, nifti_stem, is_nifti_file, glob_nifti
from DICOM import DICOMfilter, DICOMorder

# Global variables for progress bar and lock
#Progress = None
disk_space_lock = Lock()
#progress_queue = manager.Queue()
# Deployment-isolated logs; see toolbox.get_log_dir() for resolution order.
LOGGER = get_logger('03_saveNifti')

# Define necessary directories (resolve: flag > env > container default)
parser = argparse.ArgumentParser(description='Convert DICOM files to NIfTI format')
parser.add_argument('--multi', action='store_true', help='Use multiprocessing')
parser.add_argument('--cpus', type=int, default=0,
                    help='Number of parallel workers (ProcessPoolExecutor). 0 = auto: '
                         'min(8, max(2, (cpus-1)//2)) — sized for I/O-bound dcm2niix, not CPU. '
                         'Lower it further if dcm2niix stalls over NFS.')
parser.add_argument('--dcm2niix_timeout', type=int, default=1800,
                    help='Per-conversion dcm2niix wall-clock timeout in seconds (default 1800; '
                         'also the per-item budget for the conversion phases). Sized for '
                         'share/CIFS-backed raw trees: on the 2026-10-20 malignant delivery '
                         'the 600s default produced ~50 kill-cycles on slow series. '
                         'A timed-out conversion is cleaned up and retried on resume.')
parser.add_argument('--allow-partial', action='store_true',
                    help='Exit 0 even if the end-of-run NIfTI audit finds missing/mismatched '
                         'files (default: exit 1).')
parser.add_argument('--load_dir', type=str, default=None, help='Directory to load Data_table_timing.csv from (default: $DATA_DIR or /FL_system/data/)')
parser.add_argument('--save_dir', type=str, default=None, help='Directory to save the NIfTI files (default: $NIFTI_DIR or /FL_system/data/nifti/)')
parser.add_argument('--ids_file', type=str, default=None,
                    help='CSV/txt file containing one ID per line. If provided, only process sessions whose name appears in this file.')
parser.add_argument('--stamp-required', action='store_true',
                    help='Hard-fail a conversion if its sidecar cannot be stamped '
                         '(missing sidecar, unreadable JSON, or no matching table row). '
                         'Default: warn and continue (the NIfTI itself is still valid).')
parser.add_argument('--stamp-only', action='store_true',
                    help='Backfill mode: stamp Pipeline_Stamp into every existing sidecar '
                         'under --save_dir from Data_table_timing.csv, then exit. No '
                         'dcm2niix conversions are run. Use to add the stamp to a cohort '
                         'converted before the stamp feature existed.')
args = parser.parse_args()
LOAD_DIR = resolve_dir(args.load_dir, 'DATA_DIR', '/FL_system/data/')
SAVE_DIR = resolve_dir(args.save_dir, 'NIFTI_DIR', '/FL_system/data/nifti/')

DEBUG = 0
TEST = False
N_TEST = 200
PARALLEL = args.multi
DISK_SPACE_THRESHOLD = 5 * 1024 * 1024 * 1024  # 5 GB
# Sidecar stamping state: (SessionID, major-zfilled) -> {'ScanDur', 'table_mtime'}.
# Populated by build_stamp_map() from Data_table_timing.csv before the
# conversion phase; stamp_sidecar() is the only consumer. Empty map => the
# stamp step is silently skipped (table missing).
STAMP_MAP = {}
STAMP_REQUIRED = False  # --stamp-required: an unstamped sidecar fails the item
# Per-session dcm2niix wall-clock timeout (seconds); also the per-item budget
# passed to the parallel phase as its subprocess guard (see run_with_progress).
DCM2NIIX_TIMEOUT = args.dcm2niix_timeout
# Wall-clock guard for the per-item disk-space/source NFS checks. A check that
# cannot return within this window (stale NFS handle, disk being swapped) is
# treated as "disk/source unavailable" instead of stalling the whole pool.
CHECK_TIMEOUT = float(os.environ.get('MRI_CHECK_TIMEOUT', '15'))
stop_flag = Event()
# Results salvaged from an interrupted parallel phase. The parallel phase now
# routes through toolbox.run_function, which re-raises SIGINT without draining
# done futures, so this list stays empty for now — resume re-validation (run_cmd
# existing-output check) covers completed/in-flight items instead. Kept so the
# checkpoint bookkeeping stays safe if a future phase salvages explicitly.
# See run_with_progress + the SIGINT handler.
_interrupt_salvage = []

#### Preprocessing | Step 3: Save Nifti Files ####
# This script is for generating the nifti files for the selected scans
#
# This script utilizes the dcm2niix tool to convert the dicom files to nifti files
# It requires the Data_table_timing.csv file to be present in the /data/ directory, this is produced in the previous step

def check_disk_space(directory: str) -> bool:
    """Check if there is enough disk space available."""
    statvfs = os.statvfs(directory)
    available_space = statvfs.f_frsize * statvfs.f_bavail
    if available_space < DISK_SPACE_THRESHOLD * 2:
        LOGGER.warning(f'Disk space low: {available_space / 1e9:.1f} GB available (threshold: {DISK_SPACE_THRESHOLD / 1e9:.1f} GB)')
    return available_space > DISK_SPACE_THRESHOLD

def check_source_files(source_path: str) -> bool:
    """Check if the source path file exists contains files."""
    return (len(glob.glob(f'{source_path}/*')) > 0) or (len(glob.glob(f'{source_path}/*/*')) > 0)

# Checkpoint location: the deployment log dir (same home as the run log and
# nifti_audit.json) so all deployment-specific files live together.
# Path is computed lazily (get_log_dir() may create dirs) — never at import.
PROGRESS_FILENAME = 'saveNifti_progress.pkl'

def save_progress(data, filename=PROGRESS_FILENAME):
    """Atomically save the remaining-commands checkpoint to the deployment
    log dir. Writes a temp file + os.replace so a mid-write kill can never
    leave a truncated pickle that the next run fails to load."""
    dest = f'{get_log_dir()}/{filename}'
    ensure_dir_writable(os.path.dirname(dest), context='progress file location')
    LOGGER.info(f'Saving progress to {dest}')
    tmp = f'{dest}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)

def load_progress(filename=PROGRESS_FILENAME):
    """Load the remaining-commands checkpoint from the deployment log dir."""
    dest = f'{get_log_dir()}/{filename}'
    if os.path.exists(dest):
        LOGGER.info(f'Loading progress from {dest}')
        with open(dest, 'rb') as f:
            return pickle.load(f)
    return None

def remove_progress(filename=PROGRESS_FILENAME):
    """Remove the checkpoint if present (consistent path — the old code
    checked a CWD-relative name, so a saved checkpoint could silently
    survive a clean run and change the next run's behaviour)."""
    dest = f'{get_log_dir()}/{filename}'
    if os.path.exists(dest):
        os.remove(dest)
        LOGGER.info(f'Removed progress file {dest}')



def _result(status, command, file_name, session, error=None, t0=None):
    """Structured per-item return contract for run_cmd.

    The parent never receives None from a live worker (a None result means
    the worker process died); every status is actionable:
      ok/skipped/dropped -> command is removed from the parent's `commands`
                            (done, or permanently unprocessable);
      failed/stopped     -> command stays in `commands` and is retried on
                            the next (resumed) run.
    """
    return {
        'status': status,
        'command': command,
        'file_name': file_name,
        'session': session,
        'error': error,
        'duration_s': round(time.time() - t0, 2) if t0 is not None else 0.0,
    }


def _bounded(fn, fn_args, what):
    """Run fn(*fn_args) with a wall-clock bound.

    The disk-space/source checks hit NFS metadata that can block indefinitely
    on a stale handle (e.g. the disk being swapped). A stuck call must stall
    only the worker that issued it — never the pool — so the call runs in a
    daemon thread; if it is still running after CHECK_TIMEOUT seconds it is
    reported as a failure (the thread is abandoned; it is daemon and dies
    with the process at end of run).
    """
    outcome = {}

    def _run():
        try:
            outcome['ok'] = bool(fn(*fn_args))
        except Exception as exc:
            outcome['ok'] = False
            outcome['err'] = repr(exc)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(CHECK_TIMEOUT)
    if t.is_alive():
        LOGGER.warning(f'[CHECK] {what} did not return within {CHECK_TIMEOUT:.0f}s — '
                       f'treating as unavailable (stale NFS / disk swap?)')
        return False
    if not outcome.get('ok') and outcome.get('err'):
        LOGGER.warning(f'[CHECK] {what} raised: {outcome["err"]}')
    return outcome.get('ok', False)


def _remove_completed(commands, results, phase):
    """Parent-side bookkeeping.

    Workers run in forked processes, so any `commands.remove(...)` they
    perform only touches their own copy. The parent removes commands here,
    from the structured results, so the checkpoint (and the "N remaining"
    count) reflects reality.
    """
    removed = 0
    for res in results:
        if isinstance(res, dict) and res.get('status') in ('ok', 'skipped', 'dropped'):
            cmd = res.get('command')
            if cmd is None:
                continue
            try:
                commands.remove(cmd)
                removed += 1
            except ValueError:
                pass
    LOGGER.info(f'[{phase}] {removed} of {len(results)} completed commands removed from '
                f'bookkeeping ({len(commands)} remaining)')
    return removed


def _log_phase_summary(phase, results, n_dispatched):
    """Loud per-phase outcome summary (status counts + error details)."""
    counts = {}
    errors = []
    for res in results:
        if not isinstance(res, dict):
            continue
        counts[res.get('status')] = counts.get(res.get('status'), 0) + 1
        if res.get('error'):
            errors.append(f"{res.get('file_name') or res.get('session') or '?'}: {res['error'][:300]}")
    n_lost = n_dispatched - len(results)
    summary = ', '.join(f'{k}={v}' for k, v in sorted(counts.items())) or 'none'
    LOGGER.info(f'[{phase}] summary: {summary}'
                + (f', {n_lost} item(s) lost to worker death (kept for retry)' if n_lost > 0 else ''))
    for line in errors[:25]:
        LOGGER.error(f'[{phase}] {line}')
    if len(errors) > 25:
        LOGGER.error(f'[{phase}] ... and {len(errors) - 25} more failures '
                     f'(see per-item [FAIL]/[TIMEOUT] lines above)')


def _finalize_progress(commands):
    """Checkpoint or clear the progress file after the conversion phases.

    The file lives in the deployment log dir (see save_progress/
    load_progress) — consistent with the Ctrl-C path, which resumes from
    the same location.
    """
    progress_name = PROGRESS_FILENAME
    if stop_flag.is_set():
        save_progress(list(commands), progress_name)
        LOGGER.info(f'checkpoint file saved ({len(commands)} commands remaining)')
        return
    progress_path = f'{get_log_dir()}/{progress_name}'
    if os.path.exists(progress_path):
        os.remove(progress_path)
        LOGGER.info(f'Removed {progress_path} (all conversions complete)')


def run_with_progress(target: Callable[..., Any], items: List[Any], Parallel: bool=True,
                      per_item_timeout: float = None, *_extra_args, **_extra_kwargs) -> List[Any]:
    """Run a function with a progress bar"""
    target_name = target.func.__name__ if isinstance(target, partial) else target.__name__

    # Debugging information
    LOGGER.debug(f'Running {target_name} with progress bar')
    LOGGER.debug(f'Number of items: {len(items)}')
    LOGGER.debug(f'Parallel: {Parallel}')

    results = []
    t_start = time.time()
    items_index = 0
    if Parallel:
        # I/O-bound sizing: dcm2niix is network/NFS-bound, not CPU-bound.
        # Auto default follows the toolbox P_role='io' rule:
        # min(8, max(2, (cpus-1)//2)).
        auto_cpus = max(1, (cpu_count() or 2) - 1)
        max_workers = args.cpus if args.cpus > 0 else min(8, max(2, auto_cpus // 2))
        LOGGER.info(f'Running {len(items)} tasks through ProcessPoolExecutor ({max_workers} workers; --cpus={args.cpus})')
        # Per-item timeout: run_function sizes each in-flight future against
        # toolbox.ITEM_TIMEOUT (MRI_ITEM_TIMEOUT / MRI_WORKER_TIMEOUT env vars).
        # The dcm2niix subprocess inside run_cmd already enforces DCM2NIIX_TIMEOUT
        # per call, so the phase-level budget is only a fallback net for stalls
        # outside that subprocess — keep it at the old grace value.
        if per_item_timeout is not None:
            LOGGER.info(f'Per-item timeout for this phase: {WORKER_TIMEOUT:.0f}s '
                        f'(env MRI_ITEM_TIMEOUT / MRI_WORKER_TIMEOUT; dcm2niix subprocess '
                        f'timeout {per_item_timeout:.0f}s remains the primary guard)')
        # Cross-process log routing (mp queue, per-item timeout, bounded window
        # and executor teardown) is handled by toolbox.run_function. N_WORKERS
        # pins the pool to exactly the size computed above (run_function's own
        # P_role/N_CPUS auto-sizing would multiply the worker count, changing
        # the established concurrency).
        try:
            results = run_function(LOGGER, target, items, Parallel=True, P_type='process',
                                   N_WORKERS=max_workers,
                                   *(_extra_args), **(_extra_kwargs))
            results = [r for r in results if r is not None]
        except KeyboardInterrupt:
            # run_function terminates the pool and re-raises without draining
            # done futures, so the old in-memory salvage list is no longer
            # populated here. Resume re-validation (run_cmd's existing-output
            # check + the SIGINT handler's progress bookkeeping) already covers
            # it: completed conversions are skipped on the next run, in-flight
            # partial output is redone.
            LOGGER.info('[SIGINT] Pool terminated; completed items will be re-validated on resume.')
            raise
    else:
        for items_index, item in enumerate(items):
            if stop_flag.is_set():
                LOGGER.info(f'[STOP] Stop flag set before item {items_index+1}/{len(items)} — stopping serial run')
                break
            try:
                result = target(item)
                results.append(result)
                if (items_index + 1) % 50 == 0 or items_index + 1 == len(items):
                    elapsed = time.time() - t_start
                    LOGGER.info(f'[{target_name}] Progress: {items_index+1}/{len(items)} items, {elapsed:.0f}s elapsed')
            except Exception as e:
                LOGGER.error(f'[ERROR] Sequential item {items_index} failed: {e}', exc_info=True)

    elapsed_total = time.time() - t_start
    LOGGER.info(f'[{target_name}] Completed in {elapsed_total:.0f}s. {len(results)} results collected')

    # Check if results is a list of tuples before returning zip(*results)
    if results and isinstance(results[0], tuple):
        LOGGER.info(f'[*] Unzipping tuple results for {target_name}')
        return list(zip(*results))
    LOGGER.info(f'[*] Returning {len(results)} results for {target_name}')
    return results

#def progress_updater(queue, progress_bar):
#    while not stop_flag.is_set():
##        try:
 #           item = queue.get(timeout=1)
 #           if item is None:
 #               break
 #           index, status = item
 #           progress_bar.update(index, status)
 #           queue.task_done()
 #       except:
 #           continue

def _parse_dcm2niix(command):
    """Extract (output_dir, file_name, input_file) from a dcm2niix argv list.

    Parses by flag (-o -> output dir, -f -> output name) rather than by
    positional index, so the result is independent of flag order or the number
    of flags (e.g. the '-z y' compression flag). The final element is always
    the input DICOM path per dcm2niix convention.
    """
    out_dir = None
    file_name = None
    n = len(command)
    i = 0
    while i < n - 1:
        tok = command[i]
        if tok == '-o' and i + 1 < n:
            out_dir = command[i + 1]
            i += 2
        elif tok == '-f' and i + 1 < n:
            file_name = command[i + 1]
            i += 2
        else:
            i += 1
    input_file = command[-1]
    return out_dir, file_name, input_file

def _cleanup_partial(output_dir: str, file_name: str):
    """Remove an incomplete/truncated NIfTI output so a resumed run retries
    this conversion instead of skipping it.

    Called from `run_cmd` in the dcm2niix-failure, timeout, and
    invalid-output code paths. Safe to call repeatedly: it only removes
    files belonging to the currently-failed command.
    """
    for ext in ('.nii.gz', '.nii'):
        p = f'{output_dir}{os.sep}{file_name}{ext}'
        if os.path.exists(p):
            try:
                os.remove(p)
                LOGGER.info(f'[CLEAN] Removed partial output: {p}')
            except Exception as exc:
                # Do not block the retry on a delete that fails (e.g. file
                # already gone, permissions). The next run will retry either way.
                LOGGER.warning(f'[CLEAN] Could not remove partial output {p}: {exc!r}')


def _validate_nifti(path: str, file_name: str) -> bool:
    """Open a freshly-written NIfTI and confirm it is complete and readable.

    Guards against the failure modes that slip past dcm2niix's exit code:
      - zero-byte output
      - truncated gzip (dcm2niix wrote but the process was killed mid-write)
      - degenerate/near-empty volumes (max dimension < 4 voxels)
    Returns True if the file passed all checks. False otherwise (and the
    caller is expected to invoke `_cleanup_partial`).
    """
    base = os.path.basename(path)
    try:
        if not os.path.exists(path):
            LOGGER.error(f'[INVALID] {file_name}: {base} not found')
            return False
        if os.path.getsize(path) == 0:
            LOGGER.error(f'[INVALID] {file_name}: {base} is zero-byte')
            return False
        img = nib.load(path)
        if max(img.shape) < 4:
            LOGGER.error(f'[INVALID] {file_name}: {base} degenerate shape {img.shape} (max dim < 4)')
            return False
        # Force a pixel read. This catches a truncated gzip where the gzip
        # header is present but the compressed stream ends mid-write.
        img.get_fdata()
        return True
    except Exception as exc:
        LOGGER.error(f'[INVALID] {file_name}: {base} unreadable: {exc!r}')
        return False

def run_cmd(command, commands):
    t0 = time.time()
    output_dir, file_name, input_file = _parse_dcm2niix(command)
    if output_dir is None or file_name is None:
        LOGGER.error(f'[SKIP] Cannot parse dcm2niix command (missing -o or -f): {command}')
        return _result('dropped', command, None, None,
                       error='unparseable dcm2niix command', t0=t0)
    SessionID = output_dir.split(os.sep)[-1]
    input_dir = '/'.join(input_file.split('/')[:-1])
    # output will be a .nii.gz now; only reference the stem in the log
    LOGGER.info(f'[START] {file_name} | input: {input_file} | output: {output_dir}{os.sep}{file_name}.nii.gz')

    # accept either existing format (backcompat with older runs). Before
    # treating it as "done", validate the bytes — a pre-existing file may
    # be a leftover corrupt volume from an interrupted prior run.
    existing = None
    for ext in ('.nii.gz', '.nii'):
        candidate = f'{output_dir}{os.sep}{file_name}{ext}'
        if os.path.exists(candidate):
            existing = candidate
            break
    if existing is not None:
        if _validate_nifti(existing, file_name):
            # File is done — but a prior (pre-stamp) run may have left its
            # sidecar without Pipeline_Stamp. Backfill it now; a failed
            # stamp on an existing file is warn-only unless --stamp-required
            # (the backfill script re-covers whole dirs either way).
            if STAMP_MAP:
                if not stamp_sidecar(output_dir, file_name, STAMP_MAP):
                    if STAMP_REQUIRED:
                        LOGGER.error(f'[STAMP] {file_name}: sidecar not stamped and '
                                     f'--stamp-required set; failing item')
                        return _result('failed', command, file_name, SessionID,
                                       error='sidecar not stamped (--stamp-required)', t0=t0)
                    LOGGER.warning(f'[STAMP] {file_name}: sidecar not stamped '
                                   f'(pre-existing file); run the backfill to cover it')
            LOGGER.info(f'[SKIP] Nifti file already exists and is valid: {file_name}')
            return _result('skipped', command, file_name, SessionID, t0=t0)
        else:
            LOGGER.warning(f'[OVERWRITE] {file_name}: existing file failed validation; '
                           f'will re-run dcm2niix to replace it.')
            _cleanup_partial(output_dir, file_name)

    if stop_flag.is_set():
        LOGGER.info(f'[ABORT] Stop flag set before starting {file_name}')
        return _result('stopped', command, file_name, SessionID, t0=t0)

    # Circuit breaker for the (swappable) disk: verify target free space and
    # source presence immediately before the write. The checks are read-only
    # NFS calls and run OUTSIDE the lock (each bounded by CHECK_TIMEOUT), so
    # a stale handle stalls only this worker. The lock serializes only the
    # I/O-free abort decision below.
    disk_ok = _bounded(check_disk_space, (SAVE_DIR,), f'disk space check for {SAVE_DIR}')
    src_ok = disk_ok and _bounded(check_source_files, (input_dir,), f'source file check for {input_dir}')
    if not disk_ok or not src_ok:
        with disk_space_lock:
            if not stop_flag.is_set():
                LOGGER.warning(f'[ABORT] Disk/source unavailable before {file_name} — setting stop flag')
                stop_flag.set()
        return _result('stopped', command, file_name, SessionID,
                       error='disk space or source files unavailable', t0=t0)

    if not os.path.isdir(f'{SAVE_DIR}{SessionID}'):
        ensure_dir_writable(f'{SAVE_DIR}{SessionID}', context=f'save dir for session {SessionID}')
        if DEBUG > 0:
            LOGGER.debug(f'Created directory for {SessionID}')

    # Re-check the stop flag after the (possibly slow) pre-flight checks so a
    # stop raised by another worker during those checks cannot race a write.
    if stop_flag.is_set():
        LOGGER.info(f'[ABORT] Stop flag set after pre-flight checks for {file_name}')
        return _result('stopped', command, file_name, SessionID, t0=t0)
    LOGGER.info(f'[RUN] Executing dcm2niix for {file_name}')
    run_t0 = time.time()
    timed_out = False
    out, err = '', ''
    try:
        # start_new_session: dcm2niix leads its own process group so a
        # timeout (or a pool terminate) kills it together with any children
        # it spawns — no orphaned writers left on the (swapped) disk.
        proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        try:
            out, err = proc.communicate(timeout=DCM2NIIX_TIMEOUT)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
            out, err = proc.communicate()
    except FileNotFoundError as e:
        LOGGER.error(f'[FAIL] {file_name}: dcm2niix executable not found: {e!r}')
        return _result('failed', command, file_name, SessionID,
                       error=f'dcm2niix executable not found: {e!r}', t0=t0)

    if timed_out:
        elapsed = time.time() - run_t0
        partial_out = (err or '').strip()[-500:]
        _cleanup_partial(output_dir, file_name)
        LOGGER.error(f'[TIMEOUT] {file_name} exceeded {DCM2NIIX_TIMEOUT}s after {elapsed:.0f}s. '
                     f'Command: {" ".join(command)}. '
                     f'dcm2niix reported so far: {partial_out if partial_out else "no output captured"}')
        return _result('failed', command, file_name, SessionID,
                       error=f'dcm2niix timeout after {DCM2NIIX_TIMEOUT}s', t0=t0)

    elapsed = time.time() - run_t0
    out_path = f'{output_dir}{os.sep}{file_name}.nii.gz'
    ok_files = sorted(
        f for f in os.listdir(output_dir)
        if (f.startswith(file_name + '.') or f.startswith(file_name + '_') or f == file_name)
        and (f.endswith('.nii') or f.endswith('.nii.gz'))
    ) if os.path.isdir(output_dir) else []
    if proc.returncode != 0 or (not os.path.exists(out_path) and not ok_files):
        reason = (err or out or '').strip()[-500:]
        listing = f'existing nifti-like files in {output_dir}: {ok_files}'
        LOGGER.error(f'[FAIL] {file_name}: dcm2niix returned rc={proc.returncode}, '
                     f'expected {out_path} present={os.path.exists(out_path)}. '
                     f'{listing}. dcm2niix reported: {reason if reason else "no output captured"}')
        _cleanup_partial(output_dir, file_name)
        return _result('failed', command, file_name, SessionID,
                       error=f'dcm2niix rc={proc.returncode}: {reason[:300] if reason else "no output"}', t0=t0)
    if not os.path.exists(out_path):
        LOGGER.info(f'[DONE-SUFFIX] {file_name}: dcm2niix wrote {ok_files} instead of the exact '
                    f'{out_path} (name suffix). Continuing.')
    # Pick which file actually exists (exact-name preferred; else the
    # suffix variant dcm2niix may have written) and validate it.
    validate_path = out_path if os.path.exists(out_path) else (f'{output_dir}/{ok_files[0]}' if ok_files else out_path)
    if not _validate_nifti(validate_path, file_name):
        LOGGER.warning(f'[RETRY] {file_name}: output failed validation; it will remain in '
                       f'`commands` and be retried on resume.')
        _cleanup_partial(output_dir, file_name)
        return _result('failed', command, file_name, SessionID,
                       error='output failed validation', t0=t0)
    # Stamp the sidecar with the table-derived ScanDur (timing provenance that
    # travels with the scan; downstream 06 can read it instead of trusting a
    # separately-stored CSV row). Warn-only unless --stamp-required.
    if STAMP_MAP:
        if not stamp_sidecar(output_dir, file_name, STAMP_MAP):
            if STAMP_REQUIRED:
                LOGGER.error(f'[STAMP] {file_name}: sidecar not stamped and '
                             f'--stamp-required set; failing item')
                return _result('failed', command, file_name, SessionID,
                               error='sidecar not stamped (--stamp-required)', t0=t0)
            LOGGER.warning(f'[STAMP] {file_name}: sidecar not stamped (missing/unreadable '
                           f'JSON or no table row); NIfTI still valid')
    LOGGER.info(f'[DONE] {file_name} completed in {elapsed:.1f}s')
    return _result('ok', command, file_name, SessionID, t0=t0)
    
def makeNifti(Data_subset):
    # Convert all dicom files to nifti files
    Data_subset = Data_subset.reset_index(drop=True)
    SessionID = np.unique(Data_subset['SessionID'])[0]
    
    #if not os.path.isdir(f'{SAVE_DIR}{SessionID}'):
    #    os.mkdir(f'{SAVE_DIR}{SessionID}')
    #    if DEBUG > 0:
    #        LOGGER.debug(f'Created directory for {SessionID}')
    #else:
        #LOGGER.debug(f'Found existing directory for {SessionID}')

    Descriptor = [f'{int(M):02}' for M in Data_subset['Major']]
    LoadPATH = Data_subset['PATH']

    # Dedup guard (ISSUE-001): a fan-out in an upstream stage can list the same
    # file under multiple Majors. Converting the identical file N times wastes
    # runs and pollutes the output dir — collapse to one row per PATH and warn.
    dup_mask = Data_subset.duplicated(subset=['PATH'], keep='first')
    if dup_mask.any():
        LOGGER.warning(
            f'[DEDUP] Dropping {int(dup_mask.sum())} duplicate PATH rows for '
            f'{SessionID} (same file listed for multiple Majors)')
        Data_subset = Data_subset[~dup_mask].reset_index(drop=True)

    commands = []
    for i in range(len(Data_subset)):
        commands.append(['dcm2niix', '-z', 'y', '-o', f'{SAVE_DIR}{SessionID}', '-f', Descriptor[i], LoadPATH[i]])
    return commands

def split_table(ID):
    return Data_table[Data_table['SessionID'] == ID].reset_index(drop=True)

def build_stamp_map(csv_path: str):
    """Populate STAMP_MAP from Data_table_timing.csv.

    Key: (SessionID, Major-as-zfilled-string e.g. '01'). Value: {'ScanDur',
    'TriTime', 'table_mtime'} — table_mtime is the file mtime of the timing
    table, so a downstream 06 can flag sidecars stamped against a superseded
    table.
    Returns the number of rows indexed; 0 when the table is missing (the
    stamp step then becomes a silent no-op).
    """
    global STAMP_MAP
    if not os.path.exists(csv_path):
        LOGGER.warning(f'[STAMP] Timing table {csv_path} not found; sidecar stamping disabled')
        return 0
    try:
        df = pd.read_csv(csv_path, usecols=['SessionID', 'Major', 'ScanDur', 'TriTime'], dtype=str)
    except Exception as exc:
        LOGGER.warning(f'[STAMP] Could not read timing table {csv_path} ({exc!r}); stamping disabled')
        return 0
    mt = int(os.path.getmtime(csv_path))
    n = 0
    for _, r in df.iterrows():
        sid = r['SessionID']
        mraw = r['Major']
        if pd.isna(sid) or pd.isna(mraw):
            continue
        try:
            major = f'{int(float(str(mraw).strip())):02d}'
        except (ValueError, TypeError):
            continue
        STAMP_MAP[(str(sid), major)] = {
            'ScanDur': None if pd.isna(r['ScanDur']) else r['ScanDur'],
            'TriTime': None if pd.isna(r['TriTime']) else r['TriTime'],
            'table_mtime': mt,
        }
        n += 1
    return n

def _stamp_scan_dur(value):
    """Coerce a ScanDur (Siemens 0019,105A, microseconds) cell to a plain int.

    Returns None for unusable values (NaN, bytes blobs, non-numeric) so the
    caller can fall back to 'Unknown' handling in step 06 instead of
    stamping a bad number.
    """
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode('ascii')
        except UnicodeDecodeError:
            return None
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None


def _stamp_tri(value):
    """Coerce a TriTime cell (raw trigger delay, ms; 0 is VALID) to a number.

    Mirrors _stamp_scan_dur but keeps the value's natural type (int for
    integral cells) and also accepts the sidecar's own TriggerDelayTime
    (dcm2niix 0040,201B, ms) as input. Returns None for unusable values
    (NaN, 'Unknown', non-numeric) so the caller stamps trigger_ms=null
    instead of a bad number.
    """
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode('ascii')
        except UnicodeDecodeError:
            return None
    try:
        f = float(str(value).strip())
    except (ValueError, TypeError):
        return None
    return int(f) if f == int(f) else f


def stamp_sidecar(output_dir: str, file_name: str, STAMP_MAP: dict) -> bool:
    """Write the Pipeline_Stamp block into a converted file's dcm2niix JSON
    sidecar (timing provenance that travels with the scan).

    Adds/updates the namespaced `Pipeline_Stamp` sub-object only — the
    original dcm2niix keys AND any extra stamp fields from backfill/fix
    passes (shifted, prev_major, fixed, ...) are preserved: an existing
    block is MERGED, never replaced. The full stamp (stamp_v=3) carries
    major, scan_dur_us, table_mtime, trigger_ms, trigger_src. A
    shift-corrected block (prev_major present) is never re-derived from
    the on-disk stem. `file_name` is the stem passed to
    dcm2niix `-f` (e.g. '01' for a fresh 03 output, '01_RAS' if this helper
    is reused downstream later); the sidecar must sit next to the NIfTI as
    `<stem>.json`. Returns True when a stamp was written or was already
    present and current; False when no usable sidecar/table data exists
    (callers that hard-fail on this get a retriable conversion result).

    The write is atomic (temp file + replace) so an interrupted run never
    leaves a truncated sidecar behind.
    """
    stem = _stemish(file_name)
    session = os.path.basename(output_dir.rstrip('/'))
    # Major comes from the stem's leading digits: '01' -> 01; a suffixed
    # variant like '01_RAS' (if this helper is reused on 04/05 outputs)
    # also resolves to 01. Purely non-numeric stems get no row.
    major = None
    if stem.isdigit():
        major = stem
    elif '_' in stem and stem.split('_', 1)[0].isdigit():
        major = stem.split('_', 1)[0]
    row = STAMP_MAP.get((session, major))
    sidecar = f'{output_dir}/{stem}.json'
    if row is None or not os.path.exists(sidecar):
        return False
    try:
        with open(sidecar, 'r') as fh:
            meta = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        LOGGER.warning(f'[STAMP] {session}/{stem}.json unreadable ({exc!r}); '
                       f'will retry on resume')
        return False
    cur = meta.get('Pipeline_Stamp')
    # Trigger provenance: identity-row TriTime first (0 is a VALID value —
    # the trigger-reference frame), then the sidecar's own TriggerDelayTime
    # (dcm2niix 0040,201B, ms); a row with no trigger at all (pres are
    # 'Unknown' by design) stamps trigger_ms=null with trigger_src='table'.
    tri = _stamp_tri(row.get('TriTime'))
    if tri is not None:
        trigger_ms, trigger_src = tri, 'table'
    else:
        tdt = _stamp_tri(meta.get('TriggerDelayTime'))
        trigger_ms, trigger_src = (tdt, 'sidecar') if tdt is not None else (None, 'table')
    stamp = {
        'major': major,
        'scan_dur_us': _stamp_scan_dur(row.get('ScanDur')),
        'table_mtime': row.get('table_mtime'),
        # scan_dur_us = raw Siemens private tag 0019,105A in MICROSECONDS
        # (99.8% of cohort values fall in 5e6..6e8 us; 06 applies *1e-6).
        # null = cell was unusable; 06 falls back to the AcqTime delta.
        # trigger_ms = raw trigger delay in ms; 06's TT clock divides by 1000.
        # trigger_src: 'table' = identity row (TriTime; null = row checked,
        # no trigger), 'sidecar' = the file's own dcm2niix TriggerDelayTime.
        'trigger_ms': trigger_ms,
        'trigger_src': trigger_src,
        'stamp_v': 3,
    }
    # Up-to-date check over the fields 03 owns. Backfilled / shift-corrected
    # sidecars carry extra keys (shifted, prev_major, fixed, ...) which must
    # be preserved, so compare owned keys only and MERGE (never replace) the
    # existing block on write.
    owned = ('major', 'scan_dur_us', 'table_mtime', 'trigger_ms', 'trigger_src', 'stamp_v')
    if isinstance(cur, dict):
        if all(k in cur for k in owned) and all(cur[k] == stamp[k] for k in owned):
            return True
        if cur.get('prev_major') is not None:
            # Shift-corrected by sidecar_shift_fix.py: major/scan_dur_us/
            # table_mtime were already reconciled to the canonical table row
            # and must NOT be re-derived from the (shifted) on-disk stem.
            # Only bump stamp_v; never touch the corrected fields.
            if 'trigger_ms' in cur and 'trigger_src' in cur:
                if cur.get('stamp_v') != 3:
                    merged = dict(cur)
                    merged['stamp_v'] = 3
                    meta['Pipeline_Stamp'] = merged
                    return _write_sidecar(meta, sidecar, session, stem)
                return True
            LOGGER.warning(f'[STAMP] {session}/{stem} shift-corrected but missing '
                           f'trigger fields; leaving as-is (run the trigger backfill)')
            return True
    merged = dict(cur) if isinstance(cur, dict) else {}
    merged.update(stamp)
    meta['Pipeline_Stamp'] = merged
    return _write_sidecar(meta, sidecar, session, stem)


def _write_sidecar(meta: dict, sidecar: str, session: str, stem: str) -> bool:
    """Atomic Pipeline_Stamp write (temp file + replace); warn on failure so
    the caller retries on resume."""
    tmp = f'{sidecar}.stamp-tmp'
    try:
        with open(tmp, 'w') as fh:
            json.dump(meta, fh, indent=2)
        os.replace(tmp, sidecar)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        LOGGER.warning(f'[STAMP] {session}/{stem}.json write failed ({exc!r}); '
                       f'will retry on resume')
        return False
    LOGGER.debug(f'[STAMP] {session}/{stem} sidecar stamped')
    return True


def _stemish(name: str) -> str:
    n = name
    for s in ('.nii.gz', '.nii', '.json'):
        if n.endswith(s):
            n = n[:-len(s)]
            break
    return n

def _stamp_only():
    """Backfill mode: stamp every existing dcm2niix sidecar under SAVE_DIR
    from Data_table_timing.csv, then exit. No dcm2niix is run.

    Walks SAVE_DIR/<SessionID>/<stem>.json; any sidecar whose (session,
    major) has a table row gets Pipeline_Stamp written (or re-verified,
    which is a no-op when already current). Sidecars without a table row
    (raw/temp files, foreign leftovers) are reported, not modified.
    Exit 1 when --stamp-required and any row-matched sidecar failed.
    """
    LOGGER.info(f'[{time.strftime("%H:%M:%S")}] STAMP-ONLY mode: backfilling {SAVE_DIR}')
    n_rows = build_stamp_map(f'{LOAD_DIR}Data_table_timing.csv')
    if n_rows == 0:
        LOGGER.error('[STAMP-ONLY] No timing table rows available; nothing to do')
        sys.exit(1)
    LOGGER.info(f'[STAMP-ONLY] Loaded {n_rows} table rows')
    if not os.path.isdir(SAVE_DIR):
        LOGGER.error(f'[STAMP-ONLY] SAVE_DIR {SAVE_DIR} does not exist')
        sys.exit(1)
    stamped = updated = missing_row = failed = no_nifti = 0
    for sid in sorted(os.listdir(SAVE_DIR)):
        sdir = os.path.join(SAVE_DIR, sid)
        if not os.path.isdir(sdir):
            continue
        for fname in sorted(os.listdir(sdir)):
            if not fname.endswith('.json') or fname.endswith('.stamp-tmp'):
                continue
            stem = fname[:-len('.json')]
            # Only stamp sidecars that own an NIfTI (skip stray JSONs)
            has_nifti = any(os.path.exists(os.path.join(sdir, stem + e))
                            for e in ('.nii', '.nii.gz'))
            if not has_nifti:
                no_nifti += 1
                continue
            # Derive major from the stem ('01' or '01_RAS' -> '01')
            if stem.isdigit():
                major = stem
            elif '_' in stem and stem.split('_', 1)[0].isdigit():
                major = stem.split('_', 1)[0]
            else:
                missing_row += 1
                continue
            if (sid, major) not in STAMP_MAP:
                missing_row += 1
                continue
            try:
                with open(os.path.join(sdir, fname)) as fh:
                    was_stamped = 'Pipeline_Stamp' in json.load(fh)
            except (json.JSONDecodeError, OSError):
                was_stamped = False
            if not stamp_sidecar(sdir, fname, STAMP_MAP):
                failed += 1
                LOGGER.warning(f'[STAMP-ONLY] {sid}/{fname}: stamp FAILED')
            else:
                if was_stamped:
                    stamped += 1
                else:
                    updated += 1
    LOGGER.info(f'[STAMP-ONLY] done: {updated} newly stamped, {stamped} already current, '
                f'{failed} failed, {missing_row} skipped (no table row), {no_nifti} skipped (no NIfTI)')
    stop_flag.set()
    if failed and args.stamp_required:
        LOGGER.error(f'[STAMP-ONLY] {failed} sidecar(s) failed with --stamp-required; exiting non-zero')
        sys.exit(1)

def audit_nifti_directory():
    """Audit the NIfTI directory against Data_table_timing.csv (post-conversion).

    Per session: expected files derive from the table's Major column
    ('{Major:02}.nii' or .nii.gz), compared with what is actually on disk. Catches (a)
    rows with no file (conversion failed / timed out but step 03 moved on),
    (b) files with no row (leftovers from a previous run — 'unrequested
    data' that a later alignment would be tempted to pair), (c) duplicate
    Majors in the table (dual-pre collisions: two rows, one filename), and
    (d) ghost sessions — table rows with no directory at all (dcm2niix failed
    before output was created), reported as all-expected-files-missing.

    Pure audit: logs per-finding at ERROR/WARNING and writes
    <deployment log dir>/nifti_audit.json. Never aborts the run — the origin
    of each mismatch is already reported where it happened (step 02 ordering,
    per-command run_cmd failures above), and step 06 decides what to trust.

    Returns True on exact parity (no missing, extra, duplicate-Major, or
    ghost-session findings), False if mismatches were found, and None if the
    audit could not be run (timing table missing).
    """
    timing_csv = f'{LOAD_DIR}Data_table_timing.csv'
    if not os.path.exists(timing_csv):
        LOGGER.error(f'[AUDIT] Timing table {timing_csv} not found, skipping NIfTI audit')
        return None

    from toolbox import get_log_dir
    table = pd.read_csv(timing_csv, low_memory=False)
    table['SessionID'] = table['SessionID'].astype(str)
    expected_by_session = {}
    for sid, grp in table.groupby('SessionID'):
        majors = [int(m) for m in grp['Major']]
        expected_by_session[str(sid)] = majors

    disk_sessions = set(
        d for d in os.listdir(SAVE_DIR) if os.path.isdir(os.path.join(SAVE_DIR, d)))
    all_sessions = sorted(set(expected_by_session) | disk_sessions)
    audit, n_missing_rows, n_extra_files, n_dup, n_ghost_sessions = 0, 0, 0, 0, 0

    for sid in all_sessions:
        if sid in expected_by_session and sid not in disk_sessions:
            majors = expected_by_session[sid]
            LOGGER.error(f'[AUDIT] {sid}: present in timing table but has NO directory in nifti dir '
                         f'({len(majors)} expected files — conversion failed before output was created)')
            audit += 1
            n_ghost_sessions += 1
            n_missing_rows += len(majors)
            continue

        sdir = os.path.join(SAVE_DIR, sid)
        if sid not in expected_by_session:
            LOGGER.error(f'[AUDIT] Session {sid} exists in nifti dir but has NO timing-table rows '
                         f'({len(os.listdir(sdir))} files on disk — unrequested data)')
            audit += 1
            continue

        majors = expected_by_session[sid]
        exp_names = sorted({f'{m:02d}' for m in majors})
        on_disk = set(_stemish(f) for f in os.listdir(sdir)
                      if is_nifti_file(f) and not (f.endswith('_RAS.nii') or f.endswith('_RAS.nii.gz')))

        missing = [f for f in exp_names if f not in on_disk]
        extra = sorted(f for f in on_disk if f not in set(exp_names))
        mc = {f'{m:02d}': int(c) for m, c in pd.Series(majors).value_counts().items() if c > 1}

        ok = not (missing or extra or mc)
        audit += 0 if ok else 1
        n_missing_rows += len(missing)
        n_extra_files += len(extra)
        n_dup += sum(mc.values()) - len(mc)

        for f in missing:
            LOGGER.error(f'[AUDIT] {sid}: expected {f} (from table Major column) is MISSING on disk '
                         f'— conversion for this scan failed or was skipped; step 06 cannot pair this row')
        if extra:
            LOGGER.warning(f'[AUDIT] {sid}: {len(extra)} file(s) on disk with no table row '
                           f'(leftover/unrequested): {extra}')
        if mc:
            LOGGER.error(f'[AUDIT] {sid}: duplicate Major values in table {mc} — filename collision, '
                         f'one conversion overwrote another')

    clean = (audit == 0 and n_ghost_sessions == 0
             and not (n_missing_rows or n_extra_files or n_dup))
    if clean:
        LOGGER.info('[AUDIT] NIfTI directory matches timing table for all sessions')

    try:
        log_dir = get_log_dir()
        os.makedirs(log_dir, exist_ok=True)
        out_json = os.path.join(log_dir, 'nifti_audit.json')
        import json
        with open(out_json, 'w') as fh:
            json.dump({
                'timing_table': timing_csv,
                'nifti_dir': SAVE_DIR,
                'sessions_on_disk': len(disk_sessions),
                'clean': clean,
                'missing_files': n_missing_rows,
                'extra_files': n_extra_files,
                'duplicate_major_rows': n_dup,
                'ghost_sessions': n_ghost_sessions,
            }, fh, indent=2)
        LOGGER.info(f'[AUDIT] Wrote {out_json} '
                    f'(clean={clean}, '
                    f'missing={n_missing_rows}, extra={n_extra_files}, '
                    f'dup_majors={n_dup}, ghost_sessions={n_ghost_sessions})')
    except Exception as e:
        LOGGER.warning(f'[AUDIT] Could not write audit json: {e}')

    return clean

def handle_keyboard_interrupt(signum, frame):
    LOGGER.info('[SIGINT] Keyboard interrupt received. In-flight sessions will be abandoned '
                '(their partial output is validated/overwritten on resume); queued ones cancelled...')
    raise KeyboardInterrupt('Interrupted')

if __name__ == '__main__':
    signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    LOGGER.info('Starting saveNifti: Step 03')
    LOGGER.info(f'LOAD_DIR: {LOAD_DIR}')
    LOGGER.info(f'SAVE_DIR: {SAVE_DIR}')
    LOGGER.info(f'PARALLEL: {PARALLEL}')
    if TEST:
        LOGGER.info(f'Running in test mode: {TEST}')
        LOGGER.info(f'Number of test sessions: {N_TEST}')

    # Sidecar stamping: build the (SessionID, Major) -> ScanDur map from the
    # timing table. Empty map = table missing -> stamping is a no-op and the
    # run proceeds exactly as before (backwards compatible with pre-table dirs).
    STAMP_REQUIRED = bool(args.stamp_required)
    n_stamp_rows = build_stamp_map(f'{LOAD_DIR}Data_table_timing.csv')
    if n_stamp_rows:
        LOGGER.info(f'[STAMP] Sidecar stamping enabled for {n_stamp_rows} table rows '
                    f'({"required" if STAMP_REQUIRED else "warn-only"})')
    else:
        LOGGER.info('[STAMP] Sidecar stamping disabled (no timing table rows)')

    if args.stamp_only:
        _stamp_only()
        sys.exit(0)

    #if os.path.exists(SAVE_DIR):
    #    if len(os.listdir(SAVE_DIR)) > 0:
    #        LOGGER.error('Nifti directory already exists')
    #        LOGGER.error('To reprocess data, please remove nifti directory from /FL_system/data/ or remove its contents')
    #        exit()
    #    else:
    #        LOGGER.warning('Nifti directory already exists, but is empty')
    #else:
    #    os.mkdir(SAVE_DIR)
        # Load progress if available
    LOGGER.info(f'Checkpoint file: {get_log_dir()}/{PROGRESS_FILENAME}')
    progress = load_progress()
    if progress:
        LOGGER.info(f'Progress file found. {len(progress)} items remaining')
        commands = list(progress)
    else:
        LOGGER.info('No progress file found. Starting from scratch')
        if not os.path.exists(SAVE_DIR):
            ensure_dir_writable(SAVE_DIR, context='saveNifti output dir')

        # Load the timing information
        Data_table = pd.read_csv(f'{LOAD_DIR}Data_table_timing.csv')
        SessionIDs = Data_table['SessionID']
        Iden_uniq = np.unique(SessionIDs)
        # Load IDs to filter by (if --ids_file provided)
        if args.ids_file is not None:
            with open(args.ids_file, 'r') as f:
                ids_to_process = set(line.strip() for line in f if line.strip())
            LOGGER.info(f'Loaded {len(ids_to_process)} IDs from {args.ids_file}')
            Iden_uniq = [s for s in Iden_uniq if s in ids_to_process]
            LOGGER.info(f'Filtered to {len(Iden_uniq)} sessions matching IDs')
            if len(Iden_uniq) == 0:
                LOGGER.warning('[IDS] No sessions from --ids_file found in Data_table_timing.csv — nothing to do')
        # In testing mode, only process the first N_TEST sessions
        if TEST:
            Iden_uniq = Iden_uniq[:N_TEST]
        

        # Splitting the datatable into subsets
        LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Step: splitting table for {len(Iden_uniq)} sessions')
        Data_subsets = run_with_progress(split_table, Iden_uniq, Parallel=PARALLEL)
        # Building the commands for conversion
        LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Step: building dcm2niix commands')
        commands = run_with_progress(makeNifti, Data_subsets, Parallel=PARALLEL)
        LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Step: flattening commands list')
        flat_commands = [item for sublist in commands for item in sublist]
        LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Created {len(flat_commands)} commands, converting to list...')
        commands = list(flat_commands)
        LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Number of commands: {len(commands)}')
    LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Step: separating priority (raw) from redirected commands')
    raw_cmds = [item for item in commands if 'raw' in item[-1]]
    LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Found {len(raw_cmds)} priority commands')
    commands_priority = list(raw_cmds)
    redirected_cmds = [item for item in commands if 'raw' not in item[-1]]
    LOGGER.info(f'[{time.strftime("%H:%M:%S")}] Found {len(redirected_cmds)} redirected commands')
    commands_redirected = list(redirected_cmds)
    # `commands` is the live remaining list (run_cmd's structured results are
    # pruned by _remove_completed as they land), so checkpointing it captures
    # exactly the unfinished work. On resume, run_cmd's existing-output skip
    # check makes re-running an in-flight conversion harmless (partial
    # dcm2niix output is redone).
    def _convert():
        if len(commands_priority) > 0:
            LOGGER.debug(f'Number of priority commands: {len(commands_priority)}')
            results_p = run_with_progress(partial(run_cmd, commands=commands), commands_priority,
                                          Parallel=PARALLEL, per_item_timeout=DCM2NIIX_TIMEOUT)
            _remove_completed(commands, results_p, 'priority')
            _log_phase_summary('priority', results_p, len(commands_priority))
            if not stop_flag.is_set():
                LOGGER.info('Priority commands complete without stop flag')
                LOGGER.info('Running non-priority from temporary files')
                if len(commands_redirected) > 0:
                    LOGGER.debug(f'Number of redirected commands: {len(commands_redirected)}')
                    results_r = run_with_progress(partial(run_cmd, commands=commands), commands_redirected,
                                                  Parallel=PARALLEL, per_item_timeout=DCM2NIIX_TIMEOUT)
                    _remove_completed(commands, results_r, 'redirected')
                    _log_phase_summary('redirected', results_r, len(commands_redirected))
                    if not stop_flag.is_set():
                        LOGGER.info('Nifti conversion complete without stop flag')
                        remove_progress()
                        LOGGER.info('progress file removed (all conversions complete)')
                    else:
                        LOGGER.info('Nifti conversion complete with stop flag')
                        _finalize_progress(commands)
                        LOGGER.info('checkpoint file saved')
            else:
                LOGGER.info('Nifti conversion complete with stop flag')
                _finalize_progress(commands)
                LOGGER.info('checkpoint file saved')
        elif len(commands_redirected) > 0:
            LOGGER.debug(f'Number of redirected commands: {len(commands_redirected)}')
            results_r = run_with_progress(partial(run_cmd, commands=commands), commands_redirected,
                                          Parallel=PARALLEL, per_item_timeout=DCM2NIIX_TIMEOUT)
            _remove_completed(commands, results_r, 'redirected')
            _log_phase_summary('redirected', results_r, len(commands_redirected))
            if not stop_flag.is_set():
                LOGGER.info('Nifti conversion complete without stop flag')
                remove_progress()
                LOGGER.info('progress file removed (all conversions complete)')
            else:
                LOGGER.info('Nifti conversion complete with stop flag')
                _finalize_progress(commands)
                LOGGER.info('checkpoint file saved')

    try:
        _convert()
    except KeyboardInterrupt:
        # Ctrl-C: persist the remaining-commands checkpoint before dying so
        # the next run resumes from here instead of rebuilding the table and
        # re-scanning every produced file. (The stop-flag branch above already
        # checkpoints; this covers the interrupt path, which previously
        # exited the script before save_progress() could run.)
        # Prune the salvage from the in-flight phase first: without this the
        # checkpoint saves the unpruned phase list and the next run re-scans
        # (and re-validates) every item that already completed before the
        # interrupt.
        if _interrupt_salvage:
            _remove_completed(commands, _interrupt_salvage, 'SIGINT-salvage')
            _interrupt_salvage.clear()
        LOGGER.warning(f'[SIGINT] Saving checkpoint with {len(commands)} remaining commands before exit')
        try:
            save_progress(list(commands))
            LOGGER.info('checkpoint file saved')
        except Exception as e:
            LOGGER.error(f'[SIGINT] Failed to save checkpoint: {e!r} - next run will restart from scratch')
        raise

    # Post-conversion audit: compare what step 02 said we needed (Major column)
    # with what dcm2niix actually produced. Surfaces missed conversions,
    # leftover 'unrequested' files, and duplicate-Major collisions that a later
    # positional alignment would otherwise silently mis-pair. Pure audit — logs,
    # writes <LOG_DIR>/nifti_audit.json, never aborts (step 06 decides trust).
    # `clean` is True/False when the audit ran, None when it could not run
    # (timing table missing); only a real mismatch exits non-zero.
    audit_clean = audit_nifti_directory()

    stop_flag.set()
    if audit_clean is False and not args.allow_partial:
        LOGGER.error('[AUDIT] NIfTI audit reported missing/mismatched files — exiting non-zero '
                     '(use --allow-partial to exit 0 despite this)')
        sys.exit(1)

