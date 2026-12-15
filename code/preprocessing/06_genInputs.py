import os
import sys
import logging
import time
import random
import json
import argparse
import gc
import pydicom as pyd
import glob
import numpy as np
import pandas as pd
import nibabel as nib
from typing import Callable, List, Any
from multiprocessing import Queue, cpu_count
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
import subprocess
import threading
import queue
import shutil
from toolbox import _drain_mp_log_to_parent, _init_child_logger, _shutdown_bounded, _run_windowed, ProgressBar, get_log_dir, get_logger, resolve_dir, _terminate_executors, WORKER_TIMEOUT, nifti_stem, is_nifti_file, glob_nifti


def _clean_timing(value):
    """Coerce a timing cell (TriTime/AcqTime/ScanDur) to a clean token.

    Bad clinical files can carry a raw bytes blob in a time element; pydicom
    returns it as `bytes` and it then lands in the timing CSV as its repr
    ("b'\\x16\\xba\\xa2L'"). `float()`/`split(':')` on that raises and aborts the
    whole session. Normalising here routes any non-numeric value to 'Unknown'
    so 06's existing fallback path handles it.
    """
    if isinstance(value, float) and value != value:  # NaN
        return 'Unknown'
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode('ascii')
        except UnicodeDecodeError:
            return 'Unknown'
    try:
        float(str(value).strip())
        return value
    except (ValueError, TypeError):
        return 'Unknown'


def _acq_seconds(value):
    """Parse an AcqTime cell into seconds-of-day, or None if unusable.

    Clinical AcqTime comes in two shapes:
      - positional HHMMSS[.ffffff]  e.g. "155906", "161206.3875"
      - colon HH:MM:SS[.ffffff]     e.g. "16:12:06.4"
    Non-ASCII bytes blobs (the clinical bytes repr) and 'Unknown' return None.

    A value only in the plausible time-of-day range (< 23:59:59) is read
    positionally; larger numbers (e.g. a raw-ms leak) are returned as-is so
    the caller can compare deltas.
    """
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode('ascii')
        except UnicodeDecodeError:
            return None
    v = str(value).strip()
    if not v or v.lower() == 'unknown':
        return None
    if ':' in v:
        parts = v.split(':')
        if len(parts) != 3:
            return None
        try:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        except ValueError:
            return None
    try:
        n = float(v)
    except ValueError:
        return None
    iv = int(n)
    if 0 <= iv <= 235959:  # plausible HHMMSS time-of-day
        s = str(iv).zfill(6)
        return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:])
    return n


def _linfit_slope(T, D):
    """Per-voxel least-squares slope of D on T over the trailing time axis.

    Dimension-generic: works for 2D (single-slice) and 3D (volume) inputs where
    T and D have shape (..., n_times). Returns an array of shape (...) with the
    per-voxel slope, or 0 where T is constant (denominator zero).

    Equivalent to the previous axis==3-specific block, but uses ellipsis so it
    is correct for any number of leading spatial dims.
    """
    T = np.asarray(T, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    Tmean = T.mean(axis=-1, keepdims=True)
    Dmean = D.mean(axis=-1, keepdims=True)
    dt = T - Tmean
    dd = D - Dmean
    denom = (dt * dt).sum(axis=-1)
    num = (dt * dd).sum(axis=-1)
    slope = np.divide(num, denom, out=np.zeros_like(denom), where=denom != 0)
    return slope.astype(np.float32)


# Global variables for progress bar and lock
Progress = None
# Centralised log directory — resolves to /deployment/logs inside containers
# (bound mount) or <repo>/logs for local/manual runs. See toolbox.get_log_dir().
LOG_DIR = get_log_dir()

LOGGER = get_logger('06_genInputs', LOG_DIR)

# argparse configuration
parser = argparse.ArgumentParser(description='Generate model inputs from coregistered scans')
parser.add_argument('--load_dir', type=str, default=None, help='Directory to load scans from (default: $COREG_DIR or /FL_system/data/coreg/)')
parser.add_argument('--save_dir', type=str, default=None, help='Directory to save model inputs (default: $INPUTS_DIR or /FL_system/data/inputs/)')
parser.add_argument('--test', nargs='?', type=int, const=40, help='Run in test mode, randomly sample N sessions (default: 40)')
parser.add_argument('--multi', action='store_true', help='Enable multiprocessing')
parser.add_argument(
    '--ids_file', type=str, default=None,
    help='CSV/txt file containing one ID per line. If provided, only process sessions whose name appears in this file.'
)
args = parser.parse_args()
args.load_dir = resolve_dir(args.load_dir, 'COREG_DIR', '/FL_system/data/coreg/')
args.save_dir = resolve_dir(args.save_dir, 'INPUTS_DIR', '/FL_system/data/inputs/')

LOAD_DIR = args.load_dir
SAVE_DIR = args.save_dir
DEBUG = 0
TEST = args.test is not None
N_TEST = args.test if TEST else 40
PARALLEL = args.multi
PROGRESS = False
# This script is for generating the numpy files utilized for model training
# Performs the calculation of the slope 1 (enhancement) for each scan
# Performs the calculation of the slope 2 (washout) for each scan
# Normalizes samples by dividing by 95th percentile of T1_01_01
def _qput(q, item):
    try:
        q.put(item, timeout=1)
    except queue.Full:
        pass

def progress_wrapper(item, target, progress_queue, *args, **kwargs):
    result = target(item, *args, **kwargs)
    _qput(progress_queue, (None, f'Processing'))
    return result

def _safe_worker(item, target):
    """Module-level per-item exception isolation for the parallel branch.

    A nested closure capturing the target cannot be pickled for the
    ProcessPoolExecutor, so the wrapper lives at module level; `target` is
    passed through (module-level functions and picklable partials only —
    the PROGRESS=False path submits the bare target function)."""
    try:
        return target(item)
    except Exception as e:
        item_id = item[0] if isinstance(item, tuple) and item else item
        LOGGER.error(f'{item_id} | failed with exception: {e!r}')
        LOGGER.exception(f'{item_id} | traceback')
        # Belt-and-suspenders: C-level aborts (numpy/nibabel) and any future
        # logging-pipeline degradation must still reach the console log —
        # the launcher captures worker stderr directly.
        print(f'WORKER-FAIL | {item_id} | {type(e).__name__}: {e}',
              file=sys.stderr, flush=True)
        return None

def run_with_progress(target: Callable[..., Any], items: List[Any], Parallel: bool=True, *args, **kwargs) -> List[Any]:
    """Run a function with a progress bar"""
    # Initialize using a manager to allow for shared progress queue
    progress_queue = Queue(maxsize=4096)
    target_name = target.func.__name__ if isinstance(target, partial) else target.__name__

    # Debugging information
    LOGGER.debug(f'Running {target_name} with progress bar')
    LOGGER.debug(f'Number of items: {len(items)}')
    LOGGER.debug(f'Parallel: {Parallel}')

    # Initialize progress bar
    if PROGRESS:
        Progress = ProgressBar(len(items))
        updater_thread = threading.Thread(target=progress_updater, args=(progress_queue, Progress))
        updater_thread.start()
    
    # Pass the progress queue to the target function — only when the progress
    # bar is active: a bare multiprocessing.Queue is not picklable and must
    # not travel through the ProcessPoolExecutor submission path (pickling it
    # raises "Queue objects should only be shared between processes through
    # inheritance" the first time an item is dispatched to a worker).
    if PROGRESS:
        target = partial(progress_wrapper, target=target, progress_queue=progress_queue, *args, **kwargs)

    def _safe(item):
        """Isolate per-item failures: one bad session must not abort the batch."""
        try:
            result = target(item)
        except Exception as e:
            item_id = item
            if isinstance(item, tuple):
                item_id = item[0] if item else item
            LOGGER.error(f'{item_id} | failed with exception: {e!r}')
            LOGGER.exception(f'{item_id} | traceback')
            result = None
            if PROGRESS:
                _qput(progress_queue, (None, f'Processing {item_id} FAILED'))
        return result

    # Run the target function with a progress bar
    if Parallel:
        # MRI_MAX_WORKERS bounds pool concurrency (default: all cores).
        # On memory-tight hosts (VM102: 120 GB, no swap) big DCE sessions
        # peak at multi-GB RSS per worker — 32 concurrent peaks OOM-killed
        # the entire pool at 19:07 UTC 2026-11-02 (simultaneous SIGKILL,
        # BrokenProcessPool). The work is I/O-bound (single sshfs link),
        # so fewer workers costs no throughput but restores memory headroom.
        n_workers = int(os.environ.get('MRI_MAX_WORKERS', cpu_count()))
        # Cross-process log routing (toolbox run_function pattern): forked
        # workers push records to mp_log_q; the parent drain thread forwards
        # them into the logger's file+stream pipeline (same log file, one
        # writer). Without this, worker logging is lost entirely — the
        # inherited QueueHandler points at a queue whose QueueListener thread
        # died at fork (run 3 lost all 13 per-session failures this way).
        mp_log_q = Queue(maxsize=10000)
        mp_log_stop = threading.Event()
        mp_log_thread = threading.Thread(
            target=_drain_mp_log_to_parent,
            args=(mp_log_q, LOGGER, mp_log_stop),
            daemon=False,
        )
        mp_log_thread.start()
        executor = ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_child_logger,
            initargs=(LOGGER.name, LOGGER._log_level,
                      LOGGER._file_path, LOGGER._formatter_str,
                      mp_log_q),
        )
        try:
            def _submit_one(idx):
                return executor.submit(partial(_safe_worker, target=target), items[idx])
            results = list(_run_windowed(_submit_one, len(items), 2 * n_workers,
                                         LOGGER, executor=executor))
        finally:
            try:
                _shutdown_bounded(executor)
            except Exception as e:
                LOGGER.warning(f'Executor shutdown issue: {e!r}; force-terminating')
                _terminate_executors(executor)
            # Tear down mp log queue: signal stop, wait for drain, close pipe
            # (the drain thread flushes records queued before shutdown — no
            # silent log loss).
            mp_log_stop.set()
            mp_log_thread.join(timeout=5)
            try:
                mp_log_q.close()
                mp_log_q.join_thread()
            except Exception:
                pass
            for _ in range(1000):
                try:
                    progress_queue.get_nowait()
                except queue.Empty:
                    break
    else:
        results = [_safe(item) for item in items]

    # Close the progress bar
    if PROGRESS:
        progress_queue.put(None)
        print('\n')
        updater_thread.join()

    LOGGER.debug(f'Completed {target_name} with progress bar')
    LOGGER.debug(f'Number of results: {len(results)}')

    # Check if results is a list of tuples before returning zip(*results)
    if results and isinstance(results[0], tuple):
        return zip(*results)
    return results

def progress_updater(queue, progress_bar):
    while True:
        item = queue.get()
        if item is None:
            break
        index, status = item
        progress_bar.update(index, status)

        queue.task_done()

def generate_slopes(SessionID):
    # Should generate 2 slopes
    # Slope 1 - between 00 and 01
    # Slope 2 - between 01 and 0X
    if os.path.exists(SAVE_DIR + f'/{SessionID}'):
        n_files = len(os.listdir(SAVE_DIR + f'/{SessionID}'))
        # A complete session has exactly 4 outputs (pre, slope1, slope2, post).
        # Fewer than 4 = partial (e.g. a crashed prior run) -> wipe and redo.
        # rmtree, not rmdir: partial dirs are non-empty and rmdir raises ENOTEMPTY.
        if n_files < 4:
            LOGGER.warning(f'{SessionID} | Directory incomplete ({n_files}/4 files), reprocessing')
            shutil.rmtree(SAVE_DIR + f'/{SessionID}')
        else:
            LOGGER.debug(f'{SessionID} | Directory exists and has necessary files, skipping')
            return
    else:
        LOGGER.debug(f'{SessionID} | Creating saving directory for inputs')
    os.mkdir(SAVE_DIR + f'/{SessionID}')

    LOGGER.debug(f'Generating slopes for session: {SessionID}')
    
    Fils = glob_nifti(f'{LOAD_DIR}/{SessionID}', '*')
    LOGGER.debug(f'{SessionID} | Files | {Fils} ')

    # ---- Timing source selection: sidecar-primary (post-RAS index) ----
    # The NIfTI JSON sidecars travel with the scans: 03 stamps them, 04
    # renames them to the post-RAS index (filename == Pipeline_Stamp.major
    # == the RAS/coreg stem), 05 carries them into the coreg dir.  When
    # every file has a parseable sidecar, the sidecars ARE the timing
    # source of record: trigger_ms (TT clock, ms, 0 valid, null=Unknown),
    # scan_dur_us (identity row's ScanDur, us) and the sidecar's own
    # AcquisitionTime (Acq clock).  Pairing is by exact stem, so a
    # replaced or re-ordered scan can never pair with a stale table row.
    # The CSV timing table is used only as a per-session fallback.
    F_stems = [nifti_stem(f) for f in Fils]
    sidecars = {}
    for _stem in F_stems:
        try:
            with open(os.path.join(os.path.dirname(Fils[0]), f'{_stem}.json'), 'r') as _fh:
                sidecars[_stem] = json.load(_fh)
        except (OSError, ValueError):
            sidecars[_stem] = None
    if len(Fils) >= 3 and all(sc is not None for sc in sidecars.values()):
        _stamps = [(sc.get('Pipeline_Stamp') or {}) for sc in sidecars.values()]
        raw_tri = [st.get('trigger_ms') for st in _stamps]
        raw_dur = [st.get('scan_dur_us') for st in _stamps]
        raw_acq = [sc.get('AcquisitionTime') for sc in sidecars.values()]
        n = len(raw_tri)
        LOGGER.debug(f'{SessionID} | Timing source: sidecars ({n} files, post-RAS stems)')
    else:
        # ---- CSV fallback (legacy positional pairing) ----
        if Data_table is None:
            LOGGER.error(f'{SessionID} | ERROR: sidecars incomplete and no timing table; skipping')
            return
        LOGGER.warning(f'{SessionID} | Timing source: CSV fallback (sidecars missing/incomplete)')
        Data = Data_table[Data_table['SessionID'] == SessionID]
        if np.min([len(Data), len(Fils)]) < 3:
            LOGGER.warning(f'{SessionID} | Skipping session due to insufficient number of scans (<3)')
            return

        if len(Data) != len(Fils):
            LOGGER.warning(f'{SessionID} | Different number of files and detected times')
            LOGGER.warning(f'{SessionID} | Analyzing timing spreadsheet to remove non-fat saturated (assumption!)')
            Data = Data[Data['Series_desc'].str.contains('FS', na=False)].reset_index(drop=True)
        if not len(Data) == len(Fils):
            LOGGER.error(f'{SessionID} | ERROR: different sizes cannot be fixed through Fat saturation')
            return
        Major = Data['Major'] # Major is the order of the scans
        sorting = np.argsort(Major) # Sorting the scans
        raw_tri = [Data['TriTime'].iloc[ii] for ii in sorting]
        raw_dur = [Data['ScanDur'].iloc[ii] for ii in sorting]
        raw_acq = [Data['AcqTime'].iloc[ii] for ii in sorting]
        n = len(raw_tri)

    # Build a numeric time vector (seconds, relative) for every scan, index 0 = pre.
    # Two independent clocks are available per scan:
    #   TriTime  — Siemens raw-ms trigger time (0, 87259, 174108, ...) for posts;
    #              the pre often reports 'Unknown' and ScanDur is a bytes blob.
    #   AcqTime  — HHMMSS time-of-day, present (and ordered) even when TriTime is not.
    # Strategy:
    #   1. Prefer TriTime for the posts when they are all numeric (the true
    #      trigger times). Resolve the pre via TriTime, else ScanDur, else the
    #      AcqTime delta to the first post.
    #   2. If the posts' TriTimes are missing OR all identical (no spread usable
    #      for the regression), fall back to AcqTime for the whole session.
    #   3. If neither clock yields a usable, ordered set, skip the session.

    tri_s = []
    for t in raw_tri:
        c = _clean_timing(t)
        if c == 'Unknown':
            tri_s.append(None)
        else:
            try:
                tri_s.append(float(c) / 1000.0)  # ms -> s
            except (ValueError, TypeError):
                tri_s.append(None)
    acq_s = [_acq_seconds(a) for a in raw_acq]
    dur_clean = [_clean_timing(d) for d in raw_dur]

    tri_posts_usable = all(tri_s[i] is not None for i in range(1, n)) and n > 2 \
        and len(set(round(x, 6) for x in tri_s[1:])) > 1
    acq_usable = all(acq_s[i] is not None for i in range(n))

    Times = None
    if tri_posts_usable:
        Times = list(tri_s)
        if Times[0] is None:
            # Pre has no trigger time. Resolve it from the pre scan's own
            # duration: the Siemens private acquisition-duration tag
            # (0019,105A) is in MICROSECONDS (legacy genSlopeImgV2.m used
            # *1e-6; cohort-wide check: 99.8% of 358k ScanDur values fall
            # in a 5-600 s window under us->s, 0.0% under ms->s).
            pre_via_dur = None
            if dur_clean[0] != 'Unknown':
                try:
                    pre_via_dur = float(Times[1]) - float(dur_clean[0]) * 1e-6
                except (ValueError, TypeError):
                    pre_via_dur = None
            if pre_via_dur is not None:
                # Plausibility gate: the implied pre->post1 gap is the pre
                # scan duration and must look like a real acquisition
                # window. Guards against a vendor unit quirk silently
                # re-introducing a 1000x (or worse) error; on rejection
                # we fall through to the AcqTime delta below.
                dur_gap = float(Times[1]) - pre_via_dur
                if 60.0 <= dur_gap <= 1200.0:
                    Times[0] = pre_via_dur
                    LOGGER.debug(
                        f'{SessionID} | pre via ScanDur ({dur_gap:.1f}s gap)'
                    )
                else:
                    LOGGER.warning(
                        f'{SessionID} | ScanDur-implied pre->post1 gap '
                        f'{dur_gap:.1f}s outside 60-1200s; falling back to '
                        f'AcqTime delta'
                    )
                    Times[0] = None
        if Times[0] is None and (acq_s[0] is not None and acq_s[1] is not None):
            Times[0] = float(acq_s[0]) - float(acq_s[1])
        if any(Times[i] is None for i in range(n)):
            Times = None
        else:
            LOGGER.debug(f'{SessionID} | times from TriTime (pre resolved) | {Times}')
    elif acq_usable:
        Times = [float(acq_s[i] - acq_s[0]) for i in range(n)]
        LOGGER.info(f'{SessionID} | TriTime not usable for posts; using AcqTime deltas | {Times}')
    else:
        LOGGER.error(
            f'{SessionID} | not enough timing info to calculate slopes '
            f'(TriTime posts={tri_s[1:]}, AcqTime posts={acq_s[1:]}, ScanDur[0]={dur_clean[0]})'
        )
        return

    LOGGER.debug(f'{SessionID} | Times | {Times}')
    
    # Load the 01 scan
    img = nib.load(Fils[0])
    data0 = img.get_fdata()
    data0[np.isnan(data0)] = 0
    p95 = float(np.percentile(data0,95))
    LOGGER.debug(f'{SessionID} | 95% | {p95}')

    # Write the raw pre (NaN->0, float32) into Input/: the detection dataloader
    # (published load_and_preprocess) needs the per-session pre on disk to
    # compute its p95 reference; it silently skips normalization if absent.
    # Written raw (no /p95) to match the 06 raw-output convention.
    nib.save(nib.Nifti1Image(data0.astype("float32"), img.affine), SAVE_DIR + f"/{SessionID}/pre.nii.gz")
    LOGGER.debug(f"{SessionID} | Saved pre (raw)")

    header = img.header.copy()
    header['datatype'] = 16 # 32-bit float
    header['scl_slope'] = 1
    header['bitpix'] = 32
    header['cal_max'] = 0
    header['cal_min'] = 0
    
    # Create a new NIfTI image with the same affine, but with the data type, slope, and intercept set explicitly
    #new_img = nib.Nifti1Image(data0, img.affine)
    #new_img.header['datatype'] = 16
    #new_img.header['scl_slope'] = 1
    #new_img.header['bitpix'] = 32
    #new_img.header['cal_max'] = 0
    #new_img.header['cal_min'] = 0

    # Building time matrix (spatial shape of the pre-scan + a trailing time axis)
    # and the stacked data matrix. Data is expected to share the pre-scan's
    # spatial shape across all files. Works for both 2D single-slice volumes
    # and 3D volumes (time axis is always the last).
    n_times = len(Times)
    T = np.empty(data0.shape + (n_times,), dtype=np.float32)
    for ii, jj in enumerate(Times):
        T[..., ii] = jj

    # Loading all image data into single matrix
    D = np.empty(data0.shape + (n_times,), dtype=np.float32)
    for ii, fj in enumerate(Fils):
        img = nib.load(fj)
        d = img.get_fdata().astype(np.float32)
        d[np.isnan(d)] = 0
        D[..., ii] = d
    D[np.isnan(D)] = 0

    ###################################
    # Calculating slope 1 (enhancement)
    LOGGER.debug(f'{SessionID} | Starting slope 1 calculation')
    # p95 normalization intentionally removed (2026-10-22): the detection dataloader
    # (published load_and_preprocess) normalizes by p95 of the raw pre itself; 06
    # writes raw values so both segmentation and detection paths see the same raw data.
    slope1 = _linfit_slope(T[..., 0:2], D[..., 0:2])

    header['glmax'] = np.max(slope1)
    header['glmin'] = np.min(slope1)
    header['descrip'] = 'pre slp img'

    LOGGER.debug(f'{SessionID} | Slope 1 shape: {slope1.shape}')
    LOGGER.debug(f'{SessionID} | Header shape: {header.get_data_shape()}')

    nib.save(nib.Nifti1Image(slope1.astype('float32'), img.affine, header), SAVE_DIR + f'/{SessionID}/slope1.nii.gz')
    LOGGER.debug(f'{SessionID} | Saved slope 1')

    ###################################
    # Calculating slope 2 (washout)
    LOGGER.debug(f'{SessionID} | Starting slope 2 calculation')
    slope2 = _linfit_slope(T[..., 1:], D[..., 1:])

    header['glmax'] = np.max(slope2)
    header['glmin'] = np.min(slope2)
    header['descrip'] = 'post slp img'

    LOGGER.debug(f'{SessionID} | Slope 2 shape: {slope2.shape}')
    LOGGER.debug(f'{SessionID} | Header shape: {header.get_data_shape()}')

    nib.save(nib.Nifti1Image(slope2.astype('float32'), img.affine, header), SAVE_DIR + f'/{SessionID}/slope2.nii.gz')
    LOGGER.debug(f'{SessionID} | Saved slope 2')

    ###################################
    # Creating post-contrast image
    LOGGER.debug(f'{SessionID} | Starting post contrast scan')
    img = nib.load(Fils[1])
    data1 = img.get_fdata().astype(np.float32)
    data1[np.isnan(data1)] = 0
    # raw post; p95 normalization handled by the detection dataloader
    post = data1

    LOGGER.debug(f'{SessionID} | Post contrast shape: {post.shape}')
    LOGGER.debug(f'{SessionID} | Header shape: {header.get_data_shape()}')

    nib.save(nib.Nifti1Image(post.astype('float32'), img.affine, img.header), SAVE_DIR + f'/{SessionID}/post.nii.gz')
    LOGGER.debug(f'{SessionID} | Saved post contrast scan')

    # ---- Memory cleanup: release large arrays between sessions ----
    # Workers persist across tasks (ProcessPoolExecutor has no maxtasksperchild);
    # without explicit release, numpy/glibc retain the buffers and RSS compounds
    # across sessions until the cgroup OOM-kills the worker.
    del data0, T, D, slope1, slope2, data1, post
    gc.collect()

    ###################################



if __name__ == '__main__':
    try:
        Data_table = pd.read_csv('/FL_system/data/Data_table_timing.csv')
    except:
        # Sidecar-primary: the CSV is now a per-session fallback, not the
        # source of record.  A missing table disables the fallback; it is
        # no longer fatal (sessions with complete sidecars still process).
        Data_table = None
        LOGGER.warning('Timing table not readable; sidecar-primary only (CSV fallback disabled)')
     
    # Load IDs to filter by (if --ids_file provided)
    ids_to_process = None
    if args.ids_file is not None:
        with open(args.ids_file, 'r') as f:
            ids_to_process = set(line.strip() for line in f if line.strip())
        LOGGER.info(f'Loaded {len(ids_to_process)} IDs from {args.ids_file}')

    session = np.unique(Data_table['SessionID']) if Data_table is not None else np.array([])
    Dirs = os.listdir(f'{LOAD_DIR}/')
    if ids_to_process is not None:
        Dirs = [d for d in Dirs if d in ids_to_process]
        LOGGER.info(f'Filtered to {len(Dirs)} directories matching IDs')
    if TEST:
        session = random.sample(list(session), min(N_TEST, len(session)))
        Dirs = random.sample(Dirs, min(N_TEST, len(Dirs)))
    session = Dirs
    N = len(Dirs)
    k = 0
    
    if N != len(session):
        LOGGER.warning(f'Mismatch number of sessions and input directories | {len(session)} {N}')

    # Check if inputs have already been generated
    if os.path.exists(SAVE_DIR):
        print('Inputs already generated')
        #print('To reprocess data, please remove /data/inputs')
        #exit()
    else:
        # Create directory for saving inputs
        os.mkdir(SAVE_DIR)


    run_with_progress(generate_slopes, session, Parallel=PARALLEL)
