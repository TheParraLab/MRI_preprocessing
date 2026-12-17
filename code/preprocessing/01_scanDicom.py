"""
DICOM Scanning and Extraction Script
===================================

This script scans a directory for DICOM files, extracts metadata from their headers,
and saves the information to a CSV file. It supports parallel processing,
checkpointing, and execution on HPC environments.

The script performs the following steps:
1.  Recursively finds all directories containing DICOM files (specifically MRI).
2.  Scans each directory to identify DICOM series, optionally sampling files.
3.  Extracts detailed header information from a representative file for each series.
4.  Compiles the extracted information into a pandas DataFrame.
5.  Saves the DataFrame to a CSV file.

Usage:
    python 01_scanDicom.py --scan_dir /path/to/raw/data --save_dir /path/to/output

Arguments:
    --scan_dir (str): Path to the directory containing raw DICOM files.
    --save_dir (str): Path to the directory where the output CSV will be saved.
    --test (int): Run in test mode with a limited number of directories.
    --multi: Enable multiprocessing (flag).
    --cpus (int): Number of CPUs for parallel workers (default: all available).
    --profile: Enable profiling with yappi.
    --dir_idx (int): Index of the directory to process (for HPC array jobs).
    --dir_list (str): Path to the list of directories (for HPC array jobs).
    --sample_pct (float): Percentage of files to sample per directory (0 = full scan).
    --sample_seed (int): Random seed for sampling.
    --checkpoint_dir (str): Directory for storing checkpoints.
    --profile_dir (str): Directory for storing profiling output.
    --resume: Resume from available checkpoints if present.

Dependencies:
    - pydicom
    - pandas
    - toolbox (custom)
    - DICOM (custom)
"""

# Standard imports
from dataclasses import dataclass
import os
import re
import sys
import fcntl
import time
import threading
import argparse
import subprocess
import pickle
import random
from functools import partial
from typing import List, Dict, Any, Optional
import logging

import pydicom as pyd
import pandas as pd
import shutil
import zipfile

# Function imports
from multiprocessing import cpu_count
# Custom imports
from toolbox import get_logger, resolve_dir, run_function
from DICOM import DICOMextract

MEMTRACK_INTERVAL_S = 30.0  # seconds between memory snapshots


class MemoryTracker:
    """Background thread that logs process/host memory every MEMTRACK_INTERVAL_S seconds.

    Designed for long-running HPC scans where RSS grows monotonically during
    the discovery walk and the job is vulnerable to OOM kills.  Reads
    /proc/self/status (VmRSS) and /proc/meminfo (MemAvailable) on Linux;
    silently no-ops on platforms where those files are absent.
    """

    def __init__(self, logger: logging.Logger, interval_s: float = MEMTRACK_INTERVAL_S):
        self._logger = logger
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _read_vm_rss_mb(self) -> Optional[float]:
        try:
            with open('/proc/self/status') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) / 1024.0
        except Exception:
            pass
        return None

    def _read_mem_available_mb(self) -> Optional[float]:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        return int(line.split()[1]) / 1024.0
        except Exception:
            pass
        return None

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            parts = []
            rss = self._read_vm_rss_mb()
            if rss is not None:
                parts.append(f'VmRSS={rss:.0f}MiB')
            avail = self._read_mem_available_mb()
            if avail is not None:
                parts.append(f'MemAvailable={avail:.0f}MiB')
            if parts:
                self._logger.info('[memtrack] ' + ' '.join(parts))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name='memtrack', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


@dataclass
class ScanConfig:
    """All runtime configuration for 01_scanDicom."""
    save_dir: str = '/FL_system/data/'
    scan_dir: str = '/FL_system/data/raw/'
    test: Optional[int] = None
    n_test: int = 100
    parallel: bool = False
    n_cpus: int = 0
    profile: bool = False
    sample_pct: float = 0.0
    sample_seed: Optional[int] = None
    checkpoint_dir: Optional[str] = None
    profile_dir: Optional[str] = None
    resume: bool = False
    debug: Optional[int] = None
    dir_idx: Optional[int] = None
    dir_list: str = 'dirs_to_process.pkl'
    extract_dir: Optional[str] = None


def build_config() -> ScanConfig:
    """Parse CLI arguments and return a ScanConfig instance."""
    parser = argparse.ArgumentParser(description='Extract DICOM data to build Data_table.csv')
    parser.add_argument('--test', nargs='?', const=100, type=int,
                        help='Run in test mode with an optional number of dicom directories to scan (default: 100)')
    parser.add_argument('--multi', action='store_true',
                        help='Run with multiprocessing enabled')
    parser.add_argument('--cpus', type=int, default=None,
                        help='Number of CPUs for multiprocessing workers (default: all available)')
    parser.add_argument('--profile', action='store_true',
                        help='Run with profiler enabled')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Location to save the constructed Data_table.csv (default: $DATA_DIR or /FL_system/data/)')
    parser.add_argument('--scan_dir', type=str, default=None,
                        help='Location to recursively scan for dicom files (default: $RAW_DIR or /FL_system/data/raw/)')
    parser.add_argument('--dir_idx', type=int,
                        help='Index of the folder to process from dirs_to_process.pkl (for HPC array jobs)')
    parser.add_argument('--dir_list', type=str, default='dirs_to_process.pkl',
                        help='Path to the directory list file (for HPC array jobs)')
    parser.add_argument('--sample_pct', type=float, default=0.0,
                        help='Percent of .dcm files to sample per directory (0 = full scan)')
    parser.add_argument('--sample_seed', type=int, default=None,
                        help='Optional random seed for sampling reproducibility')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Directory to store checkpoint files (default: <SAVE_DIR>/checkpoints/)')
    parser.add_argument('--profile_dir', type=str, default=None,
                        help='Directory to store profiling output (default: <SAVE_DIR>/profiles/)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from available checkpoints if present')
    parser.add_argument('--extract_dir', type=str, default=None,
                        help='Staging directory for zip-extracted DICOM sources '
                             '(default: <SCAN_DIR>/_dicom_extracted/). '
                             'Set an absolute path to stage extracted archives '
                             'outside the scan tree, e.g. on a faster/larger volume.')
    parser.add_argument('--debug', nargs='?', const=True, type=int,
                        default=0,
                        help='Enable verbose DEBUG logging in the saved log file. '
                             'Optionally pass an integer level (e.g. --debug 2 for '
                             'DICOMextract diagnostic level 2)')
    args = parser.parse_args()

    args.save_dir = resolve_dir(args.save_dir, 'DATA_DIR', '/FL_system/data/')
    args.scan_dir = resolve_dir(args.scan_dir, 'RAW_DIR', '/FL_system/data/raw/')

    # --debug (bare, -> True)  => 2 (most verbose; enables DICOMextract's
    #                             `self.debug > 1` exception-detail branches)
    # --debug N (explicit int) => N
    # flag absent (0)          => 0 (no verbose diagnostic logging)
    if not args.debug:
        debug_level = 0
    elif args.debug is True:
        debug_level = 2
    else:
        debug_level = int(args.debug)

    cfg = ScanConfig(
        save_dir=args.save_dir,
        scan_dir=args.scan_dir,
        test=args.test,
        n_test=args.test if args.test is not None else 100,
        parallel=args.multi,
        n_cpus=args.cpus if args.cpus is not None else max(1, cpu_count() - 1),
        profile=args.profile,
        sample_pct=args.sample_pct,
        sample_seed=args.sample_seed,
        checkpoint_dir=args.checkpoint_dir,
        profile_dir=args.profile_dir,
        resume=args.resume,
        debug=debug_level,
        dir_idx=args.dir_idx,
        dir_list=args.dir_list,
        extract_dir=args.extract_dir,
    )

    if cfg.sample_seed is not None:
        random.seed(cfg.sample_seed)
    return cfg


# ---------------------------------------------------------------------------
# Logger helper — created once from cfg.save_dir
# ---------------------------------------------------------------------------

def create_logger(cfg: ScanConfig) -> logging.Logger:
    # Deployment-isolated logs; see toolbox.get_log_dir() for resolution order.
    logger = get_logger('01_scanDicom')
    if cfg.debug:
        # --debug: raise verbosity of the saved log to DEBUG.
        # The named '01_scanDicom' logger already runs at DEBUG, but
        # DICOMextract() emits bare logging.debug(...) via the root logger,
        # which defaults to WARNING and would otherwise be dropped. Force
        # root to DEBUG so those diagnostics reach the log file.
        logger.setLevel(logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)
    return logger


# ---------------------------------------------------------------------------
# Checkpoint helpers (use mutable cfg.checkpoint_dir and cfg.save_dir)
# ---------------------------------------------------------------------------

def _ensure_checkpoint_dir(cfg: ScanConfig) -> str:
    if cfg.checkpoint_dir is None:
        cfg.checkpoint_dir = os.path.join(cfg.save_dir, 'checkpoints/')
    try:
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    except Exception as e:
        logger = logging.getLogger('01_scanDicom')
        logger.error(
            f'Could not create checkpoint directory {cfg.checkpoint_dir}: {e}. '
            f'Dumping checkpoints into save_dir — output will be polluted with .pkl files.'
        )
        cfg.checkpoint_dir = cfg.save_dir
    return cfg.checkpoint_dir


def _ensure_profile_dir(cfg: ScanConfig) -> str:
    if cfg.profile_dir is None:
        cfg.profile_dir = os.path.join(cfg.save_dir, 'profiles/')
    try:
        os.makedirs(cfg.profile_dir, exist_ok=True)
    except Exception:
        cfg.profile_dir = os.getcwd()
    return cfg.profile_dir


def save_checkpoint(cfg: ScanConfig, logger: logging.Logger, name: str, obj: Any) -> None:
    d = _ensure_checkpoint_dir(cfg)
    tmp_path = os.path.join(d, f'.{name}.tmp')
    final_path = os.path.join(d, f'{name}.pkl')
    try:
        with open(tmp_path, 'wb') as f:
            pickle.dump(obj, f)
        os.replace(tmp_path, final_path)
        logger.info(f'Wrote checkpoint: {final_path}')
    except Exception as e:
        logger.error(f'Failed to write checkpoint {final_path}: {e}')


def load_checkpoint(cfg: ScanConfig, logger: logging.Logger, name: str) -> Optional[Any]:
    d = _ensure_checkpoint_dir(cfg)
    path = os.path.join(d, f'{name}.pkl')
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f'Loaded checkpoint: {path}')
        return obj
    except Exception as e:
        logger.error(f'Failed to load checkpoint {path}: {e}')
        return None


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _has_dcm_magic(path: str) -> bool:
    """Check for DICM magic marker at offset 128."""
    try:
        with open(path, 'rb') as f:
            f.seek(128)
            return f.read(4) == b'DICM'
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Compressed-source handling (MSSM-style archives)
# ---------------------------------------------------------------------------

def expand_zips(cfg: ScanConfig, logger: logging.Logger) -> Optional[str]:
    """Expand ``*.zip`` archives under ``cfg.scan_dir`` into a staging tree.

    Sources where every session is a single compressed ``.zip`` directory
    (e.g. MSSM) contain no loose ``.dcm`` files for the discovery walks to
    see. This stage materializes them: every zip found under ``scan_dir``
    is unpacked into a staging directory, preserving the archive's
    relative sub-path, so the existing discovery/selection machinery runs
    unchanged over the extracted tree.

    Layout
    ------
    ``<staging>/<archive sub-path>/<member path>`` with a marker file
    ``.expanded.json`` next to each expanded directory recording the
    source zip's size and mtime.  Re-runs skip zips whose marker matches
    (idempotent and crash-resumable); a changed source re-expands into a
    fresh directory.  Member paths that escape the staging root
    (zip-slip) are rejected.

    Returns
    -------
    The staging directory (``os.path.abspath``) if any zip was found,
    ``None`` otherwise.  Callers should prune this directory from their
    walks so extracted files are never double-counted.
    """
    import json

    staging = os.path.abspath(cfg.extract_dir or os.path.join(cfg.scan_dir, '_dicom_extracted'))

    # Collect zips (never look inside the staging tree itself)
    zips = []
    for root, dirs, files in os.walk(cfg.scan_dir, followlinks=False):
        if os.path.abspath(root) == staging:
            continue
        for fn in files:
            if fn.lower().endswith('.zip'):
                zips.append(os.path.join(root, fn))

    if not zips:
        logger.debug(f'No .zip archives found under {cfg.scan_dir}; skipping extraction stage')
        return None

    expanded = 0
    for zpath in zips:
        rel = os.path.relpath(zpath, cfg.scan_dir)
        base = os.path.join(staging, os.path.dirname(rel))
        target = os.path.join(base, os.path.splitext(os.path.basename(zpath))[0])
        os.makedirs(base, exist_ok=True)

        st = os.stat(zpath)
        marker = os.path.join(target, '.expanded.json')
        if os.path.isfile(marker):
            try:
                with open(marker, 'r') as fh:
                    m = json.load(fh)
                if m.get('zip_size') == st.st_size and m.get('zip_mtime') == st.st_mtime:
                    logger.debug(f'Already expanded (marker matches): {zpath}')
                    expanded += 1
                    continue
                logger.info(f'Source zip changed since expansion; re-expanding {zpath}')
            except Exception:
                logger.info(f'Bad or missing marker; re-expanding {zpath}')
            # Stale: wipe and re-expand into a fresh directory
            fresh = f'{target}.{int(time.time())}'
            os.replace(target, fresh)
            try:
                shutil.rmtree(fresh)
            except Exception as e:
                logger.error(f'Could not remove stale extraction {fresh}: {e}')

        try:
            with zipfile.ZipFile(zpath) as zf:
                for info in zf.infolist():
                    dest = os.path.abspath(os.path.join(target, info.filename))
                    if os.path.commonpath([staging, dest]) != staging:
                        raise ValueError(f'Unsafe member path in {zpath}: {info.filename!r}')
                    if info.is_dir():
                        os.makedirs(dest, exist_ok=True)
                        continue
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with zf.open(info) as src, open(dest, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
            with open(marker, 'w') as fh:
                json.dump({'zip_size': st.st_size, 'zip_mtime': st.st_mtime,
                           'source': zpath}, fh)
            logger.info(f'Expanded {zpath} -> {target}')
            expanded += 1
        except Exception as e:
            logger.error(f'Failed to expand {zpath}: {e}')
            # Partial extraction: drop the incomplete dir so a retry is clean
            try:
                shutil.rmtree(target, ignore_errors=True)
            except Exception:
                pass

    logger.info(f'Zip extraction stage complete: {expanded}/{len(zips)} archives expanded into {staging}')
    return staging if expanded else None


# ---------------------------------------------------------------------------
# Pipeline functions
# ---------------------------------------------------------------------------

def _extractDicom_impl(f: str, slice_counts: Dict[str, int] = None,
                       debug_level: int = 0) -> Optional[Dict[str, Any]]:
    """Extract DICOM information from a specific file path."""
    logger = logging.getLogger('01_scanDicom')
    try:
        logger.debug(f'Extracting information for file: {f}')
        directory = os.path.dirname(f)
        num_slices = None
        if slice_counts is not None:
            num_slices = slice_counts.get(directory)
        extract = DICOMextract(f, debug=debug_level, num_slices=num_slices)

        result = {
            'PATH': f,
            'Orientation': extract.Orientation(),
            'ID': extract.ID(),
            'Accession': extract.Accession(),
            'Name': extract.Name(),
            'DATE': extract.Date(),
            'DOB': extract.DOB(),
            'Series_desc': extract.Desc(),
            'Study_desc': extract.StudyDesc(),
            'Anatomic_region': extract.AnatomicRegion(),
            'Modality': extract.Modality(),
            'Part': extract.Part(),
            'AcqTime': extract.Acq(),
            'SrsTime': extract.Srs(),
            'ConTime': extract.Con(),
            'StuTime': extract.Stu(),
            'TriTime': extract.Tri(),
            'InjTime': extract.Inj(),
            'ScanDur': extract.ScanDur(),
            'Lat': extract.LR(),
            'NumSlices': extract.NumSlices(),
            'Thickness': extract.Thickness(),
            'BreastSize': extract.BreastSize(),
            'DWI': extract.DWI(),
            'Type': extract.Type(),
            'Series': extract.Series()
        }
        logger.debug(f'Completed extraction for file: {f}')
        return result
    except Exception as e:
        logger.error(f'Error extracting information for file: {f} | {e}')
        return None


def _find_all_dicom_dirs_impl(cfg: ScanConfig, logger: logging.Logger, directory: str,
                                n_test: Optional[int] = None) -> List[str]:
    """Find all directories containing MRI DICOM files."""
    dicom_dirs = []
    n_found = 0
    for root, _, files in os.walk(directory, followlinks=False):
        has_mri = False
        candidates = [fn for fn in files if fn.lower().endswith('.dcm')]
        for fn in candidates:
            file_path = os.path.join(root, fn)
            try:
                dcm = pyd.dcmread(file_path, stop_before_pixels=True, force=False)
                if hasattr(dcm, 'Modality') and dcm.Modality == 'MR':
                    has_mri = True
                    break
            except Exception:
                continue

        if has_mri:
            dicom_dirs.append(root)
            n_found += 1
            if n_test is not None and n_found >= n_test:
                break
            logger.debug(f'Found DICOM files for MRI in {root}')

    if not dicom_dirs:
        logger.warning(f'No directories containing DICOM files found in {directory}')
    else:
        logger.info(f'Found {len(dicom_dirs)} directories containing DICOM files')

    if n_test is not None:
        return dicom_dirs[:n_test]
    return dicom_dirs


def _find_and_select_impl(directory: str,
                          n_test: Optional[int],
                          sample_pct: float,
                          sample_seed: Optional[int],
                          logger: logging.Logger,
                          prune_dir: Optional[str] = None
                          ) -> tuple:
    """Single-pass directory discovery + representative selection.

    Walks the directory tree once. Each .dcm file that is read is checked for
    MR modality (directory confirmation) and used as a series representative
    in the same call, halving the number of ``pyd.dcmread`` invocations on
    directories that contain both MR slices and representative files.

    If ``prune_dir`` is given, that subtree is skipped entirely (used to
    avoid double-counting the zip-extraction staging tree when it lives
    inside the scan directory).

    Returns:
        (mr_dirs, dicom_files, slice_counts)
    """
    mr_dirs = []
    dicom_files = []
    slice_counts = {}
    n_found = 0
    prune_abs = os.path.abspath(prune_dir) if prune_dir else None

    for root, dirs, files in os.walk(directory, followlinks=False):
        if prune_abs is not None:
            dirs[:] = [d for d in dirs
                       if os.path.abspath(os.path.join(root, d)) != prune_abs]
        dcm_candidates = [f for f in files if f.lower().endswith('.dcm')]
        if not dcm_candidates:
            continue

        # Record slice count for every directory with .dcm files
        slice_counts[root] = len(dcm_candidates)

        # ------ Decide whether to sample ----------------------------------
        if sample_pct and sample_pct > 0 and len(dcm_candidates) > 1:
            rng = random.Random(sample_seed) if sample_seed is not None else random
            k = max(1, int(len(dcm_candidates) * (sample_pct / 100.0)))
            if k >= len(dcm_candidates):
                scan_list = dcm_candidates
                fallback_allowed = False
            else:
                scan_list = rng.sample(dcm_candidates, k)
                fallback_allowed = True
        else:
            scan_list = dcm_candidates
            fallback_allowed = False

        # ------ Primary scan: rely on pyd.dcmread() to reject non-DICOM --
        is_mr = False
        found_series = {}

        for fname in scan_list:
            path = os.path.join(root, fname)
            try:
                data = pyd.dcmread(path, stop_before_pixels=True, force=False)
            except Exception:
                continue
            if not is_mr and hasattr(data, 'Modality') and data.Modality == 'MR':
                is_mr = True
            series = getattr(data, 'SeriesNumber', None)
            if series is not None and series not in found_series:
                found_series[series] = path

        # ------ Sampling fallback: full rescan if nothing found ------------
        if fallback_allowed and len(found_series) == 0:
            full_found = {}
            for fname in dcm_candidates:
                path = os.path.join(root, fname)
                try:
                    data = pyd.dcmread(path, stop_before_pixels=True, force=False)
                except Exception:
                    continue
                if not is_mr and hasattr(data, 'Modality') and data.Modality == 'MR':
                    is_mr = True
                series = getattr(data, 'SeriesNumber', None)
                if series is not None and series not in full_found:
                    full_found[series] = path
            found_series = full_found

        # ------ Record MR directories ------------------------------------
        if is_mr:
            mr_dirs.append(root)
            n_found += 1
            for series, path in found_series.items():
                dicom_files.append(path)
            logger.debug(
                f'{root} contains series '
                f'{sorted(found_series.keys())} | '
                f'{len(found_series)} series found'
            )
            if n_test is not None and n_found >= n_test:
                break

    if not mr_dirs:
        logger.warning(
            f'No directories containing DICOM files found in {directory}'
        )
    else:
        logger.info(
            f'Found {len(mr_dirs)} directories containing DICOM files'
        )

    return mr_dirs, dicom_files, slice_counts


def _scan_subdir_worker(subdir: str, sample_pct: float, sample_seed: Optional[int]) -> tuple:
    """Worker for multiprocessing directory scanning.

    Calls `_find_dicom_worker` on its assigned single top-level subdirectory.
    Returns list of (dicom_files, slice_counts).
    """
    return [_find_dicom_worker(subdir, sample_pct, sample_seed)]


def _scan_subdir(topdir: str, min_targets: int = 16):
    """Return a list of disjoint subdirectories that cover the entire tree.
    We gather directories using BFS until we have enough targets. If a directory contains
    files directly, we stop expanding it to keep subtrees disjoint for the os.walk workers."""
    dirs_to_scan = []
    queue = [topdir]

    while queue and (len(dirs_to_scan) + len(queue)) < min_targets:
        curr = queue.pop(0)
        try:
            with os.scandir(curr) as it:
                subdirs = []
                has_files = False
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append(entry.path)
                    elif entry.is_file():
                        if entry.name.lower().endswith('.dcm'):
                            has_files = True

                if has_files:
                    dirs_to_scan.append(curr)
                else:
                    queue.extend(subdirs)
        except Exception:
            pass

    dirs_to_scan.extend(queue)

    if not dirs_to_scan:
        dirs_to_scan = [topdir]

    return dirs_to_scan


def _find_dicom_worker(directory: str, sample_pct: float, sample_seed: Optional[int],
                       prune_dir: Optional[str] = None) -> tuple:
    """Worker for findDicom — called per directory, accepts only plain args.

    Returns:
        (dicom_files, slice_counts)
    """
    logger = logging.getLogger('01_scanDicom')
    dicom_files = []
    slice_counts = {}
    prune_abs = os.path.abspath(prune_dir) if prune_dir else None

    for root, dirs, files in os.walk(directory, followlinks=False):
        if prune_abs is not None:
            dirs[:] = [d for d in dirs
                       if os.path.abspath(os.path.join(root, d)) != prune_abs]
        dcm_candidates = [f for f in files if f.lower().endswith('.dcm')]
        if not dcm_candidates:
            continue

        # Pre-compute the number of .dcm files in this directory once
        slice_counts[root] = len(dcm_candidates)

        # Decide whether to sample
        if sample_pct and sample_pct > 0 and len(dcm_candidates) > 1:
            rng = random.Random(sample_seed) if sample_seed is not None else random
            k = max(1, int(len(dcm_candidates) * (sample_pct / 100.0)))
            if k >= len(dcm_candidates):
                sample_list = dcm_candidates
                fallback_allowed = False
            else:
                sample_list = rng.sample(dcm_candidates, k)
                fallback_allowed = True
        else:
            sample_list = dcm_candidates
            fallback_allowed = False

        found_series = {}

        # Scan via pyd.dcmread() — exceptions handle non-DICOM files
        for fname in sample_list:
            path = os.path.join(root, fname)
            try:
                data = pyd.dcmread(path, stop_before_pixels=True, force=False)
            except Exception:
                continue
            series = getattr(data, 'SeriesNumber', None)
            if series is not None and series not in found_series:
                found_series[series] = path

        # Sampling fallback: rescan everything if nothing found
        if fallback_allowed and len(found_series) == 0:
            full_found = {}
            for fname in dcm_candidates:
                path = os.path.join(root, fname)
                try:
                    data = pyd.dcmread(path, stop_before_pixels=True, force=False)
                except Exception:
                    continue
                series = getattr(data, 'SeriesNumber', None)
                if series is not None and series not in full_found:
                    full_found[series] = path
            found_series = full_found

        for series, path in found_series.items():
            dicom_files.append(path)

        logger.debug(f'{root} contains series {sorted(found_series.keys())} | {len(found_series)} series found')

    return [dicom_files, slice_counts]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(cfg: ScanConfig, logger: logging.Logger, out_name: str = 'Data_table.csv') -> None:
    """Main execution logic for scanning and extracting DICOM data."""
    scan_dir = cfg.scan_dir
    save_dir = cfg.save_dir

    assert os.path.exists(scan_dir), f'SCAN_DIR {scan_dir} does not exist. Please provide a valid directory.'

    # Create the save directory if it does not exist
    if not os.path.exists(save_dir):
        try:
            os.makedirs(save_dir)
            logger.info(f'Created directory {save_dir}')
        except Exception as e:
            logger.error(f'Error creating directory {save_dir}: {e}')

    # Print the current configuration
    logger.info('Starting scanDicom: Step 01')
    logger.info(f'SCAN_DIR: {scan_dir}')
    logger.info(f'SAVE_DIR: {save_dir}')
    logger.info(f'PARALLEL: {cfg.parallel}')
    if cfg.profile:
        logger.info('Profiling is enabled')

    # Check if the output already exists to avoid redundant processing
    if os.path.exists(os.path.join(save_dir, out_name)):
        logger.error(f'{out_name} already exists. Skipping step 01')
        logger.error(f'To re-run this step, delete the existing {out_name} file')
        return

    # Start background memory tracking for the long discovery walk
    memtrack = MemoryTracker(logger)
    memtrack.start()

    # --- Combined scan & representative selection (single walk) ------
    logger.info('Finding all directories containing DICOM files')
    test_mode = cfg.test is not None
    n_test_val = cfg.n_test if test_mode else None
    if test_mode:
        logger.info(f'Running in test mode with a maximum of {cfg.n_test} directories')

    # --- Compressed-source stage (MSSM: every session is a .zip) ------------
    # Materialize archives into a staging tree BEFORE discovery so the
    # existing walk/selection machinery sees real .dcm files. With no zips
    # present this is a no-op and behavior is byte-identical to before.
    staging_dir = expand_zips(cfg, logger)
    scan_roots = []
    if staging_dir is not None:
        scan_roots.append(staging_dir)
        scan_roots.append(scan_dir)  # still pick up any loose .dcm trees
    else:
        scan_roots.append(scan_dir)
    logger.info(f'Discovery roots: {scan_roots}')

    # Attempt to resume from checkpoint
    combined_result = None
    if cfg.resume:
        try:
            combined_result = load_checkpoint(cfg, logger, 'scan_and_select')
        except Exception:
            combined_result = None

    if combined_result is None:
        if cfg.parallel:
            # Parallel scan: we parallelize the walk by getting immediate subdirectories
            # and dispatching multiprocessing workers to walk those subtrees independently.
            # Staging (extracted archives) is always walked directly by the main
            # process — its contents are the actual DICOM files and need no further
            # fan-out; the original tree is fanned out as before.
            staging_files = []
            staging_counts = {}
            if staging_dir is not None:
                staging_worker = _find_dicom_worker(
                    staging_dir, cfg.sample_pct, cfg.sample_seed)
                staging_files, staging_counts = staging_worker[0]

            target_dirs = _scan_subdir(scan_dir, min_targets=cfg.n_cpus * 4)
            if os.path.abspath(scan_dir) == os.path.abspath(staging_dir or scan_dir):
                target_dirs = []
            if staging_dir is not None:
                target_dirs = [t for t in target_dirs
                               if os.path.abspath(t) != staging_dir
                               and not t.startswith(staging_dir + os.sep)]
            logger.info(f'Found {len(target_dirs)} branch directories to scan in parallel')

            if len(target_dirs) > 1:
                worker_results = run_function(
                    logger, _scan_subdir_worker, target_dirs,
                    Parallel=True, P_type='hybrid', N_CPUS=cfg.n_cpus,
                    sample_pct=cfg.sample_pct, sample_seed=cfg.sample_seed,
                )
            elif len(target_dirs) == 1:
                worker_results = [run_function(
                    logger, _scan_subdir_worker, target_dirs,
                    Parallel=False, P_type='thread', N_CPUS=1,
                    sample_pct=cfg.sample_pct, sample_seed=cfg.sample_seed,
                )]
            else:
                worker_results = []
            # Flatten results from all workers
            dicom_files = [f for sublist in worker_results for files, _ in sublist for f in files]
            slice_counts = {}
            for sublist in worker_results:
                for _, counts in sublist:
                    slice_counts.update(counts)
            # Merge the staging-tree results
            dicom_files = dicom_files + staging_files
            slice_counts.update(staging_counts)
            mr_dirs = list(set(os.path.dirname(f) for f in dicom_files))

            # Apply --test as an output limiter (never alter execution path)
            if n_test_val is not None:
                dicom_files = dicom_files[:n_test_val]
                slice_counts = {k: v for k, v in slice_counts.items() if k in set(os.path.dirname(f) for f in dicom_files)}
                mr_dirs = list(set(os.path.dirname(f) for f in dicom_files))

            # Record the combined result so it can be checkpointed and resumed
            combined_result = (mr_dirs, dicom_files, slice_counts)

        else:
            # Default layout: staging lives inside scan_dir, so a single walk
            # of scan_dir covers both extracted archives and loose DICOM
            # trees.  Only an externally placed --extract_dir needs the
            # two-root merge.
            scan_dir_abs = os.path.abspath(scan_dir)
            staging_inside = (staging_dir is None
                              or os.path.abspath(staging_dir) == scan_dir_abs
                              or os.path.abspath(staging_dir).startswith(scan_dir_abs + os.sep))
            if staging_inside:
                combined_result = _find_and_select_impl(
                    directory=scan_dir,
                    n_test=n_test_val,
                    sample_pct=cfg.sample_pct,
                    sample_seed=cfg.sample_seed,
                    logger=logger,
                )
            else:
                assert staging_dir is not None  # external --extract_dir branch
                r1 = _find_and_select_impl(
                    directory=scan_dir, n_test=None,
                    sample_pct=cfg.sample_pct, sample_seed=cfg.sample_seed,
                    logger=logger,
                )
                r2 = _find_and_select_impl(
                    directory=staging_dir, n_test=n_test_val,
                    sample_pct=cfg.sample_pct, sample_seed=cfg.sample_seed,
                    logger=logger,
                )
                slice_counts = {}
                slice_counts.update(r1[2])
                slice_counts.update(r2[2])
                combined_result = (
                    list(dict.fromkeys(r1[0] + r2[0])),
                    r1[1] + r2[1],
                    slice_counts,
                )

    # Unpack the combined scan+select result (fresh compute OR resumed from
    # checkpoint).  Outside the `combined_result is None` guard so a resumed
    # run also binds these names (a resume hit previously fell through with
    # mr_dirs/dicom_files/slice_counts unbound).
    mr_dirs, dicom_files, slice_counts = combined_result

    # Persist the scan+select result so a killed walk can resume without
    # re-walking the entire tree.  Only saved when the walk found DICOM files.
    if dicom_files:
        try:
            save_checkpoint(cfg, logger, 'scan_and_select', combined_result)
        except Exception:
            pass

    # Fallback to two-pass if combined pass found nothing and we haven't already
    if not dicom_files:
        # Try legacy checkpoint for MR dirs only
        if cfg.resume:
            try:
                dicom_dirs = load_checkpoint(cfg, logger, 'dirs')
            except Exception:
                dicom_dirs = None
        if dicom_dirs is None:
            dicom_dirs = _find_all_dicom_dirs_impl(
                cfg, logger, scan_dir, n_test=n_test_val)
            try:
                save_checkpoint(cfg, logger, 'dirs', dicom_dirs)
            except Exception:
                pass
        mr_dirs = dicom_dirs
        worker_results = run_function(
            logger, _find_dicom_worker, dicom_dirs,
            Parallel=cfg.parallel, P_type='hybrid', N_CPUS=cfg.n_cpus,
            sample_pct=cfg.sample_pct, sample_seed=cfg.sample_seed,
        )
        dicom_files = [f for files, _ in worker_results for f in files]
        slice_counts = {}
        for _, counts in worker_results:
            slice_counts.update(counts)

    if not slice_counts:
        slice_counts = {}

    logger.info('Analyzing DICOM directories')
    logger.info(f'Found {len(dicom_files)} dicom files in the input directory')

    # Extract the dicom information
    logger.info('Extracting information from dicom files')

    # Attempt to resume extracted info from checkpoint
    info_list = None
    if cfg.resume:
        try:
            info_list = load_checkpoint(cfg, logger, 'info')
        except Exception:
            info_list = None

    if info_list is None:
        extract_partial = partial(_extractDicom_impl, slice_counts=slice_counts,
                                  debug_level=cfg.debug or 0)
        info_list = run_function(
            logger, extract_partial, dicom_files,
            Parallel=cfg.parallel, P_type='hybrid', N_CPUS=cfg.n_cpus,
        )
        try:
            save_checkpoint(cfg, logger, 'info', info_list)
        except Exception:
            pass

    Data_table = pd.DataFrame(info_list)

    # Write Data_table to CSV atomically to prevent partial writes
    out_path = os.path.join(save_dir, out_name)
    tmp_out = out_path + '.tmp'
    try:
        Data_table.to_csv(tmp_out, index=False)
        os.replace(tmp_out, out_path)
    except Exception as e:
        logger.error(f'Failed to write output CSV {out_path}: {e}')
    logger.info(f'DICOM information extraction completed and saved to {out_name}')
    # Removing checkpoint files after successful completion
    clear_checkpoint_files = ['dirs', 'dicom_files', 'info', 'scan_and_select']
    for chk in clear_checkpoint_files:
        chk_path = os.path.join(_ensure_checkpoint_dir(cfg), f'{chk}.pkl')
        if os.path.exists(chk_path):
            try:
                os.remove(chk_path)
                logger.info(f'Removed checkpoint file: {chk_path}')
            except Exception as e:
                logger.error(f'Error removing checkpoint file {chk_path}: {e}')

    memtrack.stop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    cfg = build_config()
    logger = create_logger(cfg)

    # Start the profiler if enabled
    if cfg.profile:
        import yappi
        logger.info('Profiling enabled')
        yappi.start()
        logger.info('Starting main function')

    # Check if running in single directory mode (HPC array job)
    if cfg.dir_idx is None:
        # Normal execution
        main(cfg, logger)

    else:
        assert os.path.exists(cfg.dir_list), f'Directory list file {cfg.dir_list} does not exist'

        tmp_save_dir = os.path.join(cfg.save_dir, 'tmp/')
        os.makedirs(tmp_save_dir, exist_ok=True)

        with open(cfg.dir_list, 'rb') as f:
            dirs = pickle.load(f)

        selected_dir = dirs[cfg.dir_idx]
        cfg.scan_dir = selected_dir
        cfg.save_dir = tmp_save_dir
        logger.info(f'Processing single directory: {cfg.dir_idx}')

        # Run main for this specific directory
        main(cfg, logger, out_name=f'Data_table_{cfg.dir_idx}.csv')

        # Sentinel: every job writes a done-marker after its work completes.
        sentinel_base = os.path.join(tmp_save_dir, '.done')
        sentinel_path = f'{sentinel_base}.{cfg.dir_idx}'
        marker_lock = f'{sentinel_base}.lock'
        if not os.path.exists(sentinel_path):
            with open(sentinel_path, 'w') as f:
                f.write(time.strftime('%Y-%m-%dT%H:%M:%S'))
            logger.info(f'HPC sentinel {cfg.dir_idx} written')

        # If this is the last job in the array, compile all results
        if cfg.dir_idx == len(dirs) - 1:
            logger.info('Last script, compiling results')

            all_markers = all(
                os.path.exists(f'{sentinel_base}.{i}') for i in range(len(dirs))
            )
            max_wait = len(dirs) * 60
            waited = 0

            while not all_markers and waited < max_wait:
                logger.info(
                    f'Waiting for HPC workers ({waited}s of {max_wait}s max)')
                time.sleep(5)
                waited += 5
                all_markers = all(
                    os.path.exists(f'{sentinel_base}.{i}') for i in range(len(dirs))
                )

            if not all_markers:
                logger.error(
                    f'HPC compile timeout after {max_wait}s -- not all workers '
                    f'completed. Skipping compile for dir_idx={cfg.dir_idx}')
                # Finalize profiler if needed and exit gracefully
                if cfg.profile:
                    yappi.stop()
                    profile_output_path = os.path.join(_ensure_profile_dir(cfg), 'step01_profile.yappi')
                    yappi.get_func_stats().save(profile_output_path, type='pstat')
                sys.exit(0)

            # File-lock so only one job runs the compile step
            try:
                lock_fd = open(marker_lock, 'w')
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            except Exception as e:
                logger.error(f'Failed to acquire compile lock: {e}')
                if cfg.profile:
                    yappi.stop()
                    profile_output_path = os.path.join(_ensure_profile_dir(cfg), 'step01_profile.yappi')
                    yappi.get_func_stats().save(profile_output_path, type='pstat')
                sys.exit(1)

            tables = [t for t in os.listdir(tmp_save_dir) if t.endswith('.csv')]
            logger.info(f'All workers done, compiling {len(tables)} tables')
            tables_to_concat = []
            for t in tables:
                try:
                    tables_to_concat.append(pd.read_csv(os.path.join(tmp_save_dir, t)))
                except pd.errors.EmptyDataError:
                    logger.warning(f'{t} is empty, skipping')
                except Exception as e:
                    logger.error(f'Error compiling {t}: {e}')
                    break
            combined = pd.concat(tables_to_concat, ignore_index=True) if tables_to_concat else pd.DataFrame()

            final_save_dir = os.path.dirname(tmp_save_dir)
            combined.to_csv(os.path.join(final_save_dir, 'Data_table.csv'), index=False)
            logger.info(f'Compiled results saved to {os.path.join(final_save_dir, "Data_table.csv")}')
            try:
                subprocess.run(['rm', '-r', tmp_save_dir], check=True)
                logger.info(f'Deleted temporary directory {tmp_save_dir}')
            except Exception as e:
                logger.error(f'Error deleting temporary directory {tmp_save_dir}: {e}')
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                lock_fd.close()

    # Finalize the profiler if enabled
    if cfg.profile:
        logger.info('Main function completed')
        yappi.stop()
        profile_output_path = os.path.join(_ensure_profile_dir(cfg), 'step01_profile.yappi')
        logger.info(f'Writing profile results to {profile_output_path}')
        yappi.get_func_stats().save(profile_output_path, type='pstat')
        logger.info(f'Profile results saved to {profile_output_path}')


# ------ End of file ------