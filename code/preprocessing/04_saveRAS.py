import os
import re
import glob
import argparse
import fcntl
import pickle
import json
import random
import signal
import numpy as np
import nibabel as nib
from multiprocessing import cpu_count, Event
# Custom Imports
from toolbox import run_function, get_logger, get_log_dir, resolve_dir, nifti_stem, is_nifti_file, glob_nifti
stop_flag = Event()


def _check_stop():
    if stop_flag.is_set():
        raise KeyboardInterrupt('Shutdown requested')

# Define command line arguments
parser = argparse.ArgumentParser(description='Convert Nifti files to RAS orientation')
parser.add_argument('--scan_dir', type=str, default=None, help='Directory containing scans to process (default: $NIFTI_DIR or /FL_system/data/nifti/)')
parser.add_argument('--save_dir', type=str, default=None, help='Directory to save the output (default: $RAS_DIR or /FL_system/data/RAS/)')
parser.add_argument('--dir_idx', type=int, required=False, help='Index of the directory to process')
parser.add_argument('--dir_list', type=str, default='list.txt', help='List of directories to process')
parser.add_argument('--multi', action='store_true', help='Run with multiprocessing enabled')
parser.add_argument('--profile', action='store_true', help='Run with profiler enabled')
parser.add_argument('--test', nargs='?', type=int, const=10, help='Run in test mode, limit the number of directories to process')
parser.add_argument('--test_stop', action='store_true', help='Randomly trip the disk space checker to simulate low disk space')
parser.add_argument(
    '--ids_file', type=str, default=None,
    help='CSV/txt file containing one ID per line. If provided, only process directories whose name appears in this file.'
)
args = parser.parse_args()
args.scan_dir = resolve_dir(args.scan_dir, 'NIFTI_DIR', '/FL_system/data/nifti/')
args.save_dir = resolve_dir(args.save_dir, 'RAS_DIR', '/FL_system/data/RAS/')
# Get script name
script_name = os.path.basename(__file__).split('.')[0]

# Centralised log directory — resolves to /deployment/logs inside containers
# (bound mount) or <repo>/logs for local/manual runs. See toolbox.get_log_dir().
LOG_DIR = get_log_dir()

# Other global variables
LOAD_DIR = args.scan_dir #'/FL_system/data/nifti/'
SAVE_DIR = args.save_dir #'/FL_system/data/RAS/'
TEST = args.test is not None # If True, the script will run with a limited number of directories
if TEST:
    N_TEST = args.test
PARALLEL = args.multi # If True, the script will run with multiprocessing enabled
DISK_SPACE_THRESHOLD = 10 * 1024 * 1024 * 1024  # 100 GB
#PROGRESS = False
LOGGER = get_logger(script_name, LOG_DIR)

#### Preprocessing | Step 4: Save RAS Nifti Files ####
# This script is for taking the semi-processed nifti files and saving them into RAS
#
# This script utilizes the nibabel library to convert the nifti files to RAS orientation
# It requires the nifti files to be present in the LOAD_DIR directory, this is produced in the previous step

def set_flag(flag: str, dir: str, justification: str = 'unspecified'):
    """Set a flag in the specified directory."""
    dir = os.path.join(dir, '.flag')
    if not os.path.exists(dir):
        os.mkdir(dir)
    with open(f'{dir}/{flag}.txt', 'w') as f:
        f.write(justification)
    LOGGER.warning(f'################################ Set flag: {flag} in {dir}')

def check_flag(flag: str, directory: str) -> bool:
    """Check if the flag exists in the specified directory."""
    flag_dir = os.path.join(directory, '.flag')
    LOGGER.debug(f'Checking flag: {flag} in {flag_dir}')
    if not os.path.exists(flag_dir):
        return False
    return os.path.exists(f'{flag_dir}/{flag}.txt')

def clear_flag(flag: str, dir: str):
    """Clear the flag in the specified directory."""
    dir = os.path.join(dir, '.flag')
    if not os.path.exists(dir):
        return
    if os.path.exists(f'{dir}/{flag}.txt'):
        os.remove(f'{dir}/{flag}.txt')
        LOGGER.warning(f'Cleared flag: {flag} in {dir}')
    else:
        LOGGER.warning(f'Flag: {flag} does not exist in {dir}')

def check_source_files(source_path: str) -> bool:
    """Check if the source path file exists contains files."""
    return (len(glob.glob(f'{source_path}/*')) > 0) or (len(glob.glob(f'{source_path}/*/*')) > 0)

def check_disk_space(directory: str) -> bool:
    """Check if there is enough disk space available."""
    if args.test_stop and random.random() < 0.1:
        LOGGER.warning('Simulating low disk space condition for testing')
        return False
    statvfs = os.statvfs(directory)
    available_space = statvfs.f_frsize * statvfs.f_bavail
    if available_space < DISK_SPACE_THRESHOLD*2:
        LOGGER.debug(f'Available space: {available_space}')
    return available_space > DISK_SPACE_THRESHOLD

def update_progress(name: str, value: str|list, dir: str):
    """Acquire lock for the target file and add a line for the current value"""
    dir = os.path.join(dir, '.progress')
    if not os.path.exists(dir):
        os.makedirs(dir)
        LOGGER.debug(f'Created directory: {dir}')
    file_path = os.path.join(dir, f'{name}.txt')
    LOGGER.debug(f'Obtaining lock for {file_path}')
    with open(file_path, 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        LOGGER.debug(f'Lock acquired for {file_path}')
        try:
            if isinstance(value, list):
                for val in value:
                    f.write(f'{str(val)}\n')
            elif isinstance(value, str):
                f.write(f'{str(value)}\n')
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)  # Explicitly release the lock
            LOGGER.debug(f'Lock explicitly released for {file_path}')

def check_progress(name: str, value: str, dir: str) -> bool:
    """Check if the value is already in the progress file"""
    dir = os.path.join(dir, '.progress')
    if not os.path.exists(dir):
        os.makedirs(dir)
        LOGGER.debug(f'Created directory: {dir}')
        return False
    file_path = os.path.join(dir, f'{name}.txt')
    if not os.path.exists(file_path):
        return False
    with open(file_path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.strip() == value:
            return True
    return False

def compile_progress(name: str, dir: str):
    """Compile the progress file"""
    dir = os.path.join(dir, '.progress')
    files = glob.glob(f'{dir}/{name}*')
    if len(files) == 0:
        LOGGER.debug(f'No progress files found in {dir}')
        return
    file_path = os.path.join(dir, f'{name}.txt')
    for file in files:
        if file == file_path:
            continue
        with open(file, 'r') as f:
            lines = f.readlines()
        with open(file_path, 'a') as f:
            for line in lines:
                if line.strip() != '':
                    f.write(line)
        os.remove(file)
    LOGGER.debug(f'Compiled progress file: {file_path}')


def _carry_sidecar(load_dir, save_dir, src_stem, dst_stem):
    """Carry the session sidecar into the RAS dir under the post-RAS stem.

    04 is the only stage that renumbers scans (no-pre-scan decrement,
    00a->00 merge, 01-gap compaction), so the sidecar's reality is updated HERE: the file is
    written as {dst_stem}.json (the filename is canonically the Major
    value) and Pipeline_Stamp.major is set to the post-RAS index, with the
    prior value preserved as prev_major.  Merge-safe: all other fields —
    incl. the 10/31 shift-fix provenance (ras_major, table_major, shifted,
    fixed, tol_sec) and the v3 trigger fields — are preserved.  Idempotent:
    an existing {dst_stem}.json is never overwritten (resume-safe; the
    pull-forward backfill may have already materialized it).  A missing or
    unreadable sidecar is skipped: volumes are never gated on sidecar
    availability.  Writes are atomic (tmp + os.replace).
    """
    sid = os.path.basename(load_dir)
    src = os.path.join(load_dir, f'{src_stem}.json')
    dst = os.path.join(save_dir, f'{dst_stem}.json')
    if not os.path.exists(src) or os.path.exists(dst):
        return
    try:
        with open(src, 'r') as fh:
            side = json.load(fh)
    except (OSError, ValueError) as e:
        LOGGER.warning(f'{sid} | sidecar {src_stem}.json unreadable ({e}); not carried')
        return
    stamp = side.get('Pipeline_Stamp')
    if isinstance(stamp, dict):
        cur = stamp.get('major')
        if cur != dst_stem:
            stamp['major'] = dst_stem
            stamp['prev_major'] = cur if cur is not None else src_stem
    tmp = dst + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(side, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def RAS_convert(dir: str, save_path=SAVE_DIR):
    # This function converts all nifti files in the input directory to RAS orientation
    # It saves the RAS files in the output directory

    _check_stop()
    if check_flag(script_name, LOG_DIR):
        LOGGER.warning(f'Flag {script_name} is set, exiting...')
        return
    if check_progress(script_name, dir.split(os.sep)[-1], dir=LOG_DIR):
        LOGGER.warning(f'{dir} is present in progress file, skipping...')
        return
    if not check_source_files(dir):
        LOGGER.warning(f'No source files found in {dir}, saving stop flag and exiting...')
        update_progress(f'04_missing', dir.split(os.sep)[-1], dir=LOG_DIR)
        return
    if not check_disk_space(SAVE_DIR):
        LOGGER.warning(f'Not enough disk space in {SAVE_DIR}, saving stop flag and exiting...')
        set_flag(script_name, dir=LOG_DIR)
        return
    
    
    Fils = glob_nifti(dir, '*')
    LOGGER.debug(f'{dir} | Found {len(Fils)} files')
    Fils = [os.path.basename(f) for f in sorted(Fils)]
    save_path = os.path.join(save_path, dir.split(os.sep)[-1])
    if not os.path.exists(save_path):
        os.mkdir(save_path)
    Fils_out = [nifti_stem(os.path.basename(f)) for f in glob.glob(f'{save_path}/*_RAS.nii') + glob.glob(f'{save_path}/*_RAS.nii.gz')]
    LOGGER.debug(f'{dir} | Found {len(Fils_out)} files in {save_path}')

    no_pre_scan = not any(nifti_stem(f) == '00' for f in Fils)
    if no_pre_scan:
        LOGGER.warning(f'{dir} | Pre-scan 00 missing, decrementing all file numbers by 1')

    _zero_files = [f for f in Fils if nifti_stem(f) in ('00', '00a')]
    if '00a' in [nifti_stem(f) for f in _zero_files] and '00' in [nifti_stem(f) for f in _zero_files]:
        f_00   = next(f for f in _zero_files if nifti_stem(f) == '00')
        f_00a  = next(f for f in _zero_files if nifti_stem(f) == '00a')
        desc_00  = json.load(open(os.path.join(dir, '00.json'), 'r'))['SeriesDescription']
        desc_00a = json.load(open(os.path.join(dir, '00a.json'), 'r'))['SeriesDescription']
        if 'FS' in desc_00:
            Fils.remove(f_00a)
            LOGGER.debug(f'{dir} | FS in 00; dropping 00a')
        elif 'FS' in desc_00a:
            Fils.remove(f_00)
            LOGGER.debug(f'{dir} | FS in 00a; dropping 00')
        else:
            LOGGER.error(f'{dir} | No FS in 00 or 00a. Aborting session.')
            return
    # (no other changes; 00a detection is now extension-agnostic)

    # Contiguity audit (Option A, 2026-11-12): with an effective 00 present,
    # the only layouts this stage accepts are contiguous 00..N, or the known
    # renumber signature 00 + 02..N (the transfer sweep renamed the
    # pre-contrast 01 to 00, leaving a hole at 01).  The signature is
    # compacted down (02..N -> 01..N-1); any other gap pattern is a real loss
    # or unknown layout and aborts loudly instead of passing through —
    # downstream 05/06 would otherwise degrade silently (coreg reference
    # shifts to the second dynamic, slope1 fit over a stretched interval).
    # The surviving 00/00a pair member counts as '00' (the loop remaps
    # 00a -> 00); other suffix stems are excluded from the audit.  The
    # no-pre-scan decrement path is untouched.
    compact_gap = False
    eff_stems = sorted({'00' if nifti_stem(f) in ('00', '00a') else nifti_stem(f)
                        for f in Fils
                        if nifti_stem(f) in ('00', '00a')
                        or re.fullmatch(r'\d+', nifti_stem(f))})
    if len(eff_stems) >= 2 and '00' in eff_stems:
        if '01' in eff_stems:
            if eff_stems != [f'{i:02d}' for i in range(len(eff_stems))]:
                LOGGER.error(f'{dir} | Non-contiguous numeric stems {eff_stems}; refusing to renumber. Aborting session.')
                return
        elif eff_stems[1:] != [f'{i:02d}' for i in range(2, int(eff_stems[-1]) + 1)]:
            LOGGER.error(f'{dir} | Non-contiguous numeric stems {eff_stems} (00 present, 01 missing, remainder not contiguous from 02); refusing to renumber. Aborting session.')
            return
        else:
            compact_gap = True
            LOGGER.warning(f'{dir} | 01 missing (renumber signature 00+02..N), compacting 02..{eff_stems[-1]} down by 1')

    def _shift(niiname):
        if not no_pre_scan and not compact_gap:
            return niiname
        stem_base = nifti_stem(niiname)
        m = re.match(r'^(\d+)([a-z]?)$', stem_base)
        if m:
            if compact_gap and int(m.group(1)) < 2:
                return niiname  # 00 is the anchor; only 02..N move
            new_num = int(m.group(1)) - 1
            suffix  = m.group(2) or ''
            # Re-attach the original extension by finding it on the input name
            ext = niiname[len(stem_base):]
            if not ext:
                ext = '.nii.gz'
            nr = f'{new_num:02d}{suffix}{ext}'
            reason = 'pre-scan missing' if no_pre_scan else '01 missing (renumber signature)'
            LOGGER.warning(f'{dir} | Renaming {niiname} → {nr} ({reason})')
            return nr
        return niiname

    for ii in Fils:
        _check_stop()
        shifted = _shift(ii)
        # _shift returns the input unchanged when no renumbering applies,
        # so `shifted` is the post-renumber name in all three layouts
        # (identity, no-pre-scan decrement, gap compaction).
        out_stem = nifti_stem(shifted)
        if out_stem == '00a':
            out_stem = '00'
        LOGGER.debug(f'{dir} | Checking if {shifted} is in {Fils_out}...')

        if nifti_stem(shifted) in Fils_out:
            LOGGER.warning(f'{dir} | {ii} | Already processed, skipping')
            # Sidecar carry is idempotent: the volume may predate sidecar
            # propagation (or the pull-forward backfill already wrote it).
            _carry_sidecar(dir, save_path, nifti_stem(ii), out_stem)
            continue
        LOGGER.debug(f'{dir} | {ii} | Not processed, converting to RAS')
        # Load the Nifti file
        img = nib.load(os.path.join(dir, ii))
        data = img.get_fdata()
        aff = img.affine

        # Get the orientations
        new_ornt = nib.orientations.axcodes2ornt('RAS')
        old_ornt = nib.orientations.io_orientation(aff)

        # Get the transformation matrix to convert to the new orientation
        transform = nib.orientations.ornt_transform(old_ornt, new_ornt)

        # Apply the transformation to the data and the affine
        ras_data = nib.orientations.apply_orientation(data, transform)
        
        # Create a square transformation matrix
        square_transform = np.eye(3)
        for _ , (axis, direction) in enumerate(transform):
            square_transform[int(axis), :] = 0
            square_transform[int(axis), int(axis)] = direction

        # Apply the transformation to the rotation and scaling part of the affine
        ras_affine = aff.copy()
        ras_affine[:3, :3] = np.dot(aff[:3, :3], np.linalg.inv(square_transform))

        # Update the translation part of the affine
        ras_affine[:3, 3] = (np.array(ras_data.shape) - 1) / 2.0 - np.dot(ras_affine[:3, :3], (np.array(data.shape) - 1) / 2.0)
    
        # Create a new Nifti1Image with the RAS data and updated affine
        ras_img = nib.Nifti1Image(ras_data, ras_affine)
        out_name = f'{out_stem}_RAS.nii.gz'
        nib.save(ras_img, os.path.join(save_path, out_name))
        LOGGER.debug(f'{dir} | Saving: {os.path.join(save_path,out_name)}')

        # Sidecar: carry the timing provenance into the RAS dir under the
        # post-RAS stem (renamed + Pipeline_Stamp.major updated when this
        # stage renumbered the scan).
        _carry_sidecar(dir, save_path, nifti_stem(ii), out_stem)
    if args.dir_idx is not None:
        progress_name = f'{script_name}_{args.dir_idx}'
    else:
        progress_name = f'{script_name}'
    update_progress(progress_name, dir.split(os.sep)[-1], dir=LOG_DIR)
    return 'completed'


def handle_keyboard_interrupt(signum, frame):
    LOGGER.info('[SIGINT] Keyboard interrupt received. In-flight sessions will complete, queued ones cancelled...')
    raise KeyboardInterrupt('Interrupted')


if __name__ == '__main__':
    signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    signal.signal(signal.SIGTERM, handle_keyboard_interrupt)
    LOGGER.info('Starting saveRAS: Step 04')
    LOGGER.info(f'LOAD_DIR: {LOAD_DIR}')
    LOGGER.info(f'SAVE_DIR: {SAVE_DIR}')
    LOGGER.info(f'PARALLEL: {PARALLEL}')
    if TEST:
        LOGGER.info(f'TEST: {TEST}')
        LOGGER.info(f'N_TEST: {N_TEST}')

    if not os.path.exists(SAVE_DIR):
        try:
            os.mkdir(SAVE_DIR)
            LOGGER.info(f'Created directory: {SAVE_DIR}')
        except Exception as e:
            LOGGER.error(f'Error creating directory {SAVE_DIR}: {e}')
    
    # Get IDs to process if file specified
    ids_to_process = None
    if args.ids_file is not None:
        with open(args.ids_file, 'r') as f:
            ids_to_process = set(line.strip() for line in f if line.strip())
        LOGGER.info(f'Loaded {len(ids_to_process)} IDs from {args.ids_file}')

    # If not running on an HPC
    if args.dir_idx is None:
        Dirs = glob.glob(f'{LOAD_DIR}*')
        if ids_to_process is not None:
            Dirs = [d for d in Dirs if os.path.basename(d) in ids_to_process]
            LOGGER.info(f'Filtered to {len(Dirs)} directories matching IDs')
        if TEST:
            Dirs = random.sample(Dirs, min(N_TEST, len(Dirs)))
        try:
            run_function(LOGGER, RAS_convert, Dirs, Parallel=PARALLEL, save_path=SAVE_DIR, P_type='process', P_role='io', stop_flag=stop_flag)
        except KeyboardInterrupt:
            LOGGER.info('Interrupted. Progress files and completed directories are safe to resume.')
            compile_progress(script_name, dir=LOG_DIR)
            raise
    else:
        assert os.path.exists(args.dir_list), f'Directory list file {args.dir_list} does not exist'
        with open(args.dir_list, 'rb') as f:
            Dirs = pickle.load(f)
        Dir = Dirs[args.dir_idx]
        if type(Dir) == str:
            LOGGER.debug(f'Converting Dir to list: {Dir}')
            Dir = [Dir]
        LOGGER.info(f'Processing index {args.dir_idx} of {len(Dirs)}: {Dir}')
        try:
            run_function(LOGGER, RAS_convert, Dir, Parallel=PARALLEL, save_path=SAVE_DIR, P_type='process', P_role='io', stop_flag=stop_flag)
        except KeyboardInterrupt:
            LOGGER.info('Interrupted. Progress files and completed directories are safe to resume.')
            compile_progress(script_name, dir=LOG_DIR)
            raise

    if args.dir_idx is None or args.dir_idx == len(Dirs) - 1:
        LOGGER.info('Compiling progress file')
        compile_progress(script_name, dir=LOG_DIR)

    LOGGER.info('Completed saveRAS: Step 04')
    LOGGER.info('All files saved to RAS directory')
    LOGGER.info('Exiting saveRAS: Step 04')
