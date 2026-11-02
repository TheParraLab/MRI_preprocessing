#!/usr/bin/env python3
"""sidecar_pull_forward.py — materialize the post-RAS sidecar state for
existing pipeline data (pull-forward backfill).

BACKGROUND
----------
Timing provenance now travels with the scan in the NIfTI JSON sidecars:
  03 stamps them (Pipeline_Stamp v3: major, scan_dur_us, trigger_ms, ...),
  04 renames them to the post-RAS index (filename == Pipeline_Stamp.major
     == the RAS/coreg stem; prev_major preserved),
  05 carries them into the coreg dir,
  06 reads timing from them (CSV table is a per-session fallback only).

Data processed BEFORE 04/05 gained sidecar propagation has sidecars only
in the NIFTI dir, under the PRE-RAS stems.  This script materializes the
exact state a 04+05 run with sidecar handling would have produced, for
every session that already has coreg volumes, so 06 can go
sidecar-primary immediately:

  NIFTI/{P}.json --(rename + stamp)--> RAS/{M}.json (only if the RAS
  session dir still exists; never created)
  RAS logic mirrored into  COREG/{M}.json   (always written if absent)

SHIFT LOGIC (mirrors 04_saveRAS.py exactly)
-------------------------------------------
  no_pre_scan = ('00' not among the NIFTI stems)
  00/00a disambiguation (both present): keep the one whose
      SeriesDescription contains 'FS' (04 aborts the session if neither
      does; same here).
  post-stem M = pre-stem P with the leading digits decremented by 1 when
      no_pre_scan (suffix preserved: '01a' -> '00a'), else P.
  M == '00a'  ->  '00'   (the 00a->00 merge, incl. decremented '01a').

SAFETY
------
  - Idempotent: an existing {M}.json is NEVER overwritten (re-run safe;
    partial prior backfills are completed, not clobbered).
  - Merge-safe stamp update: Pipeline_Stamp.major set to the post-RAS
    index, prior value kept as prev_major; every other field (incl. the
    10/31 shift-fix provenance ras_major/table_major/shifted/fixed and
    the v3 trigger fields) is preserved byte-for-byte through the JSON
    round trip.
  - Writes only where a coreg volume {M}_RAS.nii(.gz) exists (06 pairs
    sidecars to volumes by stem; a sidecar without a volume is inert).
  - Atomic writes (tmp + os.replace).  Stdlib only.
"""
import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime

STAMP_NOTE = 'pull-forward-backfill-20261101'


def nifti_stem(name):
    """'01_RAS.nii.gz' -> '01'  (same semantics as toolbox.nifti_stem)."""
    stem = os.path.basename(name)
    for ext in ('.nii.gz', '.nii'):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    return stem.rsplit('_RAS', 1)[0]


def shift_stem(stem, no_pre_scan):
    """Pre-RAS stem -> post-RAS stem, mirroring 04's _shift + 00a merge.

    Returns (post_stem, ok).  ok=False for a degenerate decrement
    (leading digits were '0' with no pre-scan: 04 would emit a negative
    index — impossible in practice; reported, never written).
    """
    if not no_pre_scan:
        out = stem
    else:
        m = re.match(r'^(\d+)([a-z]?)$', stem)
        if not m:
            return stem, True  # non-numeric: 04 passes through unchanged
        new_num = int(m.group(1)) - 1
        if new_num < 0:
            return None, False
        out = f'{new_num:02d}{m.group(2)}'
    if out == '00a':
        out = '00'
    return out, True


def disambiguate_zero(nifti_session, stems):
    """00/00a disambiguation exactly as 04 does it.

    Returns (stems_to_process, status): status in
      'ok' | 'abort' (no FS in either, 04 aborts the session) | 'drop00a'
      | 'drop00' | 'none'
    """
    if not ({'00', '00a'} <= set(stems)):
        return stems, 'none'
    def desc(s):
        try:
            with open(os.path.join(nifti_session, f'{s}.json'), 'r') as fh:
                return json.load(fh).get('SeriesDescription', '')
        except (OSError, ValueError):
            return ''
    d00, d00a = desc('00'), desc('00a')
    if 'FS' in d00:
        return [s for s in stems if s != '00a'], 'drop00a'
    if 'FS' in d00a:
        return [s for s in stems if s != '00'], 'drop00'
    return [], 'abort'


def stamped(sidecar, pre_stem, post_stem):
    """Return the sidecar dict with Pipeline_Stamp.major == post_stem.

    Merge-safe: prev_major set only when the major actually changes; all
    other fields preserved.
    """
    side = json.loads(json.dumps(sidecar))  # deep copy
    stamp = side.get('Pipeline_Stamp')
    if isinstance(stamp, dict):
        cur = stamp.get('major')
        if cur != post_stem:
            stamp['major'] = post_stem
            stamp['prev_major'] = cur if cur is not None else pre_stem
    return side


def atomic_write_json(dst, obj):
    tmp = dst + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def backfill_session(sid, nifti_root, ras_root, coreg_root, dry_run):
    """Pull one session's sidecars forward. Returns a counts dict."""
    c = dict(ras_written=0, coreg_written=0, existing=0, missing_src=0,
             bad_json=0, no_coreg=0)
    coreg_session = os.path.join(coreg_root, sid)
    coreg_stems = {nifti_stem(f) for f in os.listdir(coreg_session)
                   if f.endswith(('.nii', '.nii.gz')) and '_RAS' in f}
    if not coreg_stems:
        return c
    nifti_session = os.path.join(nifti_root, sid)
    if not os.path.isdir(nifti_session):
        c['missing_src'] = len(coreg_stems)
        return c
    nifti_stems = sorted({nifti_stem(f) for f in os.listdir(nifti_session)
                          if f.endswith(('.nii', '.nii.gz'))})
    no_pre = '00' not in nifti_stems
    stems, status = disambiguate_zero(nifti_session, nifti_stems)
    if status == 'abort':
        c['bad_json'] += 1  # session-level abort (no FS in 00/00a)
        return c
    ras_session = os.path.join(ras_root, sid)
    for p in stems:
        m, ok = shift_stem(p, no_pre)
        if not ok:
            c['bad_json'] += 1
            print(f'  !! {sid}: degenerate decrement for {p} (no pre-scan)')
            continue
        if m not in coreg_stems:
            c['no_coreg'] += 1
            continue
        src = os.path.join(nifti_session, f'{p}.json')
        if not os.path.exists(src):
            c['missing_src'] += 1
            continue
        try:
            with open(src, 'r') as fh:
                side = json.load(fh)
        except (OSError, ValueError):
            c['bad_json'] += 1
            continue
        obj = stamped(side, p, m)
        # RAS: only where the session dir still exists (05 --prune removed
        # it for completed sessions; do not recreate pruned dirs).
        if os.path.isdir(ras_session):
            rdst = os.path.join(ras_session, f'{m}.json')
            if os.path.exists(rdst):
                c['existing'] += 1
            else:
                c['ras_written'] += 1
                if not dry_run:
                    atomic_write_json(rdst, obj)
        cdst = os.path.join(coreg_session, f'{m}.json')
        if os.path.exists(cdst):
            c['existing'] += 1
        else:
            c['coreg_written'] += 1
            if not dry_run:
                atomic_write_json(cdst, obj)
    return c


def main():
    ap = argparse.ArgumentParser(description='Materialize post-RAS sidecar '
                                               'state for existing data')
    ap.add_argument('--cohort', required=True, choices=['Benign', 'Malignant'])
    ap.add_argument('--nifti', required=True, help='NIFTI root (per-session subdirs)')
    ap.add_argument('--ras', required=True, help='RAS root')
    ap.add_argument('--coreg', required=True, help='COREG root')
    ap.add_argument('--sessions', default=None,
                    help='comma-separated session ids (default: all with coreg volumes)')
    ap.add_argument('--dry-run', action='store_true',
                    help='count only; write nothing')
    ap.add_argument('--max', type=int, default=None,
                    help='process at most N sessions (for spot checks)')
    args = ap.parse_args()

    started = datetime.now().isoformat(timespec='seconds')
    print(f'pull-forward backfill | {args.cohort} | {started}'
          f'{" | DRY-RUN" if args.dry_run else ""}')
    print(f'  nifti: {args.nifti}\n  ras:   {args.ras}\n  coreg: {args.coreg}')

    if args.sessions:
        sessions = [s.strip() for s in args.sessions.split(',') if s.strip()]
    else:
        sessions = sorted(d for d in os.listdir(args.coreg)
                          if os.path.isdir(os.path.join(args.coreg, d)))
    if args.max:
        sessions = sessions[:args.max]
    print(f'  sessions: {len(sessions)}')

    tot = dict.fromkeys(['ras_written', 'coreg_written', 'existing',
                         'missing_src', 'bad_json', 'no_coreg'], 0)
    per_session = []
    for i, sid in enumerate(sessions, 1):
        c = backfill_session(sid, args.nifti, args.ras, args.coreg, args.dry_run)
        for k in tot:
            tot[k] += c[k]
        per_session.append((sid, c))
        if i % 200 == 0:
            print(f'  ... {i}/{len(sessions)} | ras={tot["ras_written"]} '
                  f'coreg={tot["coreg_written"]} existing={tot["existing"]} '
                  f'missing_src={tot["missing_src"]}')

    print(f'  done | sessions={len(sessions)}')
    for k in tot:
        print(f'    {k:14s}: {tot[k]}')
    # Sessions where a coreg volume has no sidecar source — the ones 06
    # will take via CSV fallback.  Dump the full list for review.
    flagged = [(s, c) for s, c in per_session
               if c['missing_src'] or c['bad_json']]
    if flagged:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           f'pull_forward_flagged_{args.cohort}.txt')
        if not args.dry_run:
            with open(out, 'w') as fh:
                for s, c in flagged:
                    fh.write(f'{s} | {json.dumps(c)}\n')
            print(f'  flagged list: {out} ({len(flagged)} sessions)')
    print(f'finished | {datetime.now().isoformat(timespec="seconds")} '
          f'(elapsed {datetime.now() - datetime.fromisoformat(started)})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
