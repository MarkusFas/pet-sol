#!/usr/bin/env python3
"""
Drop duplicate/overlapping frames from a LAMMPS text dump trajectory.

Restarting a run from a restart file typically re-dumps some frames
that were already written before the restart (e.g. run wrote up to
step 1000, crashed, restarted from the step-800 restart file, then
re-wrote 800, 850, ... 1000, 1050, ...). This leaves the concatenated
.lammpstrj with a non-monotonic TIMESTEP sequence and duplicated/
overlapping frames.

A single pass finds every frame's byte range and TIMESTEP; kept frames
are then copied byte-for-byte from input to output -- no reparsing of
atom data, so per-atom columns, units and number formatting are
preserved exactly, and it's fast even on very large dump files.

Overlap resolution (--keep, default "last"):
    last   Whenever a TIMESTEP <= the last KEPT timestep is seen, walk
           back and drop the previously kept frames that are now
           superseded, then keep the new one. This keeps the frames
           written by the LATEST leg of the run for any overlapping
           region -- the standard choice after a crash/restart, since
           the final leg is what leads continuously into the rest of
           the trajectory.
    first  Keep the first time each TIMESTEP is reached and ignore any
           later frame whose TIMESTEP doesn't strictly exceed the max
           kept so far. Use this if a later leg is the one you don't
           trust (e.g. an accidental double-dump / re-run appended
           frames you want to ignore).

Usage:
    python dedup_lammpstrj.py input.lammpstrj output.lammpstrj
    python dedup_lammpstrj.py input.lammpstrj output.lammpstrj --keep first
    python dedup_lammpstrj.py input.lammpstrj output.lammpstrj --no-verify
    python dedup_lammpstrj.py input.lammpstrj output.lammpstrj --skip-existing
"""

import argparse
import os
import sys
from pathlib import Path

TIMESTEP_MARKER = b"ITEM: TIMESTEP"


# --------------------------------------------------------------------------
# Pass 1: scan the file once for frame byte ranges + timesteps
# --------------------------------------------------------------------------

def scan_frames(path):
    """Return a list of dicts {timestep, start, end} in file order.
    start/end are byte offsets: [start, end) is the exact slice of the
    file for that frame, starting at its 'ITEM: TIMESTEP' line."""
    frames = []
    with open(path, "rb") as f:
        pos = f.tell()
        line = f.readline()
        while line:
            if TIMESTEP_MARKER in line:
                start = pos
                ts_line = f.readline()
                try:
                    timestep = int(ts_line.split()[0])
                except (IndexError, ValueError) as exc:
                    raise RuntimeError(
                        f"Malformed dump: couldn't parse TIMESTEP value after "
                        f"byte offset {start} (got {ts_line!r})") from exc
                frames.append({"timestep": timestep, "start": start})
            pos = f.tell()
            line = f.readline()
        file_size = f.tell()

    for i in range(len(frames) - 1):
        frames[i]["end"] = frames[i + 1]["start"]
    if frames:
        frames[-1]["end"] = file_size
    return frames


# --------------------------------------------------------------------------
# Overlap resolution
# --------------------------------------------------------------------------

def resolve_keep_last(frames):
    """Monotonic-stack resolution: on any timestep <= the last kept one,
    pop back through the kept list dropping superseded frames, then
    keep the new frame. Returns indices into `frames`, in file order."""
    keep_stack = []
    for i, fr in enumerate(frames):
        ts = fr["timestep"]
        while keep_stack and frames[keep_stack[-1]]["timestep"] >= ts:
            keep_stack.pop()
        keep_stack.append(i)
    return keep_stack


def resolve_keep_first(frames):
    """Forward filter: keep a frame only if its timestep strictly
    exceeds the max timestep kept so far."""
    keep = []
    last_ts = None
    for i, fr in enumerate(frames):
        ts = fr["timestep"]
        if last_ts is None or ts > last_ts:
            keep.append(i)
            last_ts = ts
    return keep


RESOLVERS = {"last": resolve_keep_last, "first": resolve_keep_first}


# --------------------------------------------------------------------------
# Pass 2: copy the kept byte ranges to the output file
# --------------------------------------------------------------------------

def write_kept_frames(input_path, output_path, frames, keep_indices, chunk_size=1 << 20):
    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        for i in keep_indices:
            start, end = frames[i]["start"], frames[i]["end"]
            fin.seek(start)
            remaining = end - start
            while remaining > 0:
                chunk = fin.read(min(chunk_size, remaining))
                if not chunk:
                    break
                fout.write(chunk)
                remaining -= len(chunk)


# --------------------------------------------------------------------------
# Optional: verify the output with ASE
# --------------------------------------------------------------------------

def verify_with_ase(output_path):
    try:
        from ase.io import iread
    except ImportError:
        print("[verify] ASE not available -- skipping verification")
        return True

    print(f"[verify] re-reading {output_path} with ASE...")
    prev_ts = None
    n = 0
    ok = True
    for atoms in iread(output_path, format="lammps-dump-text", index=":"):
        ts = atoms.info.get("timestep")
        if prev_ts is not None and ts is not None and ts <= prev_ts:
            print(f"[verify] FAIL: frame {n} timestep {ts} is not > previous {prev_ts}")
            ok = False
        prev_ts = ts
        n += 1
    if ok:
        print(f"[verify] OK: {n} frames, strictly increasing TIMESTEP throughout")
    return ok


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Drop duplicate/overlapping frames from a LAMMPS text dump "
                     "trajectory (as produced by restarting from a restart file).")
    parser.add_argument("input", help="Input .lammpstrj file")
    parser.add_argument("output", help="Output .lammpstrj file (deduplicated)")
    parser.add_argument("--keep", choices=list(RESOLVERS.keys()), default="last",
                         help="Which frame to keep when timesteps overlap "
                              "(default: last -- keep the latest leg of the run)")
    parser.add_argument("--no-verify", action="store_true",
                         help="Skip the post-write ASE sanity check")
    parser.add_argument("--skip-existing", action="store_true",
                         help="If the output file already exists, skip recomputation "
                              "entirely (resume-safe reruns)")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        print(f"Input file not found: {input_path}")
        sys.exit(1)
    if input_path.resolve() == output_path.resolve():
        print("Input and output must be different files (refusing to overwrite in place).")
        sys.exit(1)

    if args.skip_existing and output_path.exists():
        print(f"Output already exists, skipping: {output_path}")
        return

    print(f"Scanning {input_path} ({os.path.getsize(input_path):,} bytes)...")
    frames = scan_frames(input_path)
    if not frames:
        print("No 'ITEM: TIMESTEP' blocks found -- is this a LAMMPS text dump file?")
        sys.exit(1)
    print(f"Found {len(frames)} frame(s), timestep range "
          f"[{frames[0]['timestep']}, {frames[-1]['timestep']}]")

    keep_indices = RESOLVERS[args.keep](frames)
    n_dropped = len(frames) - len(keep_indices)

    if n_dropped == 0:
        print("No overlapping/duplicate frames found -- timesteps are already "
              "strictly increasing.")
    else:
        dropped = sorted(set(range(len(frames))) - set(keep_indices))
        dropped_ts = [frames[i]["timestep"] for i in dropped]
        print(f"Dropping {n_dropped} overlapping/duplicate frame(s) "
              f"(keep='{args.keep}'), timesteps: "
              f"{dropped_ts[:10]}{' ...' if len(dropped_ts) > 10 else ''}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_kept_frames(input_path, output_path, frames, keep_indices)
    print(f"Wrote {len(keep_indices)} frame(s) to {output_path} "
          f"({os.path.getsize(output_path):,} bytes)")

    if not args.no_verify:
        ok = verify_with_ase(output_path)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
