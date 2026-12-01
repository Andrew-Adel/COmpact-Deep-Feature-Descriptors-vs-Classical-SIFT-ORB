#!/usr/bin/env python3
"""Build a fixed HPatches full-image subset from the official sequences ZIP.

Usage:
  python3 prepare_team_dataset.py --archive /path/to/hpatches-sequences-release.zip --out data/hpatches

Defaults: 5 illumination + 5 viewpoint development, 20 illumination +
20 viewpoint test (50 sequences = 300 images and 250 reference-target pairs).
No image resizing: homography matrices remain in their original coordinates.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import random
import re
import shutil
import zipfile
from pathlib import Path
from PIL import Image

IMAGE_RE = re.compile(r'^[1-6]\.ppm$', re.IGNORECASE)
H_RE = re.compile(r'^H_1_[2-6]$')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Official HPatches full-image ZIP, not patch ZIP')
    parser.add_argument('--out', type=Path, default=Path('data/hpatches'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dev-per-type', type=int, default=5)
    parser.add_argument('--test-per-type', type=int, default=20)
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f'Archive not found: {args.archive}')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f'Output directory already contains files: {args.out}. Use a clean folder.')

    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        members: dict[str, dict[str, str]] = {}
        for filename in archive.namelist():
            chunks = Path(filename).parts
            if len(chunks) < 2:
                continue
            sequence, basename = chunks[-2], chunks[-1]
            if sequence.startswith(('i_', 'v_')) and (IMAGE_RE.fullmatch(basename) or H_RE.fullmatch(basename)):
                # The archive is expected to have unique paths for each sequence/file.
                if basename in members.setdefault(sequence, {}):
                    raise ValueError(f'Duplicate entry: {sequence}/{basename}')
                members[sequence][basename] = filename

        required = {f'{i}.ppm' for i in range(1, 7)} | {f'H_1_{i}' for i in range(2, 7)}
        valid = sorted(seq for seq, files in members.items() if required <= files.keys())
        counts = {prefix: len([seq for seq in valid if seq.startswith(prefix)]) for prefix in ('i_', 'v_')}
        required_count = args.dev_per_type + args.test_per_type
        if any(n < required_count for n in counts.values()):
            raise RuntimeError(f'Not enough sequences in archive: {counts}. Is this the FULL IMAGE sequences ZIP?')

        # Separate seeded sampling per category, independent of directory enumeration order.
        selections = []
        for category, prefix in [('illumination', 'i_'), ('viewpoint', 'v_')]:
            names = [seq for seq in valid if seq.startswith(prefix)]
            rng = random.Random(args.seed + (0 if prefix == 'i_' else 1))
            picked = rng.sample(names, required_count)
            selections.extend((split, category, seq)
                              for split, chosen in [('dev', picked[:args.dev_per_type]),
                                                     ('test', picked[args.dev_per_type:])]
                              for seq in chosen)

        rows = []
        for split, category, seq in sorted(selections):
            out_seq = args.out / split / seq
            out_seq.mkdir(parents=True, exist_ok=True)
            for k in range(1, 7):
                with archive.open(members[seq][f'{k}.ppm']) as src:
                    with Image.open(io.BytesIO(src.read())) as im:
                        # Lossless PNG conversion; no resize/crop; pixel coordinates unchanged.
                        im.convert('RGB').save(out_seq / f'{k}.png', format='PNG', compress_level=6)
            for k in range(2, 7):
                with archive.open(members[seq][f'H_1_{k}']) as source, (out_seq / f'H_1_{k}').open('wb') as target:
                    shutil.copyfileobj(source, target)
                rel_dir = out_seq.relative_to(args.out).as_posix()
                rows.append({
                    'split': split, 'category': category, 'sequence': seq,
                    'reference_image': f'{rel_dir}/1.png',
                    'target_image': f'{rel_dir}/{k}.png',
                    'homography': f'{rel_dir}/H_1_{k}',
                })
            print(f'[{split}] {seq}')

    manifest = args.out / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'category', 'sequence', 'reference_image',
                                               'target_image', 'homography'])
        writer.writeheader()
        writer.writerows(rows)

    # Hashes cover the exact files shared between team members.
    with (args.out / 'SHA256SUMS.txt').open('w', encoding='utf-8') as f:
        for path in sorted(args.out.rglob('*')):
            if path.is_file() and path.name != 'SHA256SUMS.txt':
                f.write(f'{sha256(path)}  {path.relative_to(args.out).as_posix()}\n')
    print(f'\nSuccess: {len(selections)} sequences, {len(selections)*6} images, {len(rows)} image pairs.')
    print(f'Output: {args.out.resolve()}')
    print('No resizing applied; original homographies remain valid.')

if __name__ == '__main__':
    main()
