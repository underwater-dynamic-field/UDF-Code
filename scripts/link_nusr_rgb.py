"""Link the original NUSR PNGs into an extracted UDF scene and verify their checksums."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def link_images(scene, images):
    ids = json.loads((scene / 'dataset.json').read_text(encoding='utf-8'))['ids']
    expected = {frame + '.png' for frame in ids}
    manifest = (scene / 'RGB-SHA256SUMS').read_text(encoding='ascii').splitlines()
    checksums = {filename: digest for digest, filename in (line.split() for line in manifest)}
    if set(checksums) != expected or len(manifest) != len(expected):
        raise ValueError('RGB-SHA256SUMS does not match dataset.json')

    sources = {}
    for path in images.glob('*.png'):
        if not path.is_file() or not path.stem.isascii() or not path.stem.isdigit():
            continue
        filename = path.stem.zfill(6) + '.png'
        if filename not in expected:
            continue
        if filename in sources:
            raise ValueError('Multiple PNG files map to ' + filename)
        sources[filename] = path.resolve()

    missing = sorted(expected - sources.keys())
    if missing:
        raise ValueError('Missing NUSR frames in {}: {}'.format(images, ', '.join(missing)))

    destination = scene / 'rgb' / '2x'
    pending = []
    for frame in ids:
        filename = frame + '.png'
        source = sources[filename]
        if sha256(source) != checksums[filename]:
            raise ValueError('Original NUSR PNG expected for ' + str(source))
        target = destination / filename
        if target.exists() or target.is_symlink():
            if target.resolve() == source:
                continue
            if not target.is_file() or sha256(target) != checksums[filename]:
                raise ValueError('A different file already exists at ' + str(target))
        else:
            pending.append((source, target))

    destination.mkdir(parents=True, exist_ok=True)
    for source, target in pending:
        target.symlink_to(source)
    print('Verified {} PNGs in {}'.format(len(ids), destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True, help='Extracted scene directory')
    parser.add_argument('--images', type=Path, required=True, help='Original NUSR images directory')
    args = parser.parse_args()
    try:
        link_images(args.scene_dir.expanduser().resolve(), args.images.expanduser().resolve())
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()