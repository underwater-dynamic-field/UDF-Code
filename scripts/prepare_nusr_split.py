"""Create a prepared NUSR scene view with the released frame IDs."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Directory with the prepared scene assets')
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    options = parser.parse_args()
    source = options.source.expanduser().resolve()
    destination = options.destination.expanduser().resolve()
    if destination.exists() or source == destination:
        parser.error('Choose a new destination directory')
    split = json.loads(options.split.read_text(encoding='utf-8'))
    ids, train, val = (split[key] for key in ('ids', 'train_ids', 'val_ids'))
    if not train or not val or set(train) & set(val) or not set(train + val).issubset(ids):
        parser.error('The split must have nonempty, disjoint train and validation IDs')

    required = ('camera', 'rgb', 'metadata.json', 'scene.json', 'points3D_downsample2.ply')
    missing = [name for name in required if not (source / name).exists()]
    if missing:
        parser.error('Missing prepared scene assets: ' + ', '.join(missing))
    images = source / 'rgb' / '2x'
    present = {path.stem for path in images.iterdir() if path.suffix.lower() in ('.png', '.jpg')}
    if not set(ids).issubset(present):
        parser.error('Some frame IDs are missing from rgb/2x')

    destination.mkdir(parents=True)
    for name in required + ('covisible',):
        target = source / name
        if target.exists():
            (destination / name).symlink_to(target, target_is_directory=target.is_dir())
    (destination / 'dataset.json').write_text(json.dumps(split, indent=2) + '\n', encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
