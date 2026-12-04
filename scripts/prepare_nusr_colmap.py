"""Convert registered COLMAP frames and points to a UDF NUSR training scene."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from colmap_converter import qvec2rotmat, read_model


# Normalization used by the NUSR scene files.
SCENE = {
    'scale': 0.04,
    'scene_to_metric': 0.04,
    'center': [-0.6737376018910517, -1.9689873458322609, 6.466832222279708],
    'near': 0.0032275081009594075,
    'far': 1.8224797344261232,
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def write_points(path, points):
    records = np.zeros(len(points), dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ])
    for index, point in enumerate(points.values()):
        records[index] = (*point.xyz, 0, 0, 0, *point.rgb)
    PlyData([PlyElement.describe(records, 'vertex')]).write(str(path))


def prepare(model_path, image_dir, split, output, point_cloud):
    cameras, images, points = read_model(str(model_path))
    if not points and point_cloud is None:
        raise ValueError('The COLMAP model contains no sparse points')

    ids = split['ids']
    train = set(split['train_ids'])
    val = set(split['val_ids'])
    if len(ids) != len(set(ids)) or not train or not val or train & val or not (train | val) <= set(ids):
        raise ValueError('Expected unique frame IDs and disjoint, nonempty train and val splits')

    registered = {}
    for image in images.values():
        path = Path(image.name)
        if path.stem.isascii() and path.stem.isdigit():
            frame_id = path.stem.zfill(6)
            if frame_id in registered:
                raise ValueError('Multiple COLMAP images match frame ' + frame_id)
            registered[frame_id] = image

    unregistered = set(ids) - registered.keys()
    if unregistered:
        raise ValueError('COLMAP did not register the split frames: ' + ', '.join(sorted(unregistered)))

    frames = {}
    for frame_id in ids:
        image = registered[frame_id]
        camera = cameras[image.camera_id]
        if camera.model != 'SIMPLE_RADIAL':
            raise ValueError('Use SIMPLE_RADIAL intrinsics for the NUSR camera conversion')
        rgb = (image_dir / image.name).resolve()
        suffix = rgb.suffix.lower()
        if suffix not in ('.png', '.jpg', '.jpeg'):
            raise ValueError('Expected PNG or JPEG input: ' + str(rgb))
        with Image.open(rgb) as frame:
            if frame.size != (camera.width, camera.height):
                raise ValueError('Image size differs from the COLMAP model: ' + str(rgb))
        focal, cx, cy, radial = map(float, camera.params)
        frames[frame_id] = (rgb, '.png' if suffix == '.png' else '.jpg', {
            'orientation': qvec2rotmat(image.qvec).tolist(),
            # Preserve the position field written by the original NUSR converter.
            'position': image.tvec.tolist(),
            'focal_length': focal,
            'principal_point': [cx, cy],
            'skew': 0,
            'pixel_aspect_ratio': 1,
            'radial_distortion': [radial, 0.0, 0.0],
            'tangential_distortion': [0.0, 0.0],
            'image_size': [camera.width, camera.height],
        })

    if len({frame[1] for frame in frames.values()}) != 1:
        raise ValueError('UDF expects a single image format per scene')
    if point_cloud is not None and not point_cloud.is_file():
        raise ValueError('Cannot find the supplied initialization PLY: ' + str(point_cloud))

    camera_dir = output / 'camera'
    camera_dir.mkdir(parents=True)
    rgb_dir = output / 'rgb' / '2x'
    rgb_dir.mkdir(parents=True)
    metadata = {}
    for frame_id, (rgb, suffix, camera) in frames.items():
        write_json(camera_dir / (frame_id + '.json'), camera)
        (rgb_dir / (frame_id + suffix)).symlink_to(rgb)
        time = int(frame_id)
        metadata[frame_id] = {'time_id': time, 'warp_id': time, 'appearance_id': time, 'camera_id': 0}

    write_json(output / 'metadata.json', metadata)
    write_json(output / 'scene.json', SCENE)
    write_json(output / 'dataset.json', split)
    output_cloud = output / 'points3D_downsample2.ply'
    if point_cloud is None:
        write_points(output_cloud, points)
    else:
        shutil.copyfile(str(point_cloud), str(output_cloud))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='COLMAP sparse model directory')
    parser.add_argument('--images', type=Path, required=True, help='Image directory used by COLMAP')
    parser.add_argument('--split', type=Path, required=True, help='Released NUSR split JSON')
    parser.add_argument('--output', type=Path, required=True, help='New UDF scene directory')
    parser.add_argument('--point-cloud', type=Path, help='Use an existing initialization PLY in the model coordinates')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    if not any(all((args.model / (name + suffix)).is_file()
                   for name in ('cameras', 'images', 'points3D')) for suffix in ('.bin', '.txt')):
        parser.error('The model directory must contain COLMAP cameras, images, and points3D')
    split = json.loads(args.split.read_text(encoding='utf-8'))
    try:
        prepare(args.model, args.images, split, args.output, args.point_cloud)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == '__main__':
    main()
