"""Evaluate a UDF checkpoint at native precision on every recorded validation frame."""

import argparse
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import lpips
import numpy as np
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import lpips_loss, ssim


def read_training_args(path):
    call = ast.parse(path.read_text(encoding='utf-8'), mode='eval').body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != 'Namespace' or call.args:
        raise ValueError('Expected the Namespace written by train.py in ' + str(path))
    return {arg.arg: ast.literal_eval(arg.value) for arg in call.keywords}


def validation_ids(scene_path):
    split = json.loads((scene_path / 'dataset.json').read_text(encoding='utf-8'))
    ids, train, test = (split[key] for key in ('ids', 'train_ids', 'val_ids'))
    if len(set(ids)) != len(ids) or not train or not test or set(train) & set(test):
        raise ValueError('Expected an explicit, nonempty, disjoint train/val split in dataset.json')
    if len(set(test)) != len(test) or not set(train + test).issubset(ids):
        raise ValueError('Split IDs must refer to unique frames in the scene')
    test = set(test)
    return [frame_id for frame_id in ids if frame_id in test]


def evaluate(options):
    parser = argparse.ArgumentParser()
    model = ModelParams(parser)
    hidden = ModelHiddenParams(parser)
    pipeline = PipelineParams(parser)
    optimization = OptimizationParams(parser)
    args = vars(parser.parse_args([]))
    args.update(read_training_args(options.model_path / 'cfg_args'))
    args.update(model_path=str(options.model_path), source_path=str(options.source_path))
    if options.attn_scale is not None:
        args['attn_scale'] = options.attn_scale
    if args['attn_scale'] <= 0:
        raise ValueError('attn_scale must be positive')

    args = argparse.Namespace(**args)
    frame_ids = validation_ids(options.source_path)
    dataset = model.extract(args)
    pipeline_params = pipeline.extract(args)
    render_options = optimization.extract(args)

    safe_state(False)
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hidden.extract(args))
        scene = Scene(dataset, gaussians, load_iteration=options.iteration, shuffle=False)
        cameras = scene.getTestCameras()
        if len(cameras) != len(frame_ids):
            raise RuntimeError('Loaded validation camera count does not match dataset.json')
        background = torch.full((3,), float(dataset.white_background), device='cuda')
        lpips_model = lpips.LPIPS(net='alex').cuda().eval()
        scores = []
        for idx, frame_id in enumerate(frame_ids):
            camera = cameras[idx]
            result = render(camera, gaussians, pipeline_params, background,
                            stage='fine', cam_type=scene.dataset_type, opt=render_options)
            image = (result['render_image'] + result['rgb_medium']).clamp(0, 1).contiguous()
            reference = camera.original_image.cuda().clamp(0, 1).contiguous()
            scores.append([psnr(image, reference, mask=None).mean().item(),
                           ssim(image, reference).mean().item(),
                           lpips_loss(image, reference, lpips_model).mean().item()])

    names = ('psnr', 'ssim', 'lpips_alex')
    return {'iteration': scene.loaded_iter, 'validation_frames': len(frame_ids),
            'attn_scale': args.attn_scale, 'mean': dict(zip(names, np.mean(scores, axis=0).tolist())),
            'per_frame': {frame_id: dict(zip(names, row)) for frame_id, row in zip(frame_ids, scores)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-m', '--model-path', type=Path, required=True)
    parser.add_argument('-s', '--source-path', type=Path, required=True)
    parser.add_argument('--iteration', type=int, default=-1, help='Fine step, or -1 for the latest fine checkpoint')
    parser.add_argument('--attn-scale', type=float, help='Override the saved attenuation scale for diagnostics')
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    if options.iteration < -1 or options.iteration == 0:
        parser.error('--iteration must be positive or -1')
    for name in ('source_path', 'model_path', 'output'):
        setattr(options, name, getattr(options, name).expanduser().resolve())

    # The shared scene loader writes a camera plot in the working directory.
    current = Path.cwd()
    with TemporaryDirectory(prefix='udf-eval-') as scratch:
        os.chdir(scratch)
        try:
            results = evaluate(options)
        finally:
            os.chdir(current)

    options.output.parent.mkdir(exist_ok=True, parents=True)
    options.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Validation mean:', results['mean'])


if __name__ == '__main__':
    main()
