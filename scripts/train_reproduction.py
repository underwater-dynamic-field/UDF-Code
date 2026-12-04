"""Train with a verified NUSR configuration and an explicit validation split."""

import argparse
import json
from pathlib import Path
from pprint import pformat
import runpy
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / 'reproduction'
    options = json.loads((directory / 'verified-run-options.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=tuple(options), required=True)
    parser.add_argument('-s', '--source-path', type=Path, required=True)
    parser.add_argument('-m', '--model-path', type=Path, required=True)
    parser.add_argument('--smoke-steps', type=int, help='Run this many steps in each stage for an installation check')
    args = parser.parse_args()
    if args.smoke_steps is not None and args.smoke_steps < 2:
        parser.error('--smoke-steps must be at least two')
    source = args.source_path.expanduser().resolve()
    output = args.model_path.expanduser().resolve()
    if output.exists():
        parser.error('Choose a new model output directory')
    actual = json.loads((source / 'dataset.json').read_text())
    expected = json.loads((directory / 'splits' / (args.scene + '.json')).read_text())
    if any(actual.get(key) != expected[key] for key in ('ids', 'train_ids', 'val_ids')):
        parser.error('The scene does not match the released split. Run prepare_nusr_split.py first.')

    config = directory / 'configs' / (args.scene + '.py')
    settings = options[args.scene]
    fine = settings['iterations']
    evaluation_steps = settings['test_iterations']
    save_steps = sorted(set(settings['save_iterations']))
    output.mkdir(parents=True)
    if args.smoke_steps is not None:
        fine = args.smoke_steps
        values = runpy.run_path(str(config))['OptimizationParams']
        values.update(coarse_iterations=fine, iterations=fine, render_process=False)
        config = output / 'smoke_config.py'
        config.write_text('OptimizationParams = ' + pformat(values) + '\n', encoding='utf-8')
        evaluation_steps = save_steps = [fine]

    command = [sys.executable, str(root / 'train.py'), '-s', str(source), '-m', str(output),
               '--configs', str(config), '--iterations', str(fine), '--port', '0',
               '--test_iterations', *map(str, evaluation_steps), '--save_iterations', *map(str, save_steps)]
    for flag in ('depth', 'unfix_seed'):
        if settings[flag]:
            command.append('--' + flag)
    subprocess.run(command, cwd=str(output), check=True)


if __name__ == '__main__':
    main()
