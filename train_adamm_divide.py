"""Train AdaMM. Validation selects a checkpoint. Only eval.py reads test images."""
import argparse
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.optim import Adam

from data import fingerprints, make_data_loaders_divide
from eval import MASKS, REGIONS, evaluate, load_config
from losses import bce_loss, joint_loss
from models import build_AdaMMKD
from models.discriminator import get_style_discriminator, discriminator_input
from solver import make_optimizer_double


def train_step(teacher, student, discriminator, optimizer, opt_d, batch, mask, config):
    images, targets, cls = batch
    available = [bit == '1' for bit in mask]
    x = images * images.new_tensor(available).view(1, 4, 1, 1, 1)
    optimizer.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)
    full = teacher(images, distill=True)
    missing = student(x, available, distill=True)
    # The teacher bypasses graph refinement. The student's decoder input is
    # the output of GARM for an incomplete combination.
    reference = discriminator_input(full[1].detach())
    candidate = discriminator_input(missing[1])
    discriminator.requires_grad_(False)
    try:
        adv = bce_loss(discriminator(candidate), 0)
        losses = joint_loss(full, missing, targets, cls, adv, config['loss_weights'],
                            config['style_weight'], config['adversarial_weight'])
        if not torch.isfinite(losses['total']):
            raise FloatingPointError('Non-finite joint loss')
        losses['total'].backward()
    finally:
        discriminator.requires_grad_(True)
    d_loss = (bce_loss(discriminator(reference), 0)
              + bce_loss(discriminator(candidate.detach()), 1))
    if not torch.isfinite(d_loss):
        raise FloatingPointError('Non-finite discriminator loss')
    d_loss.backward()
    optimizer.step()
    opt_d.step()
    return {name: value.item() for name, value in dict(losses, discriminator=d_loss).items()}


def save_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).parent / 'configs/brats.yml')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--graph-threshold', type=float)
    parser.add_argument('--isolated-node-policy', choices=('zero', 'self'))
    parser.add_argument('--loss-weights', type=float, nargs=3, metavar=('MSE', 'BBDM', 'LGRM'))
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.data_root)
    for key, default in [('epochs', 400), ('graph_threshold', .8),
                         ('isolated_node_policy', 'self'), ('loss_weights', [1., 1., 1.])]:
        value = getattr(args, key)
        cfg[key] = value if value is not None else cfg.get(key, default)
    cfg.setdefault('style_weight', 1.)
    cfg.setdefault('adversarial_weight', .0002)
    interval = int(cfg.get('validation_interval', 10))
    if min(cfg['epochs'], interval) < 1:
        parser.error('epochs and validation_interval must be positive')
    if len(cfg['loss_weights']) != 3 or not any(cfg['loss_weights']) or not all(
            math.isfinite(v) and v >= 0 for v in [*cfg['loss_weights'], cfg['style_weight'],
                                                  cfg['adversarial_weight']]):
        parser.error('Use three nonnegative finite weights with at least one active objective')
    if min(cfg['inputshape']) < 16:
        parser.error('Use crop dimensions >= 16 for training with BatchNorm')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    root = args.output_dir or Path(cfg['path_to_log'])
    root.mkdir(parents=True, exist_ok=True)
    last, best = root / 'model_last.pth', root / 'model_best.pth'
    if not args.resume and (last.exists() or best.exists()):
        raise FileExistsError('Use a new --output-dir for each experiment or explicitly --resume')
    loaders = make_data_loaders_divide(cfg)
    splits = {key: fingerprints(loader.dataset.patients_dir) for key, loader in loaders.items()}
    teacher, student = build_AdaMMKD(tuple(cfg['inputshape']))
    for net in (teacher, student):
        net.set_graph_threshold(cfg['graph_threshold'])
        net.set_isolated_node_policy(cfg['isolated_node_policy'])
        net.to(device)
    discriminator = get_style_discriminator(teacher.init_channels * 8).to(device)
    optimizer, scheduler = make_optimizer_double(cfg, teacher, student)
    opt_d = Adam(discriminator.parameters(), lr=float(cfg['lr']), betas=(.9, .99))
    modules = dict(model_full=teacher, model_missing=student, d_style=discriminator,
                   optimizer=optimizer, optimizer_d=opt_d, scheduler=scheduler)
    run = {k: v for k, v in cfg.items() if k not in ('path_to_data', 'path_to_log')}
    run['seed'] = args.seed
    start, best_dice = 0, -1.
    if args.resume:
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['run_config'] != run or state['splits'] != splits:
            raise ValueError('Resume requires the same configuration and subjects')
        for key, module in modules.items():
            module.load_state_dict(state[key])
        start, best_dice = state['epochs'], state['best_dice']
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in state:
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        del state
    print('Run configuration', run)
    for epoch in range(start, cfg['epochs']):
        teacher.train()
        student.train()
        discriminator.train()
        totals = []
        for batch in loaders['train']:
            batch = tuple(x.to(device, non_blocking=True) for x in batch)
            record = train_step(teacher, student, discriminator, optimizer, opt_d,
                                batch, random.choice(MASKS), cfg)
            totals.append(record['total'])
        scheduler.step()
        print('Epoch', epoch + 1, 'joint loss', np.mean(totals), flush=True)
        improved = False
        if (epoch + 1) % interval == 0 or epoch + 1 == cfg['epochs']:
            rows = evaluate(student, loaders['eval'], MASKS, device, cfg['modalities'])
            score = float(np.mean([r[f'Dice {region} mean'] for r in rows for region in REGIONS]))
            print('Validation mean Dice', score, flush=True)
            if score > best_dice:
                improved, best_dice = True, score
        state = {key: module.state_dict() for key, module in modules.items()}
        state.update(epochs=epoch+1, best_dice=best_dice, run_config=run, splits=splits,
                     seen_subjects=splits['train'] + splits['eval'],
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state())
        if device.type == 'cuda':
            state['cuda_rng'] = torch.cuda.get_rng_state(device)
        save_checkpoint(last, state)
        if improved:
            save_checkpoint(best, state)


if __name__ == '__main__':
    main()
