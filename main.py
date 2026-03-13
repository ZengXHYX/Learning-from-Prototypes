import argparse
import datetime
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
import os
from pathlib import Path

from timm.data import Mixup
from timm.models import create_model
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from timm.utils import NativeScaler

from dataset import build_dataset 
from engine import train_one_epoch, evaluate
import utils
from losses import CombinedLoss, AsymmetricLossOptimized
from models.lfp import *

def get_args_parser():
    parser = argparse.ArgumentParser('Training and evaluation script', add_help=False)

    parser.add_argument('--dataset-name', default='chexpert', type=str,
                        choices=['chestxray14', 'chexpert', 'mimic'],
                        help='Choose dataset: "chestxray14", "chexpert", or "mimic"')
    parser.add_argument('--chexpert-uncertain-to-one', action='store_true', help='Map uncertain labels to 1')
    parser.set_defaults(chexpert_uncertain_to_one=False)

    parser.add_argument('--image-dir', default='./data/images', type=str, 
                        help='Dataset root directory')
    parser.add_argument('--csv-dir', default='./data/labels', type=str, 
                        help='Directory containing label CSV files')

    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--epochs', default=20, type=int)

    # Model parameters
    parser.add_argument('--model', default='densenet169', type=str, metavar='MODEL',
                        help='Name of model to train, such as resnet101, densenet169')
    parser.add_argument('--input-size', default=512, type=int, help='Images input size')

    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT')
    parser.add_argument('--drop-path', type=float, default=0.1, metavar='PCT')
    parser.add_argument('--flops', type=float, default=0.1, metavar='PCT') 

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA')
    parser.add_argument('--clip-grad', type=float, default=5, metavar='NORM')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M')
    parser.add_argument('--weight-decay', type=float, default=0.05)

    # Learning rate schedule parameters
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER')
    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR')
    parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct')
    parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT')
    parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV')
    parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR')
    parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR')
    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N')
    parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE')

    # Augmentation parameters
    parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME')
    parser.add_argument('--smoothing', type=float, default=0.1)
    parser.add_argument('--train-interpolation', type=str, default='bicubic')

    parser.add_argument('--repeated-aug', action='store_true')
    parser.add_argument('--no-repeated-aug', action='store_false', dest='repeated_aug')
    parser.set_defaults(repeated_aug=False)

    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT')
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)

    parser.add_argument('--mixup', type=float, default=0.0) 
    parser.add_argument('--cutmix', type=float, default=0.0)
    parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup-prob', type=float, default=1.0)
    parser.add_argument('--mixup-switch-prob', type=float, default=0.5)
    parser.add_argument('--mixup-mode', type=str, default='batch')

    parser.add_argument('--finetune', default=True, action='store_true', help='Perform finetune.')

    parser.add_argument('--output-dir', default='output/', help='Path where to save')
    parser.add_argument('--device', default='cuda', help='Device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', help='Resume from checkpoint')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin-mem', action='store_true')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    parser.add_argument('--summary', action='store_true', default=False)
    parser.add_argument('--throughout', action='store_true', help='Perform throughout only')
    parser.add_argument('--prototype-init-epoch', type=int, default=8, help='Epoch to init prototypes')

    return parser


@torch.no_grad()
def throughput(data_loader, model, logger):
    model.eval()
    for idx, (images, _) in enumerate(data_loader):
        images = images.cuda(non_blocking=True)
        batch_size = images.shape[0]
        for i in range(50): 
            model(images)
        torch.cuda.synchronize()
        logger.info(f"Throughput averaged with 30 times")
        tic1 = time.time()
        for i in range(30): 
            model(images)
        torch.cuda.synchronize()
        tic2 = time.time()
        logger.info(f"batch_size {batch_size} throughput {30 * batch_size / (tic2 - tic1)}")
        return

def main(args):
    utils.init_distributed_mode(args)
    print(args)

    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # Standardized dataset splits
    set_name_train = 'train'
    set_name_val = 'val'
    set_name_test = 'test' 

    dataset_train, args.nb_classes = build_dataset(set_name_from_main=set_name_train, args=args)
    dataset_val, _ = build_dataset(set_name_from_main=set_name_val, args=args)
    dataset_test, _ = build_dataset(set_name_from_main=set_name_test, args=args)
    
    print(f"Dataset loaded: {args.dataset_name}")
    print(f"Train size: {len(dataset_train)}, Classes: {args.nb_classes}")
    print(f"Val size: {len(dataset_val)}")
    print(f"Test size: {len(dataset_test)}")

    class_names = None
    if hasattr(dataset_train, 'get_class_names'):
        class_names = dataset_train.get_class_names()
        print(f"Class names: {class_names}")

    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    sampler_test = torch.utils.data.SequentialSampler(dataset_test) 

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=500, 
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=500, 
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    print(f"Creating model: {args.model}")
    model = create_model(
        args.model,
        num_classes=args.nb_classes,
    )
    
    if args.summary:
        print(model)
        input_tensor = torch.zeros((1, 3, args.input_size, args.input_size), dtype=torch.float32)
        model.eval()
        utils.cal_flops_params_with_fvcore(model, input_tensor)

    model.to(device)
    model_ema = None
    model_without_ddp = model

    if not args.output_dir:
        args.output_dir = args.model
        if utils.is_main_process():
            if not os.path.exists(args.model):
                os.mkdir(args.model)
    output_dir = Path(args.output_dir)

    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
            print(f"\n=> Loading checkpoint locally: '{args.resume}'\n")

        checkpoint_model = checkpoint.get('model', checkpoint)
        
        if args.model in ['densenet169', 'densenet201']:
            state_dict = model_without_ddp.state_dict()
            checkpoint_model_filtered = {}
            exclude_keys = ['classifier.weight', 'classifier.bias']
            
            for k, v in checkpoint_model.items():
                if not any(exclude_key in k for exclude_key in exclude_keys):
                    checkpoint_model_filtered[k] = v
            
            model_without_ddp.load_state_dict(checkpoint_model_filtered, strict=False)
            print("Successfully loaded pretrained backbone weights, classifier will be retrained.")

    if args.finetune:
        for param in model_without_ddp.parameters():
            param.requires_grad = True
        print("All model parameters are unfrozen for end-to-end fine-tuning.")

    linear_scaled_lr = args.lr * args.batch_size * utils.get_world_size() / 512.0
    args.lr = linear_scaled_lr
    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()
    lr_scheduler, _ = create_scheduler(args, optimizer)

    criterion = AsymmetricLossOptimized()
    
    if not args.finetune and args.resume:
        if 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("Successfully restored optimizer, lr_scheduler, and epoch state.")

    if args.eval:
        if hasattr(model.module, "merge_bn"):
            print("Merge pre bn to speedup inference.")
            model.module.merge_bn()
        test_stats = evaluate(data_loader_test, model, device, class_names=class_names, args=args)
        print(f"Final macro AUC on {len(dataset_test)} test images: {test_stats['auc_mean']:.4f}") 
        return

    if args.throughout:
        from logger import create_logger
        logger = create_logger(output_dir=output_dir, dist_rank=utils.get_rank(), name=args.model)
        throughput(data_loader_val, model, logger)
        return

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_auc = 0.0
    prototype_initialized = False
    
    for epoch in range(args.start_epoch, args.epochs):
        update_prototypes = epoch >= args.prototype_init_epoch
        
        if update_prototypes and not prototype_initialized:
            print(f"Epoch {epoch}: Start initializing/updating prototypes (if supported)")
            prototype_initialized = True
        
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, model_ema, mixup_fn,
            set_training_mode=True,
            collect_samples=True,
            update_prototypes=update_prototypes
        )

        lr_scheduler.step(epoch)
        if args.output_dir:
            checkpoint_paths = [output_dir / 'checkpoint.pth']
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'scaler': loss_scaler.state_dict(),
                    'args': args,
                }, checkpoint_path)

        test_stats = evaluate(data_loader_test, model, device, class_names=class_names, args=args)
        
        current_auc = test_stats.get("auc_mean", 0.0) 
        if current_auc > max_auc:
            max_auc = current_auc
            print(f"*** New best AUC: {max_auc:.4f}! Saving to checkpoint_best.pth ***")
            if args.output_dir:
                checkpoint_path = output_dir / 'checkpoint_best.pth'
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }, checkpoint_path)

        print(f'Epoch {epoch} finished. Current test AUC: {current_auc:.4f}, Historical best AUC: {max_auc:.4f}')

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch}

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats, default=numpy_to_list) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Total training time {}'.format(total_time_str))

def numpy_to_list(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)