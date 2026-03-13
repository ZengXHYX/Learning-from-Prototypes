import math
import sys
from typing import Iterable, Optional

import torch
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, hamming_loss 
from timm.data import Mixup
from timm.utils import accuracy, ModelEma 
import numpy as np

from losses import AsymmetricLossOptimized, CombinedLoss 
import utils
import torch.nn as nn

TARGET_CHEXPERT_5_CLASSES = [
    'Atelectasis', 
    'Cardiomegaly', 
    'Consolidation', 
    'Edema', 
    'Pleural Effusion'
]

def train_one_epoch(model: torch.nn.Module, criterion, 
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    set_training_mode=True, collect_samples=False, update_prototypes=False): 
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('contrast_loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('asym_loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}')) 
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            if targets.dtype != torch.float32:
                targets = targets.float()

            if isinstance(criterion, CombinedLoss):
                base_model = model.module if hasattr(model, 'module') else model

                if hasattr(base_model, 'use_prototypes') and base_model.use_prototypes:
                    result, features = model(samples, targets=targets, return_features=True, 
                                             update_prototypes=update_prototypes)
                else:
                    result, features = model(samples, return_features=True)
                
                loss, contrast_loss, asym_loss = criterion(features, result, targets, model)
            else:
                result = model(samples)
                if isinstance(result, tuple):
                    result = result[0]
                
                loss = criterion(result, targets)
                contrast_loss = torch.tensor(0.0, device=device)
                asym_loss = loss.detach() 

        loss_value = loss.item()
        contrast_loss_value = contrast_loss.item() if isinstance(contrast_loss, torch.Tensor) else contrast_loss
        asym_loss_value = asym_loss.item() if isinstance(asym_loss, torch.Tensor) else asym_loss

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1) 

        optimizer.zero_grad()

        is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=is_second_order)

        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(loss=loss_value)
        if math.isfinite(contrast_loss_value):
            metric_logger.update(contrast_loss=contrast_loss_value)
        if math.isfinite(asym_loss_value):
            metric_logger.update(asym_loss=asym_loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger) 

    if update_prototypes and hasattr(model, 'use_prototypes') and model.use_prototypes:
        if hasattr(model, 'prototype_manager') and hasattr(model, 'is_prototype_initialized'):
            with torch.no_grad():
                model.prototype_manager.update_prototypes(current_epoch=epoch)

                if model.is_prototype_initialized():
                    prototypes = model.get_prototypes()
                    if prototypes is not None:
                        if hasattr(criterion, 'enable_contrast_loss') and hasattr(criterion, 'use_contrast_loss') and not criterion.use_contrast_loss:
                            criterion.enable_contrast_loss()
                    else:
                        print(f"Epoch {epoch}: Prototypes initialized, but get_prototypes() returned None")
                else:
                    print(f"Epoch {epoch}: Prototype update called, but prototypes remain uninitialized")
        else:
             print(f"Epoch {epoch}: update_prototypes=True, but model missing 'prototype_manager'.")

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device, class_names=None, args=None):
    criterion = AsymmetricLossOptimized()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()
    all_targets = []
    all_outputs = []

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            output = model(images)
            if isinstance(output, tuple):
                output = output[0]  

            loss = criterion(output, target.float())  

        all_targets.append(target.cpu().numpy())
        all_outputs.append(output.cpu().numpy())  

        metric_logger.update(loss=loss.item())

    all_targets = np.concatenate(all_targets)
    all_outputs = np.concatenate(all_outputs)

    targets_for_auc = all_targets
    outputs_for_auc = all_outputs
    class_names_for_auc = class_names

    if args and args.dataset_name == 'chexpert' and class_names is not None:
        try:
            indices_to_keep = [class_names.index(c) for c in TARGET_CHEXPERT_5_CLASSES]
            
            targets_for_auc = all_targets[:, indices_to_keep]
            outputs_for_auc = all_outputs[:, indices_to_keep]
            class_names_for_auc = TARGET_CHEXPERT_5_CLASSES 
            print(f"Calculating AUC for the following {len(class_names_for_auc)} classes: {class_names_for_auc}")

        except ValueError as e:
            print(f"Error filtering classes: {e}. Falling back to all 14 classes.")
            class_names_for_auc = class_names 
    
    try:
        auc_per_class = roc_auc_score(targets_for_auc, outputs_for_auc, average=None)
        auc_mean = roc_auc_score(targets_for_auc, outputs_for_auc, average='macro')
    except ValueError as e:
        print(f"Could not calculate AUC: {e}. Check if all classes are present.")
        num_classes = outputs_for_auc.shape[1] if outputs_for_auc.ndim > 1 else 1
        auc_per_class = np.full(num_classes, np.nan)
        auc_mean = np.nan

    metric_logger.synchronize_between_processes()
    
    print('* AUC (per class):')
    if class_names_for_auc and not np.all(np.isnan(auc_per_class)):
        for name, auc in zip(class_names_for_auc, auc_per_class):
            print(f'  - {name}: {np.round(auc, 4)}')
    else:
        print('  - {}'.format(np.round(auc_per_class, 4)))

    auc_mean_print = auc_mean if not np.isnan(auc_mean) else "N/A"
    print('* AUC (macro) {} loss {:.3f}'.format(auc_mean_print, metric_logger.loss.global_avg))

    results_dict = {
        'auc_per_class': auc_per_class.tolist() if isinstance(auc_per_class, np.ndarray) else auc_per_class,
        'auc_mean': auc_mean if not np.isnan(auc_mean) else None, 
        'loss': metric_logger.loss.global_avg
    }
    return results_dict