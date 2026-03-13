import torch
from torch.nn import functional as F
import math
import torch.nn as nn
import numpy as np
import os

class AsymmetricLossOptimized(nn.Module):
    ''' Notice - optimized version, minimizes memory allocation and gpu uploading,
    favors inplace operations'''

    def __init__(self, gamma_neg=2, gamma_pos=0, clip=0.0, eps=1e-5, disable_torch_grad_focal_loss=False):
        super(AsymmetricLossOptimized, self).__init__()

        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps

        self.targets = self.anti_targets = self.xs_pos = self.xs_neg = self.asymmetric_w = self.loss = None

    def forward(self, x, y):
        """"
        Parameters
        ----------
        x: input logits
        y: targets (multi-label binarized vector)
        """

        self.targets = y
        self.anti_targets = 1 - y

        self.xs_pos = torch.sigmoid(x)
        self.xs_neg = 1.0 - self.xs_pos

        if self.clip is not None and self.clip > 0:
            self.xs_neg.add_(self.clip).clamp_(max=1)

        self.loss = self.targets * torch.log(self.xs_pos.clamp(min=self.eps))
        self.loss.add_(self.anti_targets * torch.log(self.xs_neg.clamp(min=self.eps)))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                with torch.no_grad():
                    self.xs_pos = self.xs_pos * self.targets
                    self.xs_neg = self.xs_neg * self.anti_targets
                    self.asymmetric_w = torch.pow(1 - self.xs_pos - self.xs_neg,
                                                self.gamma_pos * self.targets + self.gamma_neg * self.anti_targets)
                self.loss *= self.asymmetric_w
            else:
                self.xs_pos = self.xs_pos * self.targets
                self.xs_neg = self.xs_neg * self.anti_targets
                self.asymmetric_w = torch.pow(1 - self.xs_pos - self.xs_neg,
                                            self.gamma_pos * self.targets + self.gamma_neg * self.anti_targets)   
                self.loss *= self.asymmetric_w         
        _loss = - self.loss.sum() / x.size(0)
        _loss = _loss / y.size(1) * 1000

        return _loss

class PrototypeContrastiveLoss(nn.Module):
    """
    Prototype-based contrastive loss.
    
    For each label of each sample:
    - If label is 1, pull the label embedding closer to the corresponding prototype.
    - If label is 0, push the label embedding away from the corresponding prototype.
    """
    def __init__(self, temperature=0.07, epsilon=1e-8, reduction='mean', neg_margin=0.3, 
                 use_hard_negative=True, hard_negative_weight=0.5):
        super().__init__()
        self.temperature = temperature
        self.epsilon = epsilon
        self.reduction = reduction
        self.neg_margin = neg_margin 
        self.use_hard_negative = use_hard_negative 
        self.hard_negative_weight = hard_negative_weight 
    
    def forward(self, features, targets, prototypes):
        batch_size, num_classes, hidden_dim = features.shape
        device = features.device
        
        features = F.normalize(features, dim=2)
        prototypes = F.normalize(prototypes, dim=1)
        
        features_flat = features.reshape(-1, hidden_dim)
        targets_flat = targets.reshape(-1)
        
        all_similarities = torch.matmul(features_flat, prototypes.t())
        indices = torch.arange(num_classes, device=device).repeat(batch_size)
        
        corresponding_similarities = all_similarities[torch.arange(batch_size * num_classes, device=device), indices]
        
        pos_mask = (targets_flat > 0)
        neg_mask = ~pos_mask
        
        pos_loss = torch.tensor(0.0, device=device)
        neg_loss = torch.tensor(0.0, device=device)
        
        if pos_mask.sum() > 0:
            scaled_similarities = all_similarities / self.temperature
            
            pos_indices = torch.arange(batch_size * num_classes, device=device)[pos_mask]
            pos_logits = scaled_similarities[pos_mask]
            pos_targets = indices[pos_mask]
            
            exp_logits = torch.exp(pos_logits)
            exp_sum = exp_logits.sum(dim=1)
            
            pos_class_logits = pos_logits[torch.arange(pos_mask.sum(), device=device), pos_targets]
            
            pos_loss = -torch.log(torch.exp(pos_class_logits) / (exp_sum + self.epsilon))
            pos_loss = pos_loss.mean()
        
        if neg_mask.sum() > 0:
            neg_similarities = corresponding_similarities[neg_mask]
            basic_neg_loss = torch.relu(neg_similarities - self.neg_margin).mean()
            
            if self.use_hard_negative and neg_mask.sum() > 0:
                neg_similarities_all = all_similarities[neg_mask]
                
                neg_indices = indices[neg_mask]
                mask = torch.ones_like(neg_similarities_all, dtype=torch.bool)
                mask[torch.arange(neg_mask.sum(), device=device), neg_indices] = False
                
                masked_similarities = neg_similarities_all.clone()
                masked_similarities[~mask] = -float('inf')
                hardest_similarities, _ = masked_similarities.max(dim=1)
                
                hard_neg_loss = torch.relu(hardest_similarities - self.neg_margin * 1.2).mean()
                neg_loss = basic_neg_loss + self.hard_negative_weight * hard_neg_loss
            else:
                neg_loss = basic_neg_loss
        
        valid_pos = pos_mask.sum() > 0
        valid_neg = neg_mask.sum() > 0
        
        if valid_pos and valid_neg:
            total_loss = pos_loss + neg_loss
        elif valid_pos:
            total_loss = pos_loss
        elif valid_neg:
            total_loss = neg_loss
        else:
            return torch.tensor(0.0, device=device)
        
        return total_loss

class CombinedLoss(nn.Module):
    """
    Combines Prototype Contrastive Loss and Asymmetric Loss.
    Supports online prototype updating.
    """
    def __init__(self, contrast_weight=1.0, asymmetric_weight=1.0, temperature=0.07, neg_margin=0.3):
        super(CombinedLoss, self).__init__()
        
        self.temperature = temperature
        self.neg_margin = neg_margin
        self.contrastive_loss = PrototypeContrastiveLoss(self.temperature, self.neg_margin) 
        self.asymmetric_loss = AsymmetricLossOptimized()
        
        self.contrast_weight = contrast_weight
        self.asymmetric_weight = asymmetric_weight
        
        self.use_contrast_loss = False
    
    def enable_contrast_loss(self):
        self.use_contrast_loss = True
        print("Contrastive loss enabled.")
    
    def forward(self, label_embeddings, logits, labels, model=None):
        asym_loss = self.asymmetric_loss(logits, labels)
        
        if not self.use_contrast_loss:
            return self.asymmetric_weight * asym_loss, torch.tensor(0.0, device=logits.device), asym_loss
        
        if model is None or not hasattr(model, 'get_prototypes') or not hasattr(model, 'is_prototype_initialized'):
            return self.asymmetric_weight * asym_loss, torch.tensor(0.0, device=logits.device), asym_loss
        
        if not model.is_prototype_initialized():
            return self.asymmetric_weight * asym_loss, torch.tensor(0.0, device=logits.device), asym_loss
        
        current_prototypes = model.get_prototypes()
        
        if current_prototypes is not None:
            if current_prototypes.device != label_embeddings.device:
                current_prototypes = current_prototypes.to(label_embeddings.device)
            
            contrast_loss = self.contrastive_loss(label_embeddings, labels, current_prototypes)
            total_loss = self.contrast_weight * contrast_loss + self.asymmetric_weight * asym_loss
            return total_loss, contrast_loss, asym_loss
        else:
            return self.asymmetric_weight * asym_loss, torch.tensor(0.0, device=logits.device), asym_loss