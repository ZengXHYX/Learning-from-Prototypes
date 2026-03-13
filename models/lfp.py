import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import math
import copy
from typing import Optional, List

def load_matrix_from_txt(filepath):
    """
    Load matrix from a txt file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"The file at {filepath} was not found.")
    
    matrix = np.loadtxt(filepath)
    return torch.tensor(matrix, dtype=torch.float32)


class PrototypeManager(nn.Module):
    """Module for managing and updating category prototypes based on confidence and Top-K filtering."""

    def __init__(self, num_classes, hidden_dim, momentum=0.9,
                 min_confidence=0.4, top_k=50, top_percent=0.15):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.momentum = momentum
        self.min_confidence = min_confidence
        self.top_k = top_k
        self.top_percent = top_percent

        self.register_buffer('prototypes', torch.zeros(num_classes, hidden_dim))
        self.register_buffer('initialized', torch.zeros(1, dtype=torch.bool))

        self.features_and_probs_per_class = [[] for _ in range(num_classes)]
        self.max_samples_per_class = 500

    def collect_samples(self, features, targets, confidence):
        batch_size = features.size(0)
        for i in range(batch_size):
            for c in range(self.num_classes):
                if targets[i, c] == 1:
                    self.features_and_probs_per_class[c].append(
                        (features[i, c].detach().cpu(), confidence[i, c].item())
                    )
                    if len(self.features_and_probs_per_class[c]) > self.max_samples_per_class:
                        self.features_and_probs_per_class[c].sort(key=lambda x: x[1], reverse=True)
                        self.features_and_probs_per_class[c] = self.features_and_probs_per_class[c][:self.max_samples_per_class]

    def _select_high_quality_samples(self, class_idx, print_info=False):
        samples_c = self.features_and_probs_per_class[class_idx]
        num_collected = len(samples_c)

        if num_collected == 0:
            if print_info:
                print(f"  Class {class_idx}: Collected=0")
            return None

        if print_info:
            collected_confidences = [p for _, p in samples_c]
            coll_conf_str = "N/A"
            if collected_confidences:
                 coll_conf_str = f"min={min(collected_confidences):.3f}, max={max(collected_confidences):.3f}, avg={sum(collected_confidences)/num_collected:.3f}"
            print(f"  Class {class_idx}: Collected={num_collected} (Conf: {coll_conf_str})", end=" | ")

        samples_c_sorted = sorted(samples_c, key=lambda x: x[1], reverse=True)

        total_samples = num_collected
        percent_based = int(total_samples * self.top_percent)
        adaptive_k = min(self.top_k, percent_based)
        adaptive_k = max(adaptive_k, min(5, total_samples))

        top_k_samples = samples_c_sorted[:adaptive_k]
        filtered_samples = [(f, p) for f, p in top_k_samples if p >= self.min_confidence]

        selected_for_update = []
        if len(filtered_samples) > 0:
             selected_for_update = filtered_samples
        else:
            fallback_k = min(5, total_samples)
            selected_for_update = samples_c_sorted[:fallback_k]

        if len(selected_for_update) == 0:
            if print_info: print("Selected=0 (Error?)")
            return None

        if print_info:
            selected_confidences = [p for _, p in selected_for_update]
            sel_conf_str = "N/A"
            if selected_confidences:
                 sel_conf_str = f"min={min(selected_confidences):.3f}, max={max(selected_confidences):.3f}, avg={sum(selected_confidences)/len(selected_confidences):.3f}"
            print(f"Selected={len(selected_for_update)} (Conf: {sel_conf_str})")

        top_features = [item[0] for item in selected_for_update]
        class_features_tensor = torch.stack(top_features)
        mean_feature = class_features_tensor.mean(dim=0)
        mean_feature = F.normalize(mean_feature.unsqueeze(0), dim=1).squeeze(0)

        return mean_feature


    def update_prototypes(self, current_epoch=None):
        updated_classes = 0
        if current_epoch is not None:
            print(f"--- Prototype Update Summary (Epoch {current_epoch}) ---")

        for c in range(self.num_classes):
            mean_feature = self._select_high_quality_samples(c, print_info=(current_epoch is not None))

            if mean_feature is not None:
                mean_feature = mean_feature.to(self.prototypes.device)

                if self.initialized.item():
                    new_proto = self.momentum * self.prototypes[c] + (1 - self.momentum) * mean_feature
                    self.prototypes[c] = F.normalize(new_proto.unsqueeze(0), dim=1).squeeze(0)
                else:
                    self.prototypes[c] = mean_feature

                updated_classes += 1

        if current_epoch is not None:
            print(f"--- End Summary (Epoch {current_epoch}) ---")

        if updated_classes > 0 and not self.initialized.item():
            self.initialized[0] = True
            print(f"Prototype initialized for {updated_classes}/{self.num_classes} classes.")
        elif updated_classes > 0:
             print(f"Prototype updated for {updated_classes}/{self.num_classes} classes.")

        self.features_and_probs_per_class = [[] for _ in range(self.num_classes)]
    
    def get_prototypes(self):
        if self.initialized.item():
            return self.prototypes
        else:
            return None
    
    def is_initialized(self):
        return self.initialized.item()


class GroupWiseLinear(nn.Module):
    def __init__(self, num_class, hidden_dim, bias=True):
        super().__init__()
        self.num_class = num_class
        self.hidden_dim = hidden_dim
        self.bias = bias

        self.W = nn.Parameter(torch.Tensor(1, num_class, hidden_dim))
        if bias:
            self.b = nn.Parameter(torch.Tensor(1, num_class))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(2))
        for i in range(self.num_class):
            self.W[0][i].data.uniform_(-stdv, stdv)
        if self.bias:
            for i in range(self.num_class):
                self.b[0][i].data.uniform_(-stdv, stdv)

    def forward(self, x):
        x = (self.W * x).sum(-1)
        if self.bias:
            x = x + self.b
        return x


class CategorySpecificMLPHead(nn.Module):
    def __init__(self, num_class, hidden_dim, mlp_dim=512, dropout=0.1, activation="relu"):
        super().__init__()
        self.num_class = num_class
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        self.dropout_p = dropout
        self.activation_fn = _get_activation_fn(activation)

        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, mlp_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_dim, 1)
            ) for _ in range(num_class)
        ])

        self._reset_parameters()

    def _reset_parameters(self):
        for mlp in self.mlps:
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)

    def forward(self, x):
        assert x.dim() == 3 and x.size(1) == self.num_class and x.size(2) == self.hidden_dim, \
            f"Input shape mismatch. Expected [B, {self.num_class}, {self.hidden_dim}], got {x.shape}"

        logits = []
        for k in range(self.num_class):
            x_k = x[:, k, :]
            logit_k = self.mlps[k](x_k)
            logits.append(logit_k)

        out = torch.cat(logits, dim=1)
        return out


class LabelCooccurrenceAttention(nn.Module):
    def __init__(self, hidden_dim, num_classes, nhead=4, dropout=0.1, layer_norm_eps=1e-5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.nhead = nhead
        self.head_dim = hidden_dim // nhead
        
        assert self.head_dim * nhead == hidden_dim, "hidden_dim must be divisible by nhead"
        
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.cooccur_scale = nn.Parameter(torch.ones(1) * 0.1)
        
        self.norm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, label_embeds, cooccur_matrix=None):
        residual = label_embeds
        
        q = self.q_proj(label_embeds)
        k = self.k_proj(label_embeds)
        v = self.v_proj(label_embeds)
        
        q = q.view(self.num_classes, self.nhead, self.head_dim).permute(1, 0, 2)
        k = k.view(self.num_classes, self.nhead, self.head_dim).permute(1, 0, 2)
        v = v.view(self.num_classes, self.nhead, self.head_dim).permute(1, 0, 2)
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1))
        attn_weights = attn_weights / math.sqrt(self.head_dim)
        
        if cooccur_matrix is not None:
            cooccur_matrix = cooccur_matrix.unsqueeze(0)
            cooccur_matrix = cooccur_matrix.expand(self.nhead, -1, -1)
            attn_weights = attn_weights + self.cooccur_scale * cooccur_matrix
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.permute(1, 0, 2).reshape(self.num_classes, self.hidden_dim)
        attn_output = self.out_proj(attn_output)
        
        output = self.norm(attn_output + residual)
        output = self.dropout(output)
        
        return output

class LabelCooccurrenceAttentionLayer(nn.Module):
    def __init__(self, hidden_dim, num_classes, nhead=4, dim_feedforward=1024, dropout=0.1, layer_norm_eps=1e-5, activation="relu"):
        super().__init__()
        self.attention = LabelCooccurrenceAttention(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            nhead=nhead,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps
        )
        
        self.linear1 = nn.Linear(hidden_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, hidden_dim)
        
        self.norm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        
    def forward(self, x, cooccur_matrix=None):
        x = self.attention(x, cooccur_matrix)
        residual = x
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = residual + self.dropout1(x)
        x = self.norm(x)
        return x

class LabelCooccurrenceAttentionStack(nn.Module):
    def __init__(self, hidden_dim, num_classes, num_layers=2, nhead=4, 
                 dim_feedforward=2048, dropout=0.1, layer_norm_eps=1e-5, activation="relu"):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            LabelCooccurrenceAttentionLayer(
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                layer_norm_eps=layer_norm_eps,
                activation=activation
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)
        
    def forward(self, label_embeds, cooccur_matrix=None):
        output = label_embeds
        for layer in self.layers:
            output = layer(output, cooccur_matrix)
        output = self.norm(output)
        return output


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None, maxH=30, maxW=30):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale
        self.maxH = maxH
        self.maxW = maxW
        pe = self._gen_pos_buffer()
        self.register_buffer('pe', pe)

    def _gen_pos_buffer(self):
        _eyes = torch.ones((1, self.maxH, self.maxW))
        y_embed = _eyes.cumsum(1, dtype=torch.float32)
        x_embed = _eyes.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

    def forward(self, input):
        return self.pe.repeat((input.size(0),1,1,1))


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", normalize_before=False):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[torch.Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory, tgt_mask=None, memory_mask=None,
                     tgt_key_padding_mask=None, memory_key_padding_mask=None,
                     pos=None, query_pos=None):
        tgt2, sim_mat_2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                            key=self.with_pos_embed(memory, pos),
                                            value=memory, attn_mask=memory_mask,
                                            key_padding_mask=memory_key_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory, tgt_mask=None, memory_mask=None,
                    tgt_key_padding_mask=None, memory_key_padding_mask=None,
                    pos=None, query_pos=None):
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                  key=self.with_pos_embed(memory, pos),
                                  value=memory, attn_mask=memory_mask,
                                  key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                pos=None, query_pos=None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                  tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                               tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                pos=None, query_pos=None):
        output = tgt
        intermediate = []
        
        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output) if self.norm is None else output)
                
        if self.norm is not None:
            output = self.norm(output)
            
        if self.return_intermediate:
            return torch.stack(intermediate)
            
        return output.unsqueeze(0)


class TransformerOnlyDecoder(nn.Module):
    def __init__(self, d_model=768, nhead=8, num_decoder_layers=2, 
                 dim_feedforward=2048, dropout=0.1, activation="relu", 
                 normalize_before=False, return_intermediate_dec=False):
        super().__init__()
        
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                              dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                         return_intermediate=return_intermediate_dec)
        
        self.d_model = d_model
        self.nhead = nhead
        self._reset_parameters()
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src, query_embed, pos_embed, mask=None):
        bs = src.shape[1] 
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1) 
        tgt = torch.zeros_like(query_embed) 
        
        hs = self.decoder(tgt, src, memory_key_padding_mask=mask,
                        pos=pos_embed, query_pos=query_embed)
        
        return hs.transpose(1, 2), src


class Vit_graphomer(nn.Module):
    def __init__(self, model, num_classes, hidden_dim=768, nhead=8, 
                 num_decoder_layers=2, dim_feedforward=4096, label_attn_layers=1,
                 use_prototypes=False, prototype_momentum=0.9,
                 min_confidence=0.4, top_k=50, top_percent=0.15):
        super().__init__()
        self.model = model 
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.use_prototypes = use_prototypes
        
        if use_prototypes:
            self.prototype_manager = PrototypeManager(
                num_classes=num_classes,
                hidden_dim=hidden_dim,
                momentum=prototype_momentum,
                min_confidence=min_confidence,
                top_k=top_k,
                top_percent=top_percent
            )
        
        feature_size = 16 
        self.position_encoding = PositionEmbeddingSine(
            hidden_dim//2, normalize=True, 
            maxH=feature_size, maxW=feature_size
        )
        
        backbone_channel = 1664
        self.input_proj = nn.Conv2d(backbone_channel, hidden_dim, kernel_size=1)
        
        self.query_embed = nn.Embedding(num_classes, hidden_dim)
        
        self.transformer = TransformerOnlyDecoder(
            d_model=hidden_dim,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            normalize_before=True,
            return_intermediate_dec=False
        )
        
        self.fc = CategorySpecificMLPHead(num_classes, hidden_dim, mlp_dim=512)
        
        self.label_attention = LabelCooccurrenceAttentionStack(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=label_attn_layers,
            nhead=12,
            dim_feedforward=1024
        )
        
        # NOTE: Make sure to place your adjacency matrix file at this path relative to execution
        self.register_buffer('adj', load_matrix_from_txt("./data/adj_matrix.txt"))    
        
    def get_prototypes(self):
        if self.use_prototypes:
            return self.prototype_manager.get_prototypes()
        else:
            return None
    
    def is_prototype_initialized(self):
        if self.use_prototypes:
            return self.prototype_manager.is_initialized()
        return False
    
    def forward(self, x, targets=None, collect_samples=False, return_features=False, update_prototypes=False):
        features = self.model.features(x)  
        features = F.relu(features)       
        
        pos = self.position_encoding(features).to(features.dtype)
        src = self.input_proj(features)
        
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos = pos.flatten(2).permute(2, 0, 1)
        
        query_input = self.label_attention(self.query_embed.weight, self.adj)
        
        hs, _ = self.transformer(src, query_input, pos)
        
        out = self.fc(hs[0])
        normalized_features = F.normalize(hs[0], dim=-1)
        
        if self.use_prototypes and self.training:
            if targets is not None:
                with torch.no_grad():
                    confidence = torch.sigmoid(out)
                    self.prototype_manager.collect_samples(normalized_features, targets, confidence)
            
            if update_prototypes:
                with torch.no_grad():
                    self.prototype_manager.update_prototypes()
        
        if return_features:
            return out, normalized_features
        else:
            return out