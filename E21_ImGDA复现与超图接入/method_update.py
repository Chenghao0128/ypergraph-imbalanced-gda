"""Reusable source-only class-count compensation from ImGDA paper Eq13.
Apply in training; inference uses raw classifier logits. No target labels/counts.
"""
import torch
import torch.nn.functional as F
def source_classification_loss(logits,source_labels,source_counts,compensate=True):
 counts=torch.as_tensor(source_counts,dtype=logits.dtype,device=logits.device)
 if counts.ndim!=1 or len(counts)!=logits.shape[1] or not bool((counts>0).all()):
  raise ValueError('Require positive source training counts for every output class')
 return F.cross_entropy(logits+counts.log() if compensate else logits,source_labels)
