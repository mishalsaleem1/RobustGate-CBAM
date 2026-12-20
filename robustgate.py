"""Original experimental extension components used in RobustGate-CBAM.

The CBAM-VGG16 backbone is intentionally not bundled. Supply a compatible
four-class PyTorch model that you have the right to use. Model outputs
must be logits. See README.md for attribution and benchmark terms.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FOCAL_GAMMA = 2.0
GATE_TAU = 0.90

def inverse_frequency_weights(class_counts):
    """Return inverse-frequency class weights normalized by their mean."""
    counts = torch.as_tensor(class_counts, dtype=torch.float32)
    if counts.ndim != 1 or counts.numel() == 0 or (counts <= 0).any():
        raise ValueError("Provide positive counts for every class.")
    weights = counts.sum() / (counts.numel() * counts)
    return weights / weights.mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
    def forward(self, logits, target):
        logpt = F.log_softmax(logits, dim=1).gather(1,target[:,None]).squeeze(1)
        pt = logpt.exp()
        return (-self.alpha[target] * (1-pt)**self.gamma * logpt).mean()

@torch.no_grad()
def predict_batch(model,x,gated):
    logits=model(x)
    p=F.softmax(logits,dim=1)
    n_gated=0
    if gated:
        mask=p.max(dim=1).values<GATE_TAU
        n_gated=int(mask.sum().item())
        if n_gated:
            uncertain=x[mask]
            ph=F.softmax(model(torch.flip(uncertain,dims=[3])),dim=1)
            pv=F.softmax(model(torch.flip(uncertain,dims=[2])),dim=1)
            p=p.clone()
            p[mask]=(p[mask]+ph+pv)/3
    return logits,p,n_gated
