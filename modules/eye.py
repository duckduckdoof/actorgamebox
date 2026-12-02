"""
eye.py

Author: Caleb Scott

---

NN Design of the eye saccade module.

"""

# IMPORTS
import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from modules import nets


# CLASSES
class BoundedGaussianPolicy(nn.Module):

    def __init__(self, x_dim, out_dim, log_std_min, log_std_max, 
                 dims, norm, act, init, out_init, *, compile_, device=None):
        super().__init__()

        # Predictor networks
        mean_modules, mean_backbone_dim = nets.mlp(x_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        mean_head = nn.Linear(mean_backbone_dim, out_dim, bias=True, device=device)
        mean_modules.append(nets.init_(mean_head, out_init))

        std_modules, std_backbone_dim = nets.mlp(x_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        std_head = nn.Linear(std_backbone_dim, out_dim, bias=True, device=device)
        std_modules.append(nets.init_(std_head, out_init))

        self.mean_pred = compile_(nn.Sequential(*mean_modules))
        self.log_std_pred = compile_(nn.Sequential(*std_modules))

        # Numerical stability for std dev.
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def get_stats(self, inp):
        mean = self.mean_pred(inp)
        log_std = self.log_std_pred(inp)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return mean, std

    @torch.no_grad()
    def predict(self, norm, deterministic: bool = False):
        # Requires a normal distribution based on predicted position
        # Squashes using tanh
        pred_x = norm.mean if deterministic else norm.rsample()
        pred_pos = torch.tanh(pred_x)
        return pred_pos

    @torch.no_grad()
    def forward(self, x):
        mean, std = self.get_stats(x)
        norm = Normal(mean, std)
        pos = self.predict(norm)
        return pos

    def entropy_loss(self, norm, x_t):
        assert self.training
        # Log probability with Jacobian correction for tanh squashing
        log_det_jacobian = 2.0 * (math.log(2.0) - x_t - F.softplus(-2.0 * x_t))
        log_prob = norm.log_prob(x_t) - log_det_jacobian
        return log_prob.sum(dim=-1, keepdim=True)

    def create_trainer(self, config, *, total_its, rng, autocast, compile_):
        return BoundedGaussianPolicyTrainer(
            self,
            sacc_trainer=config,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

class BoundedGaussianPolicyTrainer:

    def __init__(self, bounded_gaussian_policy, sacc_trainer, *,
                 total_its, rng, autocast, compile_):
        self.bgp = bounded_gaussian_policy
        self.optim = nets.Optimizer(self.bgp, **sacc_trainer, total_its=total_its, autocast=autocast)
        # This technically isn't needed; it reflects the heading for other trainers
        self.rng = rng
        self._optimize = compile_(self._optimize)

    def _optimize(self, x, target_x, it):
        print(f"state: {x.shape}")
        bgp = self.bgp

        with self.autocast():
            mean, std = bgp.get_stats(x, full_precision=True)
            norm = Normal(mean, std)
            print(f"norm: {norm}")
            print(f"targets: {target_x}")
            entropy_loss = bgp.entropy_loss(norm, target_x)
            print(f"entropy loss: {entropy_loss}")

            metrics = {
                'entropy_loss': entropy_loss
            }

        batch_size = x.shape[0]
        self.optim.step(entropy_loss, batch_size, it)
        return metrics

    def train(self, it, x, sacc_pos):
        """ Trains the policy, and returns metrics. """
        self.bgp.train()
        return self._optimize(x, sacc_pos, it)
