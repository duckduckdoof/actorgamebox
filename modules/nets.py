"""
nets.py

Author: Caleb Scott

---

Contains all NN modules to be used in this sandbox.

"""

# IMPORTS
import functools
import math

import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F
import torchvision
from torch import nn, optim

from modules import utils

torchvision.disable_beta_transforms_warning()
import torchvision.transforms.v2


# FUNCTIONS
# Initializers
def _norm_init_(mod):
    if mod.weight is not None:
        nn.init.constant_(mod.weight, 1.0)
    if mod.bias is not None:
        nn.init.constant_(mod.bias, 0.0)

def zero_init_(mod):
    if isinstance(mod, _linear_modules):
        if mod.weight is not None:
            nn.init.zeros_(mod.weight)
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)
    elif isinstance(mod, _norm_modules):
        _norm_init_(mod)

def normal_init_(mod, std=1.0):
    if isinstance(mod, _linear_modules):
        if mod.weight is not None:
            nn.init.normal_(mod.weight, std)
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)
    elif isinstance(mod, _norm_modules):
        _norm_init_(mod)

def truncated_normal_init_(mod, scale=1.0):
    if isinstance(mod, _linear_modules):
        if mod.weight is not None:
            fan_in = nn.init._calculate_correct_fan(mod.weight, mode='fan_in')
            std = math.sqrt(scale / fan_in)
            nn.init.trunc_normal_(mod.weight)
            with torch.no_grad():
                mod.weight *= std
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)
    elif isinstance(mod, _norm_modules):
        _norm_init_(mod)

# Factory methods used for building/initializing modules
# Mainly, these factories 'prefill' keyword args, and return the partial function for future use.
def _get_factory(factories, value, key_id='type'):
    if isinstance(value, str):
        key = value
        kwargs = {}
    elif isinstance(value, dict):
        kwargs = dict(value)
        key = kwargs.pop(key_id)
    else:
        raise TypeError(type(value))
    return functools.partial(factories[key], **kwargs)

def _build_module(factories, value, *args, none_identity=True, key_id='type', extra_kwargs=None):
    factory = _get_factory(factories, value, key_id)
    if extra_kwargs is None:
        extra_kwargs = {}
    result = factory(*args, **extra_kwargs)
    if result is None and none_identity:
        result = nn.Identity()
    return result

def _build_modules(factories, values, args=None, none_identity=True, key_id='type', extra_kwargs=None):
    if values is None:
        return nn.Identity() if none_identity else None
    modules = []
    for i in range(len(values)):
        mod = _build_module(
            factories,
            values[i],
            *(args[i] if args is not None else ()),
            none_identity=False,
            key_id=key_id,
            extra_kwargs=extra_kwargs[i] if extra_kwargs is not None else None
        )
        modules.append(mod)
    modules = [mod for mod in modules if mod is not None]
    if len(modules) == 0:
        return nn.Identity() if none_identity else None
    return modules[0] if len(modules) == 1 else nn.Sequential(*modules)

def activation(act, none_identity=True):
    return _build_module(_acts, act, none_identity=none_identity)

def norm_1d(norm, d, device=None, none_identity=True):
    return _build_module(_norms_1d, norm, d, none_identity=none_identity, extra_kwargs={'device': device})

def norm_2d(norm, d, device=None, none_identity=True):
    return _build_module(_norms_2d, norm, d, none_identity=none_identity, extra_kwargs={'device': device})

def init_(mod, init):
    initializer = _get_factory(_inits, init)
    mod.apply(initializer)
    return mod

def augmentation(transforms, none_identity=True):
    return _build_modules(_transforms, transforms, none_identity=none_identity)

# For parsing dimensions of a NN from a config file (i.e. - YAML)
def parse_dims(dims):
    if isinstance(dims, str):
        dims = tuple(int(d) for d in dims.split('-'))
    elif isinstance(dims, int):
        dims = (dims,)
    return dims

# Weight decay
def weight_decay_param_groups(module):
    decay = set()
    no_decay = set()
    for mod_name, mod in module.named_modules():
        for param_name, param in mod.named_parameters():
            full_param_name = f"{mod_name}.{param_name}" if mod_name else param_name
            if param_name.endswith('bias') or param_name.startswith('bias_'):
                no_decay.add(full_param_name)
            elif param_name.endswith('weight') or param_name.startswith('weight_'):
                if isinstance(mod, _linear_modules):
                    decay.add(full_param_name)
                elif isinstance(mod, _norm_modules):
                    no_decay.add(full_param_name)

    param_dict = dict(module.named_parameters())
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, f"parameters {inter_params!s} is in either decay/no decay sets"
    assert len(param_dict.keys() - union_params) == 0, \
        f"parameters {(param_dict.keys() - union_params)!s} were not seperated to either decay/no decay set"

    return [
        {'params': [param_dict[name] for name in sorted(decay)]},
        {'params': [param_dict[name] for name in sorted(no_decay)],
         'weight_decay': 0.0}
    ]

# Returns modules for MLP + CNN + TransposeCNN (for upscaling)
def mlp(in_dim, dims, norm, act, init, out_bias, out_norm, device=None):
    dims = parse_dims(dims)
    modules = []

    for i, dim in enumerate(dims):
        norm_mod = norm_1d(norm, dim, device=device, none_identity=False)
        act_mod = activation(act, none_identity=False)
        bias = True

        if i == len(dims) - 1:
            bias = out_bias
            if not isinstance(out_norm, bool):
                norm_mod = norm_1d(out_norm, dim, device=device, none_identity=False)
            elif not out_norm:
                norm_mod = None

        linear_mod = nn.Linear(in_dim, dim, bias=bias and (norm_mod is None), device=device)
        modules.extend([mod for mod in [linear_mod, norm_mod, act_mod] if mod is not None])
        in_dim = dim

    modules = [init_(mod, init) for mod in modules]
    out_dim = in_dim if len(modules) == 0 else dims[-1]
    return modules, out_dim

def cnn(in_dim, in_res, out_dim, channels, kernels, strides, paddings, norm,
            act, init, out_bias, out_norm, *, memory_format=None, device=None):
    channels, kernels, strides, paddings = [parse_dims(x) for x in (channels, kernels, strides, paddings)]
    num_layers = len(channels)
    if len(kernels) != num_layers or len(strides) != num_layers or len(paddings) != num_layers:
        raise ValueError("Number of channels, strides, kernels, and paddings must be equal.")

    modules = []
    prev_dim = in_dim
    out_res = in_res

    for i in range(num_layers):
        dim = channels[i]
        norm_mod = norm_2d(norm, dim, device=device, none_identity=False)
        act_mod = activation(act, none_identity=False)
        conv_mod = nn.Conv2d(
            prev_dim,
            dim,
            kernels[i],
            strides[i],
            paddings[i],
            bias=norm_mod is None,
            device=device
        )
        modules.extend([conv_mod, norm_mod, act_mod])
        out_res = int((out_res + 2 * paddings[i] - kernels[i]) / strides[i] + 1)
        prev_dim = dim

    flat_dim = prev_dim * out_res * out_res

    if not isinstance(out_norm, bool):
        norm_mod = norm_1d(out_norm, out_dim, device=device, none_identity=False)
    elif out_norm:
        norm_mod = norm_1d(norm, out_dim, device=device, none_identity=False)
    else:
        norm_mod = None

    linear_mod = nn.Linear(flat_dim, out_dim, bias=out_bias and norm_mod is None, device=device)
    modules.extend([nn.Flatten(), linear_mod, norm_mod])

    modules = [init_(mod, init) for mod in modules if mod is not None]
    if memory_format is not None:
        modules = [mod.to(memory_format=memory_format) for mod in modules]
    return modules

def transpose_cnn(in_dim, out_dim, in_res, channels, kernels, strides, paddings, norm, act,
            init, *, memory_format=None, device=None):
    channels, kernels, strides, paddings = [parse_dims(x) for x in (channels, kernels, strides, paddings)]
    num_layers = len(channels)
    if len(kernels) != num_layers or len(strides) != num_layers or len(paddings) != num_layers:
        raise ValueError("Number of channels, strides, kernels, and paddings must be equal.")

    linear_mod = nn.Linear(in_dim, channels[0] * in_res * in_res, bias=True, device=device)
    unflatten_mod = nn.Unflatten(1, (channels[0], in_res, in_res))
    modules = [linear_mod, unflatten_mod]

    for i in range(num_layers - 1):
        norm_mod = norm_2d(norm, channels[i+1], device=device, none_identity=False)
        conv_mod = nn.ConvTranspose2d(
            channels[i],
            channels[i+1],
            kernels[i],
            strides[i],
            paddings[i],
            bias=norm_mod is None,
            device=device
        )
        act_mod = activation(act, none_identity=False)
        modules.extend([conv_mod, norm_mod, act_mod])

    conv_mod = nn.ConvTranspose2d(
        channels[-1],
        out_dim,
        kernels[-1],
        strides[-1],
        paddings[-1],
        bias=True,
        device=device
    )
    modules.append(conv_mod)

    modules = [init_(mod, init) for mod in modules if mod is not None]
    if memory_format is not None:
        modules = [mod.to(memory_format=memory_format) for mod in modules]
    return modules

# CLASSES
class LayerNorm(nn.LayerNorm):
    """ Channel-wise layer norm for 2d inputs """

    def __init__(self, dim, eps=1e-3, device=None):
        super().__init__((dim,), eps, device=device)

    def forward(self, x):
        if x.ndim == 4:
            u = x.mean(1, keepdim=True)
            xmu = x - u
            s = xmu.square().mean(1, keepdim=True)
            x = xmu / torch.sqrt(s + self.eps)
            out = self.weight[:, None, None] * x + self.bias[:, None, None]
        else:
            out = super().forward(x)
        return out

class BatchedLayerNorm(nn.Module):
    """ Custom Batched Layer normalization for ensemble prediction. """
    def __init__(self, num_heads: int, dim: int, eps: float = 1e-5, device=None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        factory_kwargs = {"device": device}

        self.weight = nn.Parameter(torch.ones((num_heads, 1, dim), **factory_kwargs))
        self.bias = nn.Parameter(torch.zeros((num_heads, 1, dim), **factory_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(x, (self.dim,), eps=self.eps)
        normed = x * self.weight + self.bias
        return normed

class BatchedLinear(nn.Module):
    """ Batched Linear for ensemble model; can also use BatchedLayerNorm """
    def __init__(self, num_heads: int, in_dim: int, out_dim: int, device=None):
        super().__init__()
        self.num_heads = num_heads
        factory_kwargs = {"device": device}
        self.weight = nn.Parameter(torch.empty((num_heads, in_dim, out_dim), **factory_kwargs))
        self.bias = nn.Parameter(torch.empty((num_heads, 1, out_dim), **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self):
        # Each head for final output (H, B, out_dim) needs to init (out_dim, in_dim) matrix
        bound = 1.0 / math.sqrt(self.weight.shape[1])
        with torch.no_grad():
            for k in range(self.num_heads):
                w = torch.empty(
                    self.weight.shape[2], 
                    self.weight.shape[1],
                    device=self.weight.device
                )
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                self.weight[k].copy_(w.t())
                nn.init.uniform_(self.bias[k], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If we are at the first layer, we have (B, in_dim), and we need (H, B, in_dim)
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(self.num_heads, -1, -1)
        return torch.bmm(x, self.weight) + self.bias

# Define accepted modules, including custom classes.
_linear_modules = (nn.Linear, nn.Conv2d, nn.ConvTranspose2d, BatchedLinear)
_norm_modules = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, LayerNorm, nn.GroupNorm, BatchedLayerNorm)

class BatchedEnsembleModule(nn.Module):
    """ Batched Ensemble of MLP networks which utilize both BatchedLinear/BatchedLayerNorm """
    def __init__(self, y_dim: int, a_dim: int, hidden_dim: int, num_heads: int = 5, device=None):
        super().__init__()
        self.num_heads = num_heads
        factory_kwargs = {"device": device}
        self.nets = nn.Sequential(
            BatchedLinear(num_heads, y_dim + a_dim, hidden_dim, **factory_kwargs),
            BatchedLayerNorm(num_heads, hidden_dim, **factory_kwargs),
            nn.SiLU(),
            BatchedLinear(num_heads, hidden_dim, hidden_dim, **factory_kwargs),
            BatchedLayerNorm(num_heads, hidden_dim, **factory_kwargs),
            nn.SiLU(),
            BatchedLinear(num_heads, hidden_dim, y_dim, **factory_kwargs)
        )

    def forward(self, inp):
        # Given hidden state y and a=[game, eye] action stacks (=4)
        return self.nets(inp)

    def loss(self, y, flat_a, flat_e, y_next, mask, bootstrap_prob=0.8):
        # We need to compare the ensemble predictions of y with actual y or imagined y.
        # We stop gradients for y, a, y_next
        inp = torch.cat([y, flat_a, flat_e], dim=-1)
        preds = self.forward(inp)
        target = y_next.detach().unsqueeze(0)

        mse = (preds.float() - target.float()).pow(2).mean(dim=-1)

        # Apply mask to episodes across all heads in ensemble
        bootstrap_mask = (torch.rand_like(mse) < bootstrap_prob).to(mse.dtype)
        valid_mask = mask.reshape(1, -1).to(mse.dtype)
        mask = bootstrap_mask * valid_mask
        mse = (mse * mask).sum() / mask.sum().clamp(min=1.0)

        with torch.no_grad():
            metrics = {
                'ensemble_y_mse': mse.detach(),
                'ensemble_y_var': preds.float().var(dim=0, unbiased=True).mean().detach(),
                'ensemble_y_delta_mse': F.mse_loss(y.float(), y_next.float()),
                'ensemble_y_norm': (torch.linalg.vector_norm(y, dim=-1).mean() +
                    torch.linalg.vector_norm(y_next, dim=-1).mean()) / 2,
            }
        return mse, metrics

    def intrinsic_reward(self, inp):
        preds = self.forward(inp)
        return preds.float().var(dim=0, unbiased=True).mean(dim=-1)


class RandomIntensity(nn.Module):
    """ Adds random intensity to pixels. """

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        noise = torch.randn((x.shape[0], 1, 1, 1), device=x.device)
        noise = noise.clamp(-2.0, 2.0)
        return x * (1.0 + (self.scale * noise))

class RandomShift(nn.Module):
    """ Provides small pixel shifts to orignal image """

    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    @torch.no_grad()
    def forward(self, x):
        shift = self.shift
        n, _, h, w = x.shape
        x = nn.functional.pad(x, (shift, shift, shift, shift), mode='replicate')
        w1 = np.random.randint(0, shift + 1, n)
        h1 = np.random.randint(0, shift + 1, n)
        out = []
        for i in range(n):
            w11 = w1[i]
            h11 = h1[i]
            out.append(x[i, :, h11:h11 + h, w11:w11 + w])
        out = torch.stack(out, 0)
        return out

class CoordsConv(nn.Module):
    """
    Generic implementation of the CoordConv module.
    src: https://arxiv.org/abs/1807.03247

    Unlike with EyePatchWrapper, this simply adds YX channels without
    shifting by the patch position (since we can't access it from here).
    """

    def forward(self, x):
        b, _, h, w = x.shape

        yy_channel = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).repeat(1, 1, w, 1).transpose(2, 3)
        xx_channel = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).repeat(1, 1, h, 1)
        
        yy_channel = yy_channel.expand(b, -1, -1, -1)
        xx_channel = xx_channel.expand(b, -1, -1, -1)

        # Make sure to concatenate the channels on the channel dim
        return torch.cat([x, yy_channel, xx_channel], dim=1)

class EyeBoundsHelper(nn.Module):
    # Helper for determining which actions are allowed.
    # This is used for addressing issues where random walks put the actor
    #   in a corner/edge, with allowing actions to press into the wall
    #   and have reward erroneously tied to these wandering edge actions.
    def __init__(self, frame_shape: tuple[int, int], patch_size: tuple[int, int], mov_scale: int, device=None):
        super().__init__()
        fh, fw, = frame_shape
        ph, pw = patch_size
        self.fh, self.fw = int(fh), int(fw)
        self.max_h = int(fh - ph)
        self.max_w = int(fw - pw)

        eye_dir = torch.tensor([
            [0., 0.],    # NOOP
            [1., 0.],    # DOWN
            [-1., 0.],   # UP
            [0., 1.],    # RIGHT
            [0., -1.],   # LEFT
            [1., 1.],    # DOWN_RIGHT
            [-1., 1.],   # UP_RIGHT
            [-1., -1.],  # UP_LEFT
            [1., -1.],   # DOWN_LEFT
        ], dtype=torch.int64, device=device)
        self.register_buffer('eye_dir', eye_dir, persistent=False)
        self.register_buffer('eye_disp', eye_dir * int(mov_scale), persistent=False)

    def get_pos(self, o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_n = o[:, -2, 0, 0].float()
        x_n = o[:, -1, 0, 0].float()
        y = torch.round(y_n * (self.fh - 1)).to(torch.int64).clamp_(0, self.max_h)
        x = torch.round(x_n * (self.fw - 1)).to(torch.int64).clamp_(0, self.max_w)
        return y, x

    def norm_pos(self, y: torch.Tensor, x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        y_norm = 2.0 * (y.float() / max(self.max_h, 1)) - 1.0
        x_norm = 2.0 * (x.float() / max(self.max_w, 1)) - 1.0
        return torch.stack([y_norm, x_norm], dim=-1).to(dtype)

    def valid_mask(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        dy = self.eye_dir[:, 0]
        dx = self.eye_dir[:, 1]
        invalid = (
            ((y[:, None] <= 0) & (dy[None, :] < 0))
            | ((y[:, None] >= self.max_h) & (dy[None, :] > 0))
            | ((x[:, None] <= 0) & (dx[None, :] < 0))
            | ((x[:, None] >= self.max_w) & (dx[None, :] > 0))
        )
        return ~invalid

    def step_pos(self, y: torch.Tensor, x: torch.Tensor, e_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        disp = self.eye_disp[e_act]
        next_y = (y + disp[:, 0]).clamp(0, self.max_h)
        next_x = (x + disp[:, 1]).clamp(0, self.max_w)
        return next_y, next_x

class EyePatch(nn.Module):
    """
    nn.Module implementation of taking an unmodified frame, and producing a stack
    of 'patches' centered at (normalized) coordinates with zoom.

    This mimics the foveation of saccadic eye movement:
    - it has fine-grained, low field of view
    - it has coarse-grained, wide field of view

    (B, F, C, H, W) dims input.
    """
    def __init__(self, patch_size: int | tuple[int, int]):
        super().__init__()
        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size)
        else:
            self.patch_size = patch_size

    def _sample(self, x_flat, focus, zoom: float):
        """
        Returns stack of patches centered on a focus, at a given zoom for 
        every RGB/gray image provided from the experience buffer.

        2.0 zoom means that we sample 0.5

        Our input must be (N, C, H, W), where N = (B, F)
        """
        n = x_flat.shape[0]
        scale = 1/zoom

        # coordinates of focus, by batch
        # We are following that the first dimension in an image is y, then x
        fy = focus[:, 0]
        fx = focus[:, 1]

        # Create affine transformation matrix
        aff_trans = torch.zeros((n, 2, 3), device=x_flat.device, dtype=x_flat.dtype)
        aff_trans[:, 0, 0] = scale
        aff_trans[:, 1, 1] = scale
        aff_trans[:, 0, 2] = fy
        aff_trans[:, 1, 2] = fx

        size = (*x_flat.shape[0, 1], *self.patch_size)
        grid_sample = F.affine_grid(aff_trans, size, align_corners=True)
        patch = F.grid_sample(x_flat, grid_sample, mode='bilinear', padding_mode='border', align_corners=True)

        return patch

    def forward(self, x, focus, zooms: list[float]):
        b, f, c, _, _ = x.shape
        out_h, out_w = self.patch_size[0], self.patch_size[1]
        # (B, F, C, H, W) -> (B * F, C, H, W)
        flat_x = x.flatten(0, 1)
        flat_focus = focus.flatten(0, 1)

        patches = []
        for zoom in zooms:
            patch = self._sample(flat_x, flat_focus, zoom).reshape(b, f, c, out_h, out_w)
            patches.append(patch)

        # Concatenate on the channel dimension (returns (B, F, C*z, H, W))
        return torch.cat(patches, dim=2) 

class Sign(nn.Module):

    def forward(self, x):
        return torch.sign(x)

class Clip(nn.Module):

    def forward(self, x):
        return torch.clip(x, -1, 1)

# Activations, including custom ones
_acts = {
    'none': lambda: None,
    'relu': lambda: nn.ReLU(),
    'silu': lambda: nn.SiLU(),
    'sign': lambda: Sign(),
    'clip': lambda: Clip()
}

# Normalization (1D), including custom ones
_norms_1d = {
    'none': lambda d, device=None: None,
    'batch': lambda d, **kwargs: nn.BatchNorm1d(d, **kwargs),
    'layer': lambda d, **kwargs: LayerNorm(d, **kwargs)
}

# Normalization (2D), including custom ones
_norms_2d = {
    'none': lambda d, device=None: None,
    'batch': lambda d, **kwargs: nn.BatchNorm2d(d, **kwargs),
    'layer': lambda d, **kwargs: LayerNorm(d, **kwargs)
}

# Initialization, including custom ones
_inits = {
    'none': lambda mod: None,
    'zeros': zero_init_,
    'normal': normal_init_,
    'truncated_normal': truncated_normal_init_
}

# Transforms, including custom ones
_transforms = {
    'none': lambda: None,
    'random_shift': lambda **kwargs: RandomShift(**kwargs),
    'random_intensity': lambda **kwargs: RandomIntensity(**kwargs),
    'coord_conv': lambda: CoordsConv()
}

class ScalarMLP(nn.Module):

    def __init__(self, in_dim, dims, norm, act, init, out_init, dist, pred, device=None, **kwargs):
        super().__init__()
        self.dist = dist
        self.pred = pred

        kw = kwargs
        if dist == 'mse':
            self.symlog = kw['symlog']
            out_dim = 1
        elif dist == 'bernoulli':
            out_dim = 1
        elif dist == 'twohot':
            self.symlog = kw['symlog']
            num_bins, low, high = kw['num_bins'], kw['low'], kw['high']
            out_dim = num_bins
            bins = utils.bins(low, high, num_bins, device=device)
            self.register_buffer('bins', bins)
            if self.symlog:
                bins_symexp = utils.symexp(bins)
                self.register_buffer('bins_symexp', bins_symexp)
        else:
            raise ValueError(f"Unknown dist: {dist}")

        modules, backbone_dim = mlp(in_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        head = nn.Linear(backbone_dim, out_dim, bias=True, device=device)
        modules.append(init_(head, out_init))

        self.mlp = nn.Sequential(*modules)

    def get_stats(self, inp, full_precision=False):
        out = self.mlp(inp)
        dist = self.dist

        if full_precision and dist in ('twohot', 'bernoulli'):
            out = out.type(torch.float32)

        if dist == 'mse':
            mean = out.squeeze(-1)
            return mean
        elif dist == 'bernoulli':
            logits = out.squeeze(-1)
            return logits
        elif dist == 'twohot':
            logits = out
            log_probs = torch.log_softmax(logits, -1)
            probs = torch.exp(log_probs)
            return log_probs, probs
        else:
            return NotImplementedError()

    @torch.no_grad()
    def predict(self, stats):
        dist, pred = self.dist, self.pred
        if dist == 'mse':
            if pred not in ('mean', 'mode'):
                raise ValueError(f"Invalid pred '{pred}' for dist '{dist}'.")
            mean = stats.detach()
            if self.symlog:
                mean = utils.symexp(mean)
            return mean

        elif dist == 'bernoulli':
            logits = stats.detach()
            probs = torch.sigmoid(logits)
            if pred == 'mean':
                return probs
            elif pred == 'mode':
                mode = probs > 0.5
                return mode
            elif pred == 'sample':
                return utils.sample_bernoulli(probs)
            else:
                raise ValueError(f"Invalid pred '{pred}' for dist '{dist}'")

        elif dist == 'twohot':
            _, probs = stats
            probs = probs.detach()
            bins = self.bins_symexp if self.symlog else self.bins
            if pred == 'mean':
                return (probs * bins.unsqueeze(0)).sum(-1)
            elif pred == 'mode':
                idx = torch.argmax(probs, -1)
                return bins.index_select(0, idx)
            elif pred == 'sample':
                idx = utils.sample_categorical(probs)
                return bins.index_select(0, idx)
            else:
                raise ValueError(f"Invalid pred '{pred}' for dist '{dist}'")

        else:
            raise NotImplementedError()

    def forward(self, inp):
        stats = self.get_stats(inp)
        pred = self.predict(stats)
        return pred

    def loss(self, stats, target, mask=None):
        assert self.training
        dist = self.dist

        if dist == 'bernoulli':
            logits = stats
            error = F.binary_cross_entropy_with_logits(logits, target.type(logits.dtype), reduction='none')
        else:
            if self.symlog:
                target = utils.symlog(target)

            if dist == 'mse':
                mean = stats
                target = target.type(mean.dtype)
                error = F.mse_loss(mean, target, reduction='none')
            elif dist == 'twohot':
                log_probs, _ = stats
                target = utils.two_hot(target.unsqueeze(-1), self.bins)
                log_like = (log_probs * target.type(log_probs.dtype)).sum(-1)
                error = -log_like
            else:
                raise NotImplementedError(dist)

        loss = error.mean() if mask is None else mask.mean(error)
        return loss

class DualHeadScalarMLP(nn.Module):
    """ Same logic as Scalar MLP, but with modified stem+dual heads (for critic extrinsic/intrinsic reward) """

    def __init__(self, in_dim, dims, norm, act, init, out_init, dist, pred, device=None, **kwargs):
        super().__init__()
        self.dist = dist
        self.pred = pred

        kw = kwargs
        if dist == 'mse':
            self.symlog = kw['symlog']
            out_dim = 1
        elif dist == 'bernoulli':
            out_dim = 1
        elif dist == 'twohot':
            self.symlog = kw['symlog']
            num_bins, low, high = kw['num_bins'], kw['low'], kw['high']
            out_dim = num_bins
            bins = utils.bins(low, high, num_bins, device=device)
            self.register_buffer('bins', bins)
            if self.symlog:
                bins_symexp = utils.symexp(bins)
                self.register_buffer('bins_symexp', bins_symexp)
        else:
            raise ValueError(f"Unknown dist: {dist}")

        modules, backbone_dim = mlp(in_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        self.stem = nn.Sequential(*modules)
        self.h1 = init_(nn.Linear(backbone_dim, out_dim, bias=True, device=device), out_init)
        self.h2 = init_(nn.Linear(backbone_dim, out_dim, bias=True, device=device), out_init)

    def get_stats(self, inp, full_precision=False):
        s = self.stem(inp)
        out1 = self.h1(s)
        out2 = self.h2(s)
        dist = self.dist

        if full_precision and dist in ('twohot', 'bernoulli'):
            out1 = out1.type(torch.float32)
            out2 = out2.type(torch.float32)
        if dist == 'mse':
            mean1 = out1.squeeze(-1)
            mean2 = out2.squeeze(-1)
            return mean1, mean2
        elif dist == 'bernoulli':
            logits1 = out1.squeeze(-1)
            logits2 = out2.squeeze(-1)
            return logits1, logits2
        elif dist == 'twohot':
            logits1 = out1
            logits2 = out2
            log_probs1 = torch.log_softmax(logits1, -1)
            log_probs2 = torch.log_softmax(logits2, -1)
            probs1 = torch.exp(log_probs1)
            probs2 = torch.exp(log_probs2)
            return log_probs1, probs1, log_probs2, probs2
        else:
            return NotImplementedError()

    @torch.no_grad()
    def predict(self, stats):
        dist, pred = self.dist, self.pred
        if dist == 'mse':
            if pred not in ('mean', 'mode'):
                raise ValueError(f"Invalid pred '{pred}' for dist '{dist}'.")
            mean1, mean2 = stats.detach()
            if self.symlog:
                mean1 = utils.symexp(mean1)
                mean2 = utils.symexp(mean2)
            return mean1, mean2

        elif dist == 'bernoulli':
            logits1, logits2 = stats.detach()
            probs1 = torch.sigmoid(logits1)
            probs2 = torch.sigmoid(logits2)
            if pred == 'mean':
                return probs1, probs2
            elif pred == 'mode':
                mode1 = probs1 > 0.5
                mode2 = probs2 > 0.5
                return mode1, mode2
            elif pred == 'sample':
                return utils.sample_bernoulli(probs1), utils.sample_bernoulli(probs2)
            else:
                raise ValueError(f"Invalid pred '{pred}' for dist '{dist}'")

        elif dist == 'twohot':
            _, probs1, _, probs2 = stats
            probs1 = probs1.detach()
            probs2 = probs2.detach()
            bins = self.bins_symexp if self.symlog else self.bins
            if pred == 'mean':
                mean1 = (probs1 * bins.unsqueeze(0)).sum(-1)
                mean2 = (probs2 * bins.unsqueeze(0)).sum(-1)
                return mean1, mean2
            elif pred == 'mode':
                idx1 = torch.argmax(probs1, -1)
                idx2 = torch.argmax(probs2, -1)
                return bins.index_select(0, idx1), bins.index_select(0, idx2)
            elif pred == 'sample':
                idx1 = utils.sample_categorical(probs1)
                idx2 = utils.sample_categorical(probs2)
                return bins.index_select(0, idx1), bins.index_select(0, idx2)
            else:
                raise ValueError(f"Invalid pred '{pred}' for dist '{dist}'")

        else:
            raise NotImplementedError()

    def forward(self, inp):
        stats = self.get_stats(inp)
        pred = self.predict(stats)
        return pred

    def loss(self, stats, target1, target2, mask=None):
        assert self.training
        dist = self.dist

        if dist == 'bernoulli':
            logits1, logits2 = stats
            error1 = F.binary_cross_entropy_with_logits(logits1, target1.type(logits1.dtype), reduction='none')
            error2 = F.binary_cross_entropy_with_logits(logits2, target2.type(logits2.dtype), reduction='none')
        else:
            if self.symlog:
                target1 = utils.symlog(target1)
                target2 = utils.symlog(target2)

            if dist == 'mse':
                mean1, mean2 = stats
                target1 = target1.type(mean1.dtype)
                target2 = target2.type(mean1.dtype)
                error1 = F.mse_loss(mean1, target1, reduction='none')
                error2 = F.mse_loss(mean2, target2, reduction='none')
            elif dist == 'twohot':
                log_probs1, _, log_probs2, _ = stats
                target1 = utils.two_hot(target1.unsqueeze(-1), self.bins)
                target2 = utils.two_hot(target2.unsqueeze(-1), self.bins)
                log_like1 = (log_probs1 * target1.type(log_probs1.dtype)).sum(-1)
                log_like2 = (log_probs2 * target2.type(log_probs2.dtype)).sum(-1)
                error1, error2 = -log_like1, -log_like2
            else:
                raise NotImplementedError(dist)

        loss1 = error1.mean() if mask is None else mask.mean(error1)
        loss2 = error2.mean() if mask is None else mask.mean(error2)
        return loss1, loss2

class VectorMLP(nn.Module):

    def __init__(self, in_dim, out_dim, dims, norm, act, init, out_bias, out_norm, objective, dropout=0.0, device=None):
        super().__init__()
        if objective not in ('l1', 'l2', 'cosine', 'huber', 'ce'):
            raise ValueError(f"Unknown objective: {objective}")

        self.out_dim = out_dim
        self.objective = objective

        modules, backbone_dim = mlp(in_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        if dropout > 0.0:
            modules.append(nn.Dropout(dropout))
        head_modules, _ = mlp(backbone_dim, [out_dim], norm, 'none', init, out_bias=out_bias, out_norm=out_norm, device=device)
        modules.extend(head_modules)
        self.mlp = nn.Sequential(*modules)

    def forward(self, x):
        pred = self.mlp(x)
        return pred

    def loss(self, pred, target, mask=None):
        if self.objective == 'l1':
            error = (pred - target).abs().mean(-1)
        elif self.objective == 'l2':
            error = (pred - target).square().mean(-1)
        elif self.objective == 'cosine':
            error = 1 - F.cosine_similarity(pred, target, -1, eps=1e-8)
        elif self.objective == 'huber':
            error = F.huber_loss(pred, target, reduction='none')
        elif self.objective == 'ce':
            # We need to reorganize channels for [B, C] and [B, T, C] shapes
            logits = pred.reshape(-1, pred.shape[-1])
            tgt = (
                target.reshape(-1, target.shape[-1])
                if target.ndim == pred.ndim
                else target.reshape(-1).long()
            )
            error = F.cross_entropy(logits, tgt, reduction="none")
        else:
            raise NotImplementedError()

        loss = error.mean() if mask is None else mask.mean(error)
        return loss

class Optimizer:
    """
    Wrapper for optimizer which handles:
        1. learning rate scheduling
        2. gradient clipping
        3. gradient scaling (autocast)
    """

    def __init__(self, module, type, base_lr, end_lr, warmup_its, total_its, clip, *, autocast, **kwargs):
        self.module = module
        self.base_lr = base_lr
        self.end_lr = end_lr if end_lr is not None else base_lr
        self.warmup_its = warmup_its
        self.total_its = total_its
        self.clip = clip

        if type == 'sgd':
            optim_cls = optim.SGD
        elif type == 'adam':
            optim_cls = optim.Adam
        elif type == "adamw":
            optim_cls = optim.AdamW
        else:
            raise ValueError(f"Unknown optimizer: {type}")

        param_groups = weight_decay_param_groups(module)
        self.optimizer = optim_cls(param_groups, lr=torch.tensor(base_lr), **kwargs)
        ctx = autocast()
        self.scaler = torch.GradScaler(ctx.device, enabled=ctx._enabled)

    def step(self, loss, batch_size, it):
        if it < self.warmup_its:
            lr = self.base_lr * ((it + 1) / self.warmup_its)
        else:
            # cosine schedule LR
            it -= self.warmup_its
            non_warmup_its = self.total_its - self.warmup_its
            q = 0.5 * (1 + math.cos(math.pi * it / non_warmup_its))
            lr = self.base_lr * q + self.end_lr * (1-q)
        lr *= batch_size / 256
        lr = torch.tensor(lr)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()

        clip = self.clip
        if clip is not None and clip != 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.module.parameters(), clip)

        self.scaler.step(self.optimizer)
        self.scaler.update()
