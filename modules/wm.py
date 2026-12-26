"""
wm.py

Author: Caleb Scott

---

World Model description.

"""

# IMPORTS
import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.utils import make_grid

import wandb
from modules import nets, utils


# CLASSES
class WorldModel(nn.Module):
    """ World model for the actor, of the environment """

    def __init__(self, obs_space, stack_act_space, y_dim, z_dim, encoder, projector, predictor,
                trans_predictor, rew_predictor, term_predictor, contrastive, sim_coef, var_coef, cov_coef,
                rew_coef, term_coef, *, compile_, device=None):
        super().__init__()

        if not (isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 4):
            raise ValueError('Observation Space is not supported')

        if not isinstance(stack_act_space, gym.spaces.MultiDiscrete):
            raise TypeError('Action space is not supported')

        self.obs_space = obs_space
        self.stack_act_space = stack_act_space
        flat_stack_act_space = gym.spaces.flatten_space(stack_act_space)

        num_frames, h, _, c = obs_space.shape
        o_dim = num_frames * c
        o_res = h
        a_dim = flat_stack_act_space.shape[0]

        self.o_dim = o_dim
        self.y_dim = y_dim
        self.z_dim = z_dim

        self.encoder = compile_(nn.Sequential(*nets.cnn(o_dim, o_res, y_dim, **encoder, memory_format=torch.channels_last, device=device)))
        self.projector = compile_(nets.VectorMLP(y_dim, z_dim, **projector, device=device))
        self.predictor = compile_(nets.VectorMLP(z_dim + a_dim, z_dim, **predictor, device=device))
        self.trans_predictor = compile_(nets.VectorMLP(y_dim + a_dim, y_dim, **trans_predictor, device=device))
        self.rew_predictor = compile_(nets.ScalarMLP(2 * y_dim + a_dim, **rew_predictor, device=device))
        self.term_predictor = compile_(nets.ScalarMLP(2 * y_dim + a_dim, **term_predictor, device=device))

        self.contrastive = contrastive
        self.sim_coef = sim_coef
        self.var_coef = var_coef
        self.cov_coef = cov_coef
        self.rew_coef = rew_coef
        self.term_coef = term_coef

    def representation_modules(self):
        return (self.encoder, self.projector, self.predictor, self.rew_predictor, self.term_predictor)

    def transition_modules(self):
        return (self.trans_predictor,)

    @torch.no_grad()
    def preprocess(self, o, dtype=None):
        if dtype is None:
            dtype = torch.float

        # (B, F, H, W, C) -> (B, F * C, H, W) F=num frames in the action stack
        o = o.detach().permute(0, 1, 4, 2, 3).flatten(1,2)

        if o.dtype != dtype:
            was_uint8 = (o.dtype == torch.uint8)
            o = o.to(dtype=dtype, memory_format=torch.channels_last)
            if was_uint8:
                # Ensure the values are [0,1] floating point
                o = o / 255
        else:
            o = o.to(memory_format=torch.channels_last)
        return o

    @torch.no_grad()
    def flatten_actions(self, stacked_a, dtype=None):
        if dtype is None:
            dtype = torch.float
        flat_a = utils.space_flatten(self.stack_act_space, stacked_a, dtype=dtype)
        return flat_a

    @torch.no_grad()
    def encode(self, o, dtype=None):
        o = self.preprocess(o, dtype=dtype)
        y = self.encoder(o)
        return y

    @torch.no_grad()
    def imagine(self, agent, horizon, start_y, start_cont_mask=None):
        assert not self.training

        y = start_y
        if start_cont_mask is not None:
            y = start_cont_mask.apply(y)
        agent_state = agent.start()
        cont_mask = start_cont_mask
        history = []

        for t in range(horizon):
            a, stacked_a, next_agent_state = agent.act(agent_state, cont_mask, y)
            flat_a = self.flatten_actions(stacked_a, dtype=y.dtype)
            inp = torch.cat([y, flat_a], -1)

            # Skip connection residuals
            next_y = y + self.trans_predictor(inp)

            inp = torch.cat([y, flat_a, next_y], -1)
            next_r = self.rew_predictor(inp)
            next_term = self.term_predictor(inp)

            history.append([y, a, stacked_a, next_y, next_r, next_term])

            next_cont_mask = utils.get_mask(1 - next_term.float())
            y = next_cont_mask.apply(next_y)
            agent_state = next_agent_state
            cont_mask = next_cont_mask

        return tuple(map(tuple, zip(*history)))

    # By this time, we have preprocessed observations from B, F, C, H, W to
    # B, F * C, H, W
    def representation_loss(self, ot, next_ot, flat_a, next_r, next_term):
        """ Loss in the predicted representation of the WM. """

        assert self.training

        yt = self.encoder(ot)
        z = self.projector(yt)

        next_yt = self.encoder(next_ot)
        next_z = self.projector(next_yt)

        # var/covar regularization terms
        var_loss1, cov_loss1, std1 = utils.var_covar_loss(z, contrastive=self.contrastive)
        var_loss2, cov_loss2, std2 = utils.var_covar_loss(next_z, contrastive=self.contrastive)
        var_loss = (var_loss1 + var_loss2) / 2
        cov_loss = (cov_loss1 + cov_loss2) / 2

        # Similarity between predicted z and actual z
        inp = torch.cat([z, flat_a], -1)
        pred_z = self.predictor(inp)
        sim_loss = self.predictor.loss(pred_z, next_z)

        inp = torch.cat([yt, flat_a, next_yt], -1)
        reward_stats = self.rew_predictor.get_stats(inp, full_precision=True)
        reward_loss = self.rew_predictor.loss(reward_stats, next_r)
        term_stats = self.term_predictor.get_stats(inp, full_precision=True)
        term_loss = self.term_predictor.loss(term_stats, next_term)

        repr_loss = self.sim_coef * sim_loss + self.var_coef * var_loss + self.cov_coef * cov_loss + \
            self.rew_coef * reward_loss + self.term_coef * term_loss

        pred_r = self.rew_predictor.predict(reward_stats)
        pred_term = self.term_predictor.predict(term_stats)
        if pred_term.dtype != torch.bool:
            pred_term = pred_term > 0.5

        metrics = {
            'z_sim_loss': sim_loss,
            'z_var_loss': var_loss,
            'z_cov_loss': cov_loss,
            'reward_loss': reward_loss,
            'terminal_loss': term_loss,
            'representation_loss': repr_loss,
            'z_std': ((std1 - std2) / 2).mean(),
            'reward_mae': (pred_r - next_r).abs().mean(),
            'terminal_acc': (pred_term == next_term).float().mean()
        }
        return repr_loss, metrics, yt, next_yt

    def transition_loss(self, y, flat_a, next_y):
        """ Transition loss for model """
        inp = torch.cat([y, flat_a], -1)

        # Another skip connection residual
        pred_y = y + self.trans_predictor(inp)
        trans_loss = self.trans_predictor.loss(pred_y, next_y)

        metrics = {
            'transition_loss': trans_loss,
            'y_mse': F.mse_loss(y, next_y),
            'y_norm': (torch.linalg.vector_norm(y, dim=-1).mean() +
                torch.linalg.vector_norm(next_y, dim=-1).mean()) / 2,
            'transition_mae': F.l1_loss(pred_y, next_y)
        }
        return trans_loss, metrics

class WorldModelTrainer:

    def __init__(self, wm, replay_buffer, batch_size, augmentation, repr_optim, trans_optim,
                debug, init_steps, eval_mode, total_its, rng, *, autocast, compile_):

        if eval_mode not in ('none', 'decoder'):
            raise ValueError("World Model eval_mode must be: (none, decoder)")

        self.wm = wm
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size

        self.augmentation = compile_(nets.augmentation(augmentation))

        self.repr_optim = nets.Optimizer(nn.ModuleList(wm.representation_modules()), **repr_optim, total_its=total_its, autocast=autocast)
        self.trans_optim = nets.Optimizer(nn.ModuleList(wm.transition_modules()), **trans_optim, total_its=total_its, autocast=autocast)

        self.init_steps = init_steps
        self.eval_mode = eval_mode
        self.total_its = total_its
        self.dream_horizon = debug['dream_horizon']
        self.rng = rng
        self.autocast = autocast

        if eval_mode == 'decoder':
            device = next(wm.parameters()).device
            self.decoder = compile_(nn.Sequential(*nets.transpose_cnn(
                wm.y_dim, wm.o_dim, **debug['decoder'], memory_format=torch.channels_last, device=device
            )))
            self.decoder_optim = nets.Optimizer(self.decoder, **debug['optimizer'], total_its=total_its, autocast=autocast)
        elif eval_mode != 'none':
            raise ValueError("Invalid eval mode")

        self._optimize = compile_(self._optimize)
        self._optimize_decoder = compile_(self._optimize_decoder)

    # Remember that we have B, F, C, H, W for our observation.
    def _optimize(self, o, stacked_a, next_r, next_term, next_o, it):
        wm = self.wm

        autocast = self.autocast()
        with autocast:
            with torch.no_grad():
                dtype = torch.half if autocast._enabled else torch.float

                o = wm.preprocess(o, dtype=dtype)
                next_o = wm.preprocess(next_o, dtype=dtype)

                ot = self.augmentation(o)
                next_ot = self.augmentation(next_o)

                # Actions are two-D in the stack (B, Act_stack) (ex: [[0, 0, 3, 4]])
                flat_a = wm.flatten_actions(stacked_a, dtype=dtype)

            repr_loss, repr_loss_metrics, yt, next_yt = wm.representation_loss(ot, next_ot, flat_a, next_r, next_term)

        # Representation loss
        with self.autocast():
            if isinstance(self.augmentation, nn.Identity):
                y = yt.detach()
                next_y = next_yt.detach()
            else:
                wm.encoder.eval()
                with torch.no_grad():
                    y = wm.encoder(o)
                    next_y = wm.encoder(next_o)

            trans_loss, trans_loss_metrics = wm.transition_loss(y, flat_a, next_y)

        # Optimize WM
        self.repr_optim.step(repr_loss, self.batch_size, it)
        self.trans_optim.step(trans_loss, self.batch_size, it)
        metrics = {**repr_loss_metrics, **trans_loss_metrics}
        return metrics, y

    def _optimize_decoder(self, o, y, it):
        autocast = self.autocast()
        with autocast:
            dtype = torch.half if autocast._enabled else torch.float
            o = self.wm.preprocess(o, dtype=dtype)
            recon = self.decoder(y)
            loss = F.mse_loss(recon, o, reduction='none').sum([-3, -2, -1]).mean()
            metrics = {'decoder_loss': loss}
        self.decoder_optim.step(loss, o.shape[0], it)
        return metrics

    def train(self, it):
        """ Train for a single iteration of the world model. """
        idx = self.replay_buffer.sample_idx(self.batch_size, self.rng)
        o, stacked_a, next_r, next_term, next_o = self.replay_buffer.get(idx, 'o', 'a', 'next_r', 'next_term', 'next_o')

        self.wm.train()
        metrics, y = self._optimize(o, stacked_a, next_r, next_term, next_o, it)

        if self.eval_mode == 'decoder':
            self.decoder.train()
            decoder_metrics = self._optimize_decoder(o, y, it)
            metrics.update(decoder_metrics)

        return metrics, y

    @torch.no_grad()
    def evaluate(self, agent, seed):
        """ Evaluation for the WM """
        if self.eval_mode != 'decoder':
            return {}

        wm, decoder, replay_buffer = self.wm, self.decoder, self.replay_buffer
        metrics = {}

        eval_rng = np.random.Generator(np.random.PCG64(seed))

        wm.eval()
        decoder.eval()
        with self.autocast():
            # Select some fixed, some random observations from buffer, and visualize using decoder
            num_obs = 3
            fixed_idx = torch.linspace(0, self.init_steps, num_obs).long()
            fixed_o, fixed_term, fixed_trunc = replay_buffer.get(fixed_idx, 'next_o', 'next_term', 'next_trunc')
            random_idx = eval_rng.choice(len(replay_buffer), num_obs, replace=False)
            random_o, random_term, random_trunc = replay_buffer.get(random_idx, 'next_o', 'next_term', 'next_trunc')
            o = torch.cat([fixed_o, random_o], 0)
            term = torch.cat([fixed_term, random_term], 0)
            trunc = torch.cat([fixed_trunc, random_trunc], 0)
            cont_mask = utils.get_mask(~(term | trunc))

            y = wm.encode(o)
            ohat = decoder(y)

            num_frames = wm.obs_space.shape[0]
            o = wm.preprocess(o, dtype=ohat.dtype)
            o, ohat = [x.unflatten(1, (num_frames, -1)) for x in (o, ohat)]

            # Visualize reconstructions
            img = torch.cat([utils.viz_obs(o), utils.viz_obs(ohat.clamp(0., 1.0))], 0)
            img = make_grid(img, nrow=num_obs * 2)
            img = (img.permute(1, 2, 0) * 255.).byte().cpu().numpy()
            metrics['recons'] = wandb.Image(img)

            ys = wm.imagine(agent, self.dream_horizon, y, cont_mask)[0]
            ys = torch.stack(ys, 0)
            ohat = utils.apply_seq(decoder, ys)
            ohat = ohat.unflatten(2, (num_frames, -1))

            # Make video
            vid = utils.apply_seq(utils.viz_obs, ohat.clamp(0., 1.))
            vid = [make_grid(vid[t], nrow=num_obs) for t in range(vid.shape[0])]
            vid.append(torch.zeros_like(vid[-1]))
            vid = torch.stack(vid, 0)
            vid = (vid * 255.).byte().cpu().numpy()
            metrics['dream'] = wandb.Video(vid, fps=10, format="mp4")

        return metrics

class ModWorldModel(nn.Module):
    """ World model for the actor, of the environment """

    def __init__(self, obs_space, stack_act_space, stack_eye_space, eye_cadence, 
                 y_dim, z_dim, intr_mode, num_pos_freqs, encoder, projector, predictor,
                trans_predictor, rew_predictor, term_predictor, idyn_predictor, contrastive, sim_coef, var_coef, cov_coef,
                rew_coef, term_coef, eye_bounds_cfg, *, compile_, device=None):
        super().__init__()

        if not (isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 4):
            raise ValueError('Observation Space is not supported')

        if not isinstance(stack_act_space, gym.spaces.MultiDiscrete):
            raise TypeError('Action space is not supported')

        self.obs_space = obs_space
        self.stack_act_space = stack_act_space
        flat_stack_act_space = gym.spaces.flatten_space(stack_act_space)

        self.stack_eye_space = stack_eye_space
        flat_stack_eye_space = gym.spaces.flatten_space(stack_eye_space)

        self.eye_cadence = eye_cadence

        pos_freqs = (2.0 ** torch.arange(num_pos_freqs, dtype=torch.float32, device=device)) * (0.5 * math.pi)
        self.register_buffer('pos_freqs', pos_freqs)
        self.eye_pos_dim = 2 + 4 * num_pos_freqs

        num_frames, h, _, c = obs_space.shape
        o_dim = num_frames * c
        o_res = h
        g_dim = flat_stack_act_space.shape[0]
        e_dim = flat_stack_eye_space.shape[0]
        a_dim = g_dim + e_dim

        self.o_dim = o_dim
        self.y_dim = y_dim
        self.z_dim = z_dim
        self.a_dim = a_dim
        self.single_g_dim = g_dim // len(stack_act_space.nvec)
        self.single_e_dim = e_dim // len(stack_eye_space.nvec)

        self.intr_mode = intr_mode

        self.encoder = compile_(nn.Sequential(*nets.cnn(o_dim, o_res, y_dim, **encoder, memory_format=torch.channels_last, device=device)))
        self.projector = compile_(nets.VectorMLP(y_dim, z_dim, **projector, device=device))
        self.predictor = compile_(nets.VectorMLP(z_dim + a_dim, z_dim, **predictor, device=device))
        self.trans_predictor = compile_(nets.VectorMLP(y_dim + a_dim + self.eye_pos_dim, y_dim, **trans_predictor, device=device))
        self.rew_predictor = compile_(nets.ScalarMLP(2 * y_dim + a_dim + self.eye_pos_dim, **rew_predictor, device=device))
        self.term_predictor = compile_(nets.ScalarMLP(2 * y_dim + a_dim + self.eye_pos_dim, **term_predictor, device=device))

        # These predictors are for inverse dynamics
        # action priors are used to prevent adversarial guessing by idyn_predictor in static corners/edges
        self.idyn_predictor = compile_(nets.VectorMLP(2 * y_dim + self.single_e_dim, self.single_g_dim, **idyn_predictor, device=device))

        # predictors for action controllability
        # self.ensemble_predictor = compile_(nets.BatchedEnsembleModule(y_dim, a_dim, 512, num_heads=5, device=device))

        self.contrastive = contrastive
        self.sim_coef = sim_coef
        self.var_coef = var_coef
        self.cov_coef = cov_coef
        self.rew_coef = rew_coef
        self.term_coef = term_coef

        # Eye bounds helper
        if eye_bounds_cfg is not None:
            self.eye_bounds = nets.EyeBoundsHelper(
                frame_shape=eye_bounds_cfg['frame_shape'],
                patch_size=eye_bounds_cfg['patch_size'],
                mov_scale=eye_bounds_cfg['mov_scale'],
                device=device
            )
        else:
            self.eye_bounds = None

    def representation_modules(self):
        return (self.encoder, self.projector, self.predictor, self.rew_predictor, self.term_predictor)

    def transition_modules(self):
        return (self.trans_predictor, self.idyn_predictor)

    # def ensemble_modules(self):
    #     return (self.ensemble_predictor,)

    @torch.no_grad()
    def preprocess(self, o, dtype=None):
        if dtype is None:
            dtype = torch.float

        # (B, F, H, W, C) -> (B, F * C, H, W) F=num frames in the action stack
        o = o.detach().permute(0, 1, 4, 2, 3).flatten(1,2)

        if o.dtype != dtype:
            was_uint8 = (o.dtype == torch.uint8)
            o = o.to(dtype=dtype, memory_format=torch.channels_last)
            if was_uint8:
                # Ensure the values are [0,1] floating point
                o = o / 255
        else:
            o = o.to(memory_format=torch.channels_last)
        return o

    @torch.no_grad()
    def flatten_actions(self, stacked_a, dtype=None):
        if dtype is None:
            dtype = torch.float
        flat_a = utils.space_flatten(self.stack_act_space, stacked_a, dtype=dtype)
        return flat_a

    @torch.no_grad()
    def flatten_eye(self, stacked_e, dtype=None):
        if dtype is None:
            dtype = torch.float
        flat_e = utils.space_flatten(self.stack_eye_space, stacked_e, dtype=dtype)
        return flat_e

    @torch.no_grad()
    def encode(self, o, dtype=None):
        o = self.preprocess(o, dtype=dtype)
        y = self.encoder(o)
        return y

    @torch.no_grad()
    def extract_eye_pos(self, o):
        if self.eye_bounds is None:
            return None
        o_proc = self.preprocess(o, dtype=torch.float32)
        return self.eye_bounds.get_pos(o_proc)

    @torch.no_grad()
    def get_eye_valid_mask(self, o):
        eye_pos = self.extract_eye_pos(o)
        if eye_pos is None:
            return None
        return self.eye_bounds.valid_mask(eye_pos[0], eye_pos[1])

    def encode_eye_pos(self, norm_eye_pos: torch.Tensor) -> torch.Tensor:
        if self.eye_pos_dim == 2:
            return norm_eye_pos
        angles = norm_eye_pos.float().unsqueeze(-1) * self.pos_freqs
        sin_f = torch.sin(angles).flatten(-2)
        cos_f = torch.cos(angles).flatten(-2)
        out = torch.cat([norm_eye_pos.float(), sin_f, cos_f], dim=-1)
        return out.to(norm_eye_pos.dtype)

    def _idm_rs(self, y, next_y, stacked_a, stacked_e, g_log_probs):
        # Compute the idyn rewards, from idyn - action prior estimates
        a_t = stacked_a[:, -1].long()
        e_t = stacked_e[:, -1].long()
        e_t_onehot = F.one_hot(e_t, num_classes=self.single_e_dim).to(y.dtype)

        idyn_inp = torch.cat([y, next_y, e_t_onehot], dim=-1)

        idyn_logp = F.log_softmax(self.idyn_predictor(idyn_inp).float(), dim=-1)
        ap_logp = g_log_probs.detach().float()

        idx = a_t.unsqueeze(-1)
        r_idm = idyn_logp.gather(-1, idx).squeeze(-1) - ap_logp.gather(-1, idx).squeeze(-1)
        return r_idm.clamp(min=0.0, max=math.log(self.single_g_dim))

    def _ctrl_rs(self, next_y, norm_eye_pos, stacked_a, stacked_e, num_probes=5, use_std=True):
        """
        Replaces ensemble predictor rewards.

        Ideally, we prevent bias towards an action's imagined reward
        by counteracting it with (hopefully the same bias) with random
        sampled other actions. Only actions with real grounded rewards
        should break through versus their counterfactuals (since the 
        'fake' imagined ones shouldn't average out the real ones)/
        """
        b = next_y.shape[0]
        device = next_y.device
        act_space = self.stack_act_space.nvec[0]

        cf_a = torch.randint(0, act_space, (num_probes, b), device=device)

        # change stacked actions from [B, stack] to [K, B, stack], and add new counterfactual action
        prev_a = stacked_a[:, 1:].unsqueeze(0).expand(num_probes, -1, -1)
        cf_stacked_a = torch.cat([prev_a, cf_a.unsqueeze(-1)], dim=-1)

        # Use all-zero fixation eye stack so e_t cannot leak into counterfactual variance
        # We want to reward fixating on the 'correct' next state, not reward moving from 
        #   the current state. This encourages the eye to jitter around.
        zero_e = torch.zeros_like(stacked_e)
        flat_zero_e = self.flatten_eye(zero_e, dtype=next_y.dtype)

        # Flatten back to [K*B, stack] to fit the original size for prediction
        flat_cf_a = self.flatten_actions(cf_stacked_a.reshape(num_probes * b, -1), dtype=next_y.dtype)
        y_exp = next_y.unsqueeze(0).expand(num_probes, -1, -1).reshape(num_probes * b, -1)
        pos_emb = self.encode_eye_pos(norm_eye_pos).to(next_y.dtype)
        pos_exp = pos_emb.unsqueeze(0).expand(num_probes, -1, -1).reshape(num_probes * b, -1)
        e_exp = flat_zero_e.unsqueeze(0).expand(num_probes, -1, -1).reshape(num_probes * b, -1)

        # Make prediction with flattened y, a, e; then reshape back to [K, B, ...]
        cf_inp = torch.cat([y_exp, pos_exp, flat_cf_a, e_exp], dim=-1)
        cf_deltas = self.trans_predictor(cf_inp).reshape(num_probes, b, -1)

        # Get the mean variance across B on K
        ctrl_var = cf_deltas.float().var(dim=0, unbiased=False).mean(dim=-1)
        if use_std:
            return ctrl_var.clamp_min(1e-8).sqrt()
        return ctrl_var

    @torch.no_grad()
    def imagine(self, agent, horizon, start_y, start_cont_mask=None, start_eye_pos=None):
        assert not self.training

        y = start_y
        if start_cont_mask is not None:
            y = start_cont_mask.apply(y)
        # We need a random starting phase for the eye cadence.
        eye_step = torch.randint(0, self.eye_cadence, (y.shape[0],), device=y.device)
        agent_state = agent.start(eye_step=eye_step)
        cont_mask = start_cont_mask
        eye_pos = start_eye_pos
        if eye_pos is not None:
            norm_eye_pos = self.eye_bounds.norm_pos(eye_pos[0], eye_pos[1], y.dtype)
            pos_emb = self.encode_eye_pos(norm_eye_pos)
        else:
            norm_eye_pos = None
            pos_emb = None
        history = []


        # This needs to be parallel with sh in AC
        # We don't want to pollute the values with eye actions we intend to ignore past a certain horizon point.
        sh = 5
        for t in range(horizon):
            # Create mask from the initial position of the eye by the time y is fed here.
            if eye_pos is not None:
                e_valid_mask = self.eye_bounds.valid_mask(eye_pos[0], eye_pos[1])
            else:
                e_valid_mask = None

            cur_eye_step = agent_state.eye_step
            if cont_mask is not None:
                cur_eye_step = cont_mask.apply(cur_eye_step)
            is_eye_step = (cur_eye_step % self.eye_cadence) == 0

            a, stacked_a, e, stacked_e, next_agent_state = agent.act(agent_state, cont_mask, y, e_valid_mask=e_valid_mask, pos_emb=pos_emb)

            if  agent.center_gaze or t >= sh:
                e = torch.zeros_like(e)
                stacked_e = torch.zeros_like(stacked_e)
                is_eye_step = torch.zeros_like(is_eye_step)

            if eye_pos is not None:
                next_eye_pos = self.eye_bounds.step_pos(eye_pos[0], eye_pos[1], e)
                next_norm_eye_pos = self.eye_bounds.norm_pos(next_eye_pos[0], next_eye_pos[1], y.dtype)
                next_pos_emb = self.encode_eye_pos(next_norm_eye_pos)
            else:
                next_eye_pos = None
                next_norm_eye_pos = None
                next_pos_emb = None

            flat_a = self.flatten_actions(stacked_a, dtype=y.dtype)
            flat_e = self.flatten_eye(stacked_e, dtype=y.dtype)
            inp = torch.cat([y, pos_emb, flat_a, flat_e], -1)

            # Skip connection residuals
            next_y = y + self.trans_predictor(inp)

            # Ensemble prediction rewards for intrinsic reward
            if agent.center_gaze or self.intr_mode == 'none':
                intr_r = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
            elif self.intr_mode == 'sugarl':
                g_log_probs, _, _, _ = agent.policy.actor.get_stats(y, pos_emb=pos_emb)
                intr_r = self._idm_rs(y, next_y, stacked_a, stacked_e, g_log_probs)
            elif self.intr_mode == 'ctrl':
                intr_r = self._ctrl_rs(next_y, next_norm_eye_pos, stacked_a, stacked_e)
            else:
                raise ValueError(f"Unknown intr_mode: {self.intr_mode}.")

            inp = torch.cat([y, pos_emb, flat_a, flat_e, next_y], -1)
            next_r = self.rew_predictor(inp)
            next_term = self.term_predictor(inp)

            history.append([y, a, stacked_a, e, stacked_e, e_valid_mask, next_y, next_r, intr_r, next_term, is_eye_step, pos_emb, next_pos_emb])

            next_cont_mask = utils.get_mask(1 - next_term.float())
            y = next_cont_mask.apply(next_y)
            agent_state = next_agent_state
            cont_mask = next_cont_mask
            eye_pos = next_eye_pos
            norm_eye_pos = next_norm_eye_pos
            pos_emb = next_pos_emb

        return tuple(map(tuple, zip(*history)))

    # By this time, we have preprocessed observations from B, F, C, H, W to
    # B, F * C, H, W
    def representation_loss(self, ot, next_ot, flat_a, flat_e, next_r, next_term, norm_eye_pos):
        """ Loss in the predicted representation of the WM. """

        assert self.training

        yt = self.encoder(ot)
        z = self.projector(yt)

        next_yt = self.encoder(next_ot)
        next_z = self.projector(next_yt)

        # var/covar regularization terms
        var_loss1, cov_loss1, std1 = utils.var_covar_loss(z, contrastive=self.contrastive)
        var_loss2, cov_loss2, std2 = utils.var_covar_loss(next_z, contrastive=self.contrastive)
        var_loss = (var_loss1 + var_loss2) / 2
        cov_loss = (cov_loss1 + cov_loss2) / 2

        # Similarity between predicted z and actual z
        inp = torch.cat([z, flat_a, flat_e], -1)
        pred_z = self.predictor(inp)
        sim_loss = self.predictor.loss(pred_z, next_z)

        pos_emb = self.encode_eye_pos(norm_eye_pos)
        inp = torch.cat([yt, pos_emb, flat_a, flat_e, next_yt], -1)
        reward_stats = self.rew_predictor.get_stats(inp, full_precision=True)
        reward_loss = self.rew_predictor.loss(reward_stats, next_r)
        term_stats = self.term_predictor.get_stats(inp, full_precision=True)
        term_loss = self.term_predictor.loss(term_stats, next_term)

        repr_loss = self.sim_coef * sim_loss + self.var_coef * var_loss + self.cov_coef * cov_loss + \
            self.rew_coef * reward_loss + self.term_coef * term_loss

        pred_r = self.rew_predictor.predict(reward_stats)
        pred_term = self.term_predictor.predict(term_stats)
        if pred_term.dtype != torch.bool:
            pred_term = pred_term > 0.5

        metrics = {
            'z_sim_loss': sim_loss,
            'z_var_loss': var_loss,
            'z_cov_loss': cov_loss,
            'reward_loss': reward_loss,
            'terminal_loss': term_loss,
            'representation_loss': repr_loss,
            'z_std': ((std1 - std2) / 2).mean(),
            'reward_mae': (pred_r - next_r).abs().mean(),
            'terminal_acc': (pred_term == next_term).float().mean()
        }
        return repr_loss, metrics, yt, next_yt

    def transition_loss(self, y, flat_a, flat_e, next_y, norm_eye_pos, cur_e=None):
        """ Transition loss for model """
        pos_emb = self.encode_eye_pos(norm_eye_pos)
        inp = torch.cat([y, pos_emb, flat_a, flat_e], -1)

        # Another skip connection residual
        pred_y = y + self.trans_predictor(inp)
        trans_loss = self.trans_predictor.loss(pred_y, next_y)

        metrics = {
            'transition_loss': trans_loss,
            'y_std': y.detach().float().std(dim=0).mean(),
            'y_mse': F.mse_loss(y, next_y),
            'y_norm': (torch.linalg.vector_norm(y, dim=-1).mean() +
                torch.linalg.vector_norm(next_y, dim=-1).mean()) / 2,
            'transition_mae': F.l1_loss(pred_y, next_y)
        }

        if cur_e is not None:
            with torch.no_grad():
                per_sample_trans = F.mse_loss(pred_y, next_y, reduction='none').mean(dim=-1)
                per_sample_y_mse = F.mse_loss(y, next_y, reduction='none').mean(dim=-1)

                is_sacc = (cur_e != 0).float()
                is_fix = 1.0 - is_sacc

                sacc_count = is_sacc.sum().clamp(min=1.0)
                fix_count = is_fix.sum().clamp(min=1.0)

                metrics.update({
                    'transition_loss_fix': (per_sample_trans * is_fix).sum() / fix_count,
                    'transition_loss_sacc': (per_sample_trans * is_sacc).sum() / sacc_count,
                    'y_mse_fix': (per_sample_y_mse * is_fix).sum() / fix_count,
                    'y_mse_sacc': (per_sample_y_mse * is_sacc).sum() / sacc_count,
                    'sacc_branch_frac': is_sacc.mean()
                })

        return trans_loss, metrics

class ModWorldModelTrainer:

    def __init__(self, wm, replay_buffer, batch_size, augmentation, repr_optim, trans_optim, 
                debug, init_steps, eval_mode, total_its, rng, *, autocast, compile_):

        if eval_mode not in ('none', 'decoder'):
            raise ValueError("World Model eval_mode must be: (none, decoder)")

        self.wm = wm
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size

        self.augmentation = compile_(nets.augmentation(augmentation))

        self.repr_optim = nets.Optimizer(nn.ModuleList(wm.representation_modules()), **repr_optim, total_its=total_its, autocast=autocast)
        self.trans_optim = nets.Optimizer(nn.ModuleList(wm.transition_modules()), **trans_optim, total_its=total_its, autocast=autocast)
        # self.ensemble_optim = nets.Optimizer(nn.ModuleList(wm.ensemble_modules()), **ensemble_optim, total_its=total_its, autocast=autocast)

        self.init_steps = init_steps
        self.eval_mode = eval_mode
        self.total_its = total_its
        self.dream_horizon = debug['dream_horizon']
        self.rng = rng
        self.autocast = autocast

        if eval_mode == 'decoder':
            # We only want the first 3-4 channels, ignoring the coordconv channels (if present)
            _, _, _, channels = wm.obs_space.shape
            self.decoder_channels = 4 if channels in (4, 6) else 3
            device = next(wm.parameters()).device
            self.decoder = compile_(nn.Sequential(*nets.transpose_cnn(
                wm.y_dim, self.decoder_channels, **debug['decoder'], memory_format=torch.channels_last, device=device
            )))
            self.decoder_optim = nets.Optimizer(self.decoder, **debug['optimizer'], total_its=total_its, autocast=autocast)
        elif eval_mode != 'none':
            raise ValueError("Invalid eval mode")

        self._optimize = compile_(self._optimize)
        self._optimize_decoder = compile_(self._optimize_decoder)

    def _get_viz_target(self, o):
        """ Given a (RGB, (GRAY), (CCY, CCX)) observation, get the part without the CoordConv channels """
        num_frames = self.wm.obs_space.shape[0]
        return o.unflatten(1, (num_frames, -1))[:, -1, :self.decoder_channels]

    # Remember that we have B, F, C, H, W for our observation.
    def _optimize(self, o, stacked_a, stacked_e, next_r, next_term, next_o, it):
        wm = self.wm

        # Representation loss
        autocast = self.autocast()
        with autocast:
            with torch.no_grad():
                dtype = torch.half if autocast._enabled else torch.float

                o = wm.preprocess(o, dtype=dtype)
                next_o = wm.preprocess(next_o, dtype=dtype)

                eye_y, eye_x = wm.eye_bounds.get_pos(o)
                norm_eye_pos = wm.eye_bounds.norm_pos(eye_y, eye_x, dtype=dtype)

                ot = self.augmentation(o)
                next_ot = self.augmentation(next_o)

                # Actions are two-D in the stack (B, Act_stack) (ex: [[0, 0, 3, 4]])
                flat_a = wm.flatten_actions(stacked_a, dtype=dtype)
                flat_e = wm.flatten_eye(stacked_e, dtype=dtype)

            repr_loss, repr_loss_metrics, yt, next_yt = wm.representation_loss(ot, next_ot, flat_a, flat_e, next_r, next_term, norm_eye_pos)

        # Transition loss (includes idyn+action prior losses)
        with self.autocast():
            if isinstance(self.augmentation, nn.Identity):
                y = yt.detach()
                next_y = next_yt.detach()
            else:
                wm.encoder.eval()
                with torch.no_grad():
                    y = wm.encoder(o)
                    next_y = wm.encoder(next_o)

            # cont_mask = (1 - next_term.float()).reshape(-1)
            # ensemble_loss, ensemble_metrics = wm.ensemble_predictor.loss(y.detach(), flat_a, flat_e, next_y, cont_mask)
            # Get the last eye action and pass to the transition loss
            trans_loss, trans_loss_metrics = wm.transition_loss(y, flat_a, flat_e, next_y, norm_eye_pos, cur_e=stacked_e[..., -1])

            # Add idyn+action prediction training
            idyn_yt = yt.detach()
            idyn_next_yt = next_yt.detach()

            # If we don't have augmentations, we'll need to purturb y, next_y
            if isinstance(self.augmentation, nn.Identity):
                idyn_yt = idyn_yt + 0.05 * torch.randn_like(idyn_yt)
                idyn_next_yt = idyn_next_yt + 0.05 * torch.randn_like(idyn_next_yt)

            a_t = stacked_a[:, -1].long()
            e_t_onehot = F.one_hot(stacked_e[:, -1].long(), num_classes=wm.single_e_dim).to(y.dtype)

            idyn_logits = wm.idyn_predictor(torch.cat([idyn_yt, idyn_next_yt, e_t_onehot], dim=-1))

            valid = (~next_term.bool().squeeze(-1)).float()
            idyn_mask = utils.Mask(valid, valid.sum(), complete=False)
            idyn_loss = wm.idyn_predictor.loss(idyn_logits, a_t, mask=idyn_mask)

            trans_loss = trans_loss + idyn_loss
            trans_loss_metrics.update({
                'idyn_loss': idyn_loss.detach(),
                'idyn_info_gain': (math.log(wm.single_g_dim) - idyn_loss).detach()
            })

            # Helpful to log the rewards of static regions (like corners) vs dynamic ones.
            with torch.no_grad():
                # Shape of O: [B, F*C, H, W]
                # Compute per-transition r_idm on the batch
                idyn_logp = F.log_softmax(idyn_logits.float(), dim=-1)
                uniform_logp = -math.log(wm.single_g_dim)
                idx = a_t.long().unsqueeze(-1)
                r_batch = idyn_logp.gather(-1, idx).squeeze(-1) - uniform_logp
                r_batch_clamped = r_batch.clamp(min=0.0, max=math.log(wm.single_g_dim))

                b = norm_eye_pos.shape[0]
                gaze_dist = norm_eye_pos.float().abs().max(dim=-1).values

                sorted_dist = gaze_dist.sort().values
                center_thresh = sorted_dist[b // 4]
                border_thresh = sorted_dist[(3 * b) // 4]

                center_w = ((gaze_dist <= center_thresh) & valid.bool()).float()[:256]
                border_w = ((gaze_dist >= border_thresh) & valid.bool()).float()[:256]

                r_idm_center = (r_batch_clamped[:256] * center_w).sum() / center_w.sum().clamp(min=1.0)
                r_idm_border = (r_batch_clamped[:256] * border_w).sum() / border_w.sum().clamp(min=1.0)

                # Compute per-transition ctrl_rs on the same batch
                ctrl_batch = wm._ctrl_rs(y[:256].detach(), norm_eye_pos[:256], stacked_a[:256], stacked_e[:256])

                ctrl_center = (ctrl_batch * center_w).sum() / center_w.sum().clamp(min=1.0)
                ctrl_border = (ctrl_batch * border_w).sum() / border_w.sum().clamp(min=1.0)

                trans_loss_metrics.update({
                    'r_idm_center': r_idm_center,
                    'r_idm_border': r_idm_border,
                    'r_ctrl_center': ctrl_center,
                    'r_ctrl_border': ctrl_border
                })

        # Optimize WM
        self.repr_optim.step(repr_loss, self.batch_size, it)
        self.trans_optim.step(trans_loss, self.batch_size, it)
        # self.ensemble_optim.step(ensemble_loss, self.batch_size, it)
        metrics = {**repr_loss_metrics, **trans_loss_metrics}
        return metrics, y

    def _optimize_decoder(self, o, y, it):
        autocast = self.autocast()
        metrics = {}
        with autocast:
            dtype = torch.half if autocast._enabled else torch.float
            o = self.wm.preprocess(o, dtype=dtype)
            t = self._get_viz_target(o)
            recon = self.decoder(y.detach())
            rgb_loss = F.mse_loss(recon[:, :3].float(), t[:, :3], reduction='none').sum([-3, -2, -1]).mean()
            if self.decoder_channels == 4:
                gray_loss = F.mse_loss(recon[:, 3:4].float(), t[:, 3:4], reduction='none').sum([-3, -2, -1]).mean() 
                metrics['rgb_loss'] = rgb_loss
                metrics['gray_loss'] = gray_loss
                loss = rgb_loss + gray_loss
                metrics['decoder_loss'] = loss
            else:
                loss = rgb_loss
                metrics['decoder_loss'] = loss
        self.decoder_optim.step(loss, o.shape[0], it)
        return metrics

    def train(self, it):
        """ Train for a single iteration of the world model. """
        idx = self.replay_buffer.sample_idx(self.batch_size, self.rng)
        o, stacked_a, stacked_e, next_r, next_term, next_o = self.replay_buffer.get(idx, 'o', 'a', 'e', 'next_r', 'next_term', 'next_o')

        self.wm.train()
        metrics, y = self._optimize(o, stacked_a, stacked_e, next_r, next_term, next_o, it)

        if self.eval_mode == 'decoder':
            self.decoder.train()
            decoder_metrics = self._optimize_decoder(o, y, it)
            metrics.update(decoder_metrics)

        # Get eye mask for initial observation (with position in coordconv)
        start_eye_pos = self.wm.extract_eye_pos(o)
        return metrics, y, start_eye_pos

    @torch.no_grad()
    def evaluate(self, agent, seed):
        """ Evaluation for the WM: saccade decoder """
        if self.eval_mode != 'decoder':
            return {}

        wm, decoder, replay_buffer = self.wm, self.decoder, self.replay_buffer
        metrics = {}

        eval_rng = np.random.Generator(np.random.PCG64(seed))

        def viz_saccadic(x):
            # View input frames (B, 3/4 Channels, H, W)
            x = x[:, :self.decoder_channels].float().clamp(0.0, 1.0)
            if x.shape[1] == 3:
                return x
            rgb = x[:, :3]
            gray = x[:, 3:4].repeat(1, 3, 1, 1)
            return torch.cat([rgb, gray], dim=-1)

        wm.eval()
        decoder.eval()
        with self.autocast():
            # Select some fixed, some random observations from buffer, and visualize using decoder
            num_obs = 3
            fixed_idx = torch.linspace(0, self.init_steps, num_obs).long()
            fixed_o, fixed_term, fixed_trunc = replay_buffer.get(fixed_idx, 'next_o', 'next_term', 'next_trunc')
            random_idx = eval_rng.choice(len(replay_buffer), num_obs, replace=False)
            random_o, random_term, random_trunc = replay_buffer.get(random_idx, 'next_o', 'next_term', 'next_trunc')
            o = torch.cat([fixed_o, random_o], 0)
            term = torch.cat([fixed_term, random_term], 0)
            trunc = torch.cat([fixed_trunc, random_trunc], 0)
            cont_mask = utils.get_mask(~(term | trunc))

            y = wm.encode(o)
            ohat = decoder(y)

            start_eye_pos = wm.extract_eye_pos(o)
            o = wm.preprocess(o, dtype=ohat.dtype)
            o_viz = self._get_viz_target(o)

            # Visualize reconstructions
            img = torch.cat([viz_saccadic(o_viz), viz_saccadic(ohat)], 0)
            img = make_grid(img, nrow=num_obs * 2)
            img = (img.permute(1, 2, 0) * 255.).byte().cpu().numpy()
            metrics['recons'] = wandb.Image(img)

            ys = wm.imagine(agent, self.dream_horizon, y, cont_mask, start_eye_pos)[0]
            ys = torch.stack(ys, 0)
            ohat = utils.apply_seq(decoder, ys)

            # Make video
            vid = utils.apply_seq(viz_saccadic, ohat)
            vid = [make_grid(vid[t], nrow=num_obs) for t in range(vid.shape[0])]
            vid.append(torch.zeros_like(vid[-1]))
            vid = torch.stack(vid, 0)
            vid = (vid * 255.).byte().cpu().numpy()
            metrics['dream'] = wandb.Video(vid, fps=10, format="mp4")

        return metrics

class SaccWorldModel(nn.Module):
    """ World model for the actor, of the environment """

    def __init__(self, obs_space, stack_act_space, stack_eye_space, y_dim, z_dim, sacc_resolution, sacc_zooms, 
                 encoder, projector, predictor, trans_predictor, rew_predictor, term_predictor, 
                 contrastive, sim_coef, var_coef, cov_coef,
                rew_coef, term_coef, *, compile_, device=None):
        super().__init__()

        if not (isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 4):
            raise ValueError('Observation Space is not supported')

        if not isinstance(stack_act_space, gym.spaces.MultiDiscrete):
            raise TypeError('Action space is not supported')

        self.obs_space = obs_space
        self.stack_act_space = stack_act_space
        # Note this doesn't cover batch dimensions.
        flat_stack_act_space = gym.spaces.flatten_space(stack_act_space)

        self.stack_eye_space = stack_eye_space
        # Note this doesn't cover batch dimensions.
        flat_eye_space = math.prod(stack_eye_space)

        num_frames, self.frame_height, self.frame_width, c = obs_space.shape

        o_dim = num_frames * c * len(sacc_zooms)
        o_res = sacc_resolution

        # This quantity changes with selection of saccade position
        # The saccade predictor predicts (mean, std) of eye position, so 2 extra dims
        a_dim = flat_stack_act_space.shape[0] + flat_eye_space

        self.o_dim = o_dim
        self.y_dim = y_dim
        self.z_dim = z_dim

        self.encoder = compile_(nn.Sequential(*nets.cnn(o_dim, o_res, y_dim, **encoder, memory_format=torch.channels_last, device=device)))
        self.projector = compile_(nets.VectorMLP(y_dim, z_dim, **projector, device=device))
        self.predictor = compile_(nets.VectorMLP(z_dim + a_dim, z_dim, **predictor, device=device))
        self.trans_predictor = compile_(nets.VectorMLP(y_dim + a_dim, y_dim, **trans_predictor, device=device))
        self.rew_predictor = compile_(nets.ScalarMLP(2 * y_dim + a_dim, **rew_predictor, device=device))
        self.term_predictor = compile_(nets.ScalarMLP(2 * y_dim + a_dim, **term_predictor, device=device))

        self.eye_patch = nets.EyePatch(o_res)
        self.sacc_zooms = sacc_zooms

        self.contrastive = contrastive
        self.sim_coef = sim_coef
        self.var_coef = var_coef
        self.cov_coef = cov_coef
        self.rew_coef = rew_coef
        self.term_coef = term_coef

    def representation_modules(self):
        return (self.encoder, self.projector, self.predictor, self.rew_predictor, self.term_predictor)

    def transition_modules(self):
        return (self.trans_predictor,)

    @torch.no_grad()
    def preprocess(self, o, eye, dtype=None):
        """
        Preprocessing now involves taking the raw input, and getting the
        different resolution patches.
        """
        if dtype is None:
            dtype = torch.float

        # (B, F, H, W, C) -> (B, F * C, H, W) F=num frames in the action stack
        o = o.detach().permute(0, 1, 4, 2, 3)
        # print(f"Original observation: {o.shape}")

        if o.dtype != dtype:
            was_uint8 = (o.dtype == torch.uint8)
            o = o.to(dtype=dtype, memory_format=torch.channels_last)
            if was_uint8:
                # Ensure the values are [0,1] floating point
                o = o / 255
        else:
            o = o.to(memory_format=torch.channels_last)

        # Normalize the eye coordinates (from [0,255] to [-1, 1])
        eye = utils.norm_coords(eye, self.frame_height, self.frame_width)

        # Add saccade patches, then flatten
        o = self.eye_patch(o, eye, self.sacc_zooms)
        # print(f"New observation post-eyepatch: {o.shape}")

        # Flatten F, C dims so we end up with (B, F*C, H, W)
        o = o.flatten(1,2)
        return o

    @torch.no_grad()
    def flatten_actions(self, stacked_a, dtype=None):
        if dtype is None:
            dtype = torch.float
        flat_a = utils.space_flatten(self.stack_act_space, stacked_a, dtype=dtype)
        return flat_a

    @torch.no_grad()
    def encode(self, o, eye, dtype=None):
        o = self.preprocess(o, eye, dtype=dtype)
        y = self.encoder(o)
        return y

    @torch.no_grad()
    def imagine(self, agent, horizon, start_y, start_cont_mask=None):
        assert not self.training

        y = start_y
        if start_cont_mask is not None:
            y = start_cont_mask.apply(y)
        agent_state = agent.start()
        cont_mask = start_cont_mask
        history = []

        for t in range(horizon):
            a, stacked_a, stacked_e, next_agent_state = agent.act(agent_state, cont_mask, y)
            flat_a = self.flatten_actions(stacked_a, dtype=y.dtype)
            flat_e = utils.flatten_structure(stacked_e)
            inp = torch.cat([y, flat_a, flat_e], -1)

            # Skip connection residuals
            next_y = y + self.trans_predictor(inp)

            inp = torch.cat([y, flat_a, flat_e, next_y], -1)
            next_r = self.rew_predictor(inp)
            next_term = self.term_predictor(inp)

            history.append([y, a, stacked_a, stacked_e, next_y, next_r, next_term])

            next_cont_mask = utils.get_mask(1 - next_term.float())
            y = next_cont_mask.apply(next_y)
            agent_state = next_agent_state
            cont_mask = next_cont_mask

        return tuple(map(tuple, zip(*history)))

    # By this time, we have preprocessed observations from B, F, C, H, W to
    # B, F * C, H, W
    def representation_loss(self, ot, next_ot, flat_a, flat_e, next_r, next_term):
        """ Loss in the predicted representation of the WM. """

        assert self.training

        yt = self.encoder(ot)
        z = self.projector(yt)

        next_yt = self.encoder(next_ot)
        next_z = self.projector(next_yt)

        # var/covar regularization terms
        var_loss1, cov_loss1, std1 = utils.var_covar_loss(z, contrastive=self.contrastive)
        var_loss2, cov_loss2, std2 = utils.var_covar_loss(next_z, contrastive=self.contrastive)
        var_loss = (var_loss1 + var_loss2) / 2
        cov_loss = (cov_loss1 + cov_loss2) / 2

        # Similarity between predicted z and actual z
        inp = torch.cat([z, flat_a, flat_e], -1)
        pred_z = self.predictor(inp)
        sim_loss = self.predictor.loss(pred_z, next_z)

        inp = torch.cat([yt, flat_a, flat_e, next_yt], -1)
        reward_stats = self.rew_predictor.get_stats(inp, full_precision=True)
        reward_loss = self.rew_predictor.loss(reward_stats, next_r)
        term_stats = self.term_predictor.get_stats(inp, full_precision=True)
        term_loss = self.term_predictor.loss(term_stats, next_term)

        repr_loss = self.sim_coef * sim_loss + self.var_coef * var_loss + self.cov_coef * cov_loss + \
            self.rew_coef * reward_loss + self.term_coef * term_loss

        pred_r = self.rew_predictor.predict(reward_stats)
        pred_term = self.term_predictor.predict(term_stats)
        if pred_term.dtype != torch.bool:
            pred_term = pred_term > 0.5

        metrics = {
            'z_sim_loss': sim_loss,
            'z_var_loss': var_loss,
            'z_cov_loss': cov_loss,
            'reward_loss': reward_loss,
            'terminal_loss': term_loss,
            'representation_loss': repr_loss,
            'z_std': ((std1 - std2) / 2).mean(),
            'reward_mae': (pred_r - next_r).abs().mean(),
            'terminal_acc': (pred_term == next_term).float().mean()
        }
        return repr_loss, metrics, yt, next_yt

    def transition_loss(self, y, flat_a, flat_e, next_y):
        """ Transition loss for model """
        inp = torch.cat([y, flat_a, flat_e], -1)

        # Another skip connection residual
        pred_y = y + self.trans_predictor(inp)
        trans_loss = self.trans_predictor.loss(pred_y, next_y)

        metrics = {
            'transition_loss': trans_loss,
            'y_mse': F.mse_loss(y, next_y),
            'y_norm': (torch.linalg.vector_norm(y, dim=-1).mean() +
                torch.linalg.vector_norm(next_y, dim=-1).mean()) / 2,
            'transition_mae': F.l1_loss(pred_y, next_y)
        }
        return trans_loss, metrics

class SaccWorldModelTrainer:

    def __init__(self, wm, replay_buffer, batch_size, augmentation, repr_optim, trans_optim,
                debug, init_steps, eval_mode, total_its, rng, *, autocast, compile_):

        if eval_mode not in ('none', 'decoder'):
            raise ValueError("World Model eval_mode must be: (none, decoder)")

        self.wm = wm
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size

        self.augmentation = compile_(nets.augmentation(augmentation))

        self.repr_optim = nets.Optimizer(nn.ModuleList(wm.representation_modules()), **repr_optim, total_its=total_its, autocast=autocast)
        self.trans_optim = nets.Optimizer(nn.ModuleList(wm.transition_modules()), **trans_optim, total_its=total_its, autocast=autocast)

        self.init_steps = init_steps
        self.eval_mode = eval_mode
        self.total_its = total_its
        self.dream_horizon = debug['dream_horizon']
        self.rng = rng
        self.autocast = autocast

        if eval_mode == 'decoder':
            device = next(wm.parameters()).device
            self.decoder = compile_(nn.Sequential(*nets.transpose_cnn(
                wm.y_dim, wm.o_dim, **debug['decoder'], memory_format=torch.channels_last, device=device
            )))
            self.decoder_optim = nets.Optimizer(self.decoder, **debug['optimizer'], total_its=total_its, autocast=autocast)
        elif eval_mode != 'none':
            raise ValueError("Invalid eval mode")

        self._optimize = compile_(self._optimize)
        self._optimize_decoder = compile_(self._optimize_decoder)

    # Remember that we have B, F, C, H, W for our observation.
    # This is tricky, since for the current frame, we need the PREVIOUS eye action.
    #   The 'current' selected eye action is for the next observation.
    def _optimize(self, o, stacked_a, stacked_e, next_r, next_term, next_o, stacked_prev_e, it):
        wm = self.wm

        autocast = self.autocast()
        with autocast:
            with torch.no_grad():
                dtype = torch.half if autocast._enabled else torch.float

                o = wm.preprocess(o, stacked_prev_e, dtype=dtype)
                next_o = wm.preprocess(next_o, stacked_e, dtype=dtype)

                ot = self.augmentation(o)
                next_ot = self.augmentation(next_o)

                # Actions are two-D in the stack (B, Act_stack) (ex: [[0, 0, 3, 4]])
                flat_a = wm.flatten_actions(stacked_a, dtype=dtype)
                flat_e = utils.flatten_structure(stacked_e)

            repr_loss, repr_loss_metrics, yt, next_yt = wm.representation_loss(ot, next_ot, flat_a, flat_e, next_r, next_term)

        # Representation loss
        with self.autocast():
            if isinstance(self.augmentation, nn.Identity):
                y = yt.detach()
                next_y = next_yt.detach()
            else:
                wm.encoder.eval()
                with torch.no_grad():
                    y = wm.encoder(o)
                    next_y = wm.encoder(next_o)

            trans_loss, trans_loss_metrics = wm.transition_loss(y, flat_a, next_y)

        # Optimize WM
        self.repr_optim.step(repr_loss, self.batch_size, it)
        self.trans_optim.step(trans_loss, self.batch_size, it)
        metrics = {**repr_loss_metrics, **trans_loss_metrics}
        return metrics, y

    def _optimize_decoder(self, o, eye, y, it):
        autocast = self.autocast()
        with autocast:
            dtype = torch.half if autocast._enabled else torch.float
            o = self.wm.preprocess(o, eye, dtype=dtype)
            recon = self.decoder(y)
            loss = F.mse_loss(recon, o, reduction='none').sum([-3, -2, -1]).mean()
            metrics = {'decoder_loss': loss}
        self.decoder_optim.step(loss, o.shape[0], it)
        return metrics

    def train(self, it):
        """ Train for a single iteration of the world model. """
        idx = self.replay_buffer.sample_idx(self.batch_size, self.rng)
        o, stacked_eye, stacked_a, next_r, next_term, next_o, stacked_prev_eye = \
            self.replay_buffer.get(idx, 'o', 'eye', 'a', 'next_r', 'next_term', 'next_o', 'prev_eye')

        self.wm.train()
        metrics, y = self._optimize(o, stacked_a, stacked_eye, next_r, next_term, next_o, stacked_prev_eye, it)

        if self.eval_mode == 'decoder':
            self.decoder.train()
            decoder_metrics = self._optimize_decoder(o, y, it)
            metrics.update(decoder_metrics)

        return metrics, y

    # TODO: this may need to be modified for multi-res saccade patches. It's not as simple as the original.
    @torch.no_grad()
    def evaluate(self, agent, seed):
        """ Evaluation for the WM """
        if self.eval_mode != 'decoder':
            return {}

        wm, decoder, replay_buffer = self.wm, self.decoder, self.replay_buffer
        metrics = {}

        eval_rng = np.random.Generator(np.random.PCG64(seed))

        wm.eval()
        decoder.eval()
        with self.autocast():
            # Select some fixed, some random observations from buffer, and visualize using decoder
            num_obs = 3
            fixed_idx = torch.linspace(0, self.init_steps, num_obs).long()
            fixed_o, fixed_eye, fixed_term, fixed_trunc = replay_buffer.get(fixed_idx, 'next_o', 'next_eye', 'next_term', 'next_trunc')
            random_idx = eval_rng.choice(len(replay_buffer), num_obs, replace=False)
            random_o, random_eye, random_term, random_trunc = replay_buffer.get(random_idx, 'next_o', 'next_eye', 'next_term', 'next_trunc')
            o = torch.cat([fixed_o, random_o], 0)
            eye = torch.cat([fixed_eye, random_eye], 0)
            term = torch.cat([fixed_term, random_term], 0)
            trunc = torch.cat([fixed_trunc, random_trunc], 0)
            cont_mask = utils.get_mask(~(term | trunc))

            y = wm.encode(o, eye)
            ohat = decoder(y)

            num_frames = wm.obs_space.shape[0]
            o = wm.preprocess(o, eye, dtype=ohat.dtype)
            o, ohat = [x.unflatten(1, (num_frames, -1)) for x in (o, ohat)]

            # Visualize reconstructions
            img = torch.cat([utils.viz_obs(o), utils.viz_obs(ohat.clamp(0., 1.0))], 0)
            img = make_grid(img, nrow=num_obs * 2)
            img = (img.permute(1, 2, 0) * 255.).byte().cpu().numpy()
            metrics['recons'] = wandb.Image(img)

            ys = wm.imagine(agent, self.dream_horizon, y, cont_mask)[0]
            ys = torch.stack(ys, 0)
            ohat = utils.apply_seq(decoder, ys)
            ohat = ohat.unflatten(2, (num_frames, -1))

            # Make video
            vid = utils.apply_seq(utils.viz_obs, ohat.clamp(0., 1.))
            vid = [make_grid(vid[t], nrow=num_obs) for t in range(vid.shape[0])]
            vid.append(torch.zeros_like(vid[-1]))
            vid = torch.stack(vid, 0)
            vid = (vid * 255.).byte().cpu().numpy()
            metrics['dream'] = wandb.Video(vid, fps=10, format="mp4")

        return metrics
