"""
actor_critic.py

Author: Caleb Scott

---

NN Design of the AC module.

"""

# IMPORTS
import math

import torch
from torch import nn

from modules import nets, utils


# CLASSES
class ActorCriticPolicy(nn.Module):
    """ Actor-Critic for discrete action spaces (atari) """

    def __init__(self, x_dim, a_dim, actor, critic, *, compile_, device=None):
        super().__init__()
        self.actor = compile_(Actor(x_dim, a_dim, **actor, device=device))
        self.critic = compile_(nets.ScalarMLP(x_dim, **critic, device=device))

    @torch.no_grad()
    def forward(self, x, temperature=1):
        assert not self.actor.training
        a = self.actor(x, temperature=temperature)
        return a

    def create_trainer(self, config, *, total_its, rng, autocast, compile_):
        return ActorCriticTrainer(
            self,
            **config,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

class Actor(nn.Module):
    """ Actor for discrete action spaces (atari) """

    def __init__(self, x_dim, a_dim, dims, norm, act, init, out_init, device=None):
        super().__init__()
        modules, backbone_dim = nets.mlp(x_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        head = nn.Linear(backbone_dim, a_dim, bias=True, device=device)
        modules.append(nets.init_(head, out_init))
        self.mlp = nn.Sequential(*modules)

    def get_stats(self, inp, temperature=1, full_precision=False):
        logits = self.mlp(inp)
        if full_precision:
            logits = logits.type(torch.float32)
        if temperature != 1:
            logits = logits / temperature
        log_probs = torch.log_softmax(logits, -1)
        probs = torch.exp(log_probs)
        return log_probs, probs

    @torch.no_grad()
    def predict(self, stats):
        _, probs = stats
        sample = utils.sample_categorical(probs)
        return sample

    @torch.no_grad()
    def forward(self, x, temperature=1):
        stats = self.get_stats(x, temperature=temperature)
        sample = self.predict(stats)
        return sample

    def reinforce_loss(self, stats, a, adv, mask):
        assert self.training
        log_probs, _ = stats

        dtype = log_probs.dtype
        adv, mask = adv.type(dtype), mask.type(dtype)

        log_like = log_probs.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        reinforce_loss = mask.mean(-(adv * log_like))
        return reinforce_loss

    def entropy_loss(self, stats, mask):
        assert self.training
        log_probs, probs = stats
        log_probs = log_probs.clone()
        log_probs[probs == 0] = 0
        neg_entropy = (probs * log_probs).sum(-1)
        loss = mask.type(probs.dtype).mean(neg_entropy)
        return loss

class ActorCriticTrainer:
    """ Trainer for AC """

    def __init__(self, policy, actor_optimizer, critic_optimizer, reward_act, return_norm,
                gamma, lmbda, entropy_coef, target_decay, target_returns, target_coef, target_every,
                *, total_its, rng, autocast, compile_):

        self.policy = policy
        self.reward_act = nets.activation(reward_act)
        self.return_norm = ReturnNorm(device=utils.device(policy) if return_norm else None)

        self.actor_optim = nets.Optimizer(policy.actor, **actor_optimizer, total_its=total_its, autocast=autocast)
        self.critic_optim = nets.Optimizer(policy.critic, **critic_optimizer, total_its=total_its, autocast=autocast)

        self.gamma = gamma
        self.lmbda = lmbda
        self.entropy_coef = entropy_coef

        if target_decay < 1 and target_every > 0:
            self.has_target = True
            self.target_critic = utils.target_network(policy.critic)
            self.target_every = target_every
            self.target_decay = target_decay
            self.target_returns = target_returns
            self.target_coef = target_coef
            self._target_it = 0
        else:
            self.has_target = False

        self.total_its = total_its
        self.rng = rng
        self.autocast = autocast

        self._optimize = compile_(self._optimize)

    def _optimize(self, x, a, target_v, ret, adv, seq_mask, it):
        actor, critic = self.policy.actor, self.policy.critic

        # Actor loss train
        with self.autocast():
            actor_stats = actor.get_stats(x, full_precision=True)
            entropy_loss = actor.entropy_loss(actor_stats, seq_mask)
            reinforce_loss = actor.reinforce_loss(actor_stats, a, adv, seq_mask)
            actor_loss = reinforce_loss + self.entropy_coef * entropy_loss

            metrics = {
                'reinforce_loss': reinforce_loss,
                'entropy_loss': entropy_loss,
                'actor_loss': actor_loss
            }

        batch_size = x.shape[0]
        self.actor_optim.step(actor_loss, batch_size, it)

        # Critic loss train
        with self.autocast():
            critic_stats = critic.get_stats(x, full_precision=True)
            return_loss = critic.loss(critic_stats, ret, seq_mask)

            if self.has_target:
                target_loss = critic.loss(critic_stats, target_v, seq_mask)
                critic_loss = return_loss + self.target_coef * target_loss
                metrics.update({
                    'return_loss': return_loss,
                    'target_loss': target_loss,
                    'critic_loss': critic_loss
                })
            else:
                critic_loss = return_loss
                metrics['critic_loss'] = critic_loss

        self.critic_optim.step(critic_loss, batch_size, it)
        return metrics

    def train(self, it, xs, final_x, as_, next_rs, next_terms):
        policy = self.policy
        return_norm = self.return_norm
        critic = policy.critic

        critic.eval()
        with self.autocast(), torch.no_grad():
                vs = utils.apply_seq(critic, xs)

                if self.has_target:
                    self.target_critic.eval()
                    target_vs = utils.apply_seq(self.target_critic, xs)

                if self.has_target and self.target_returns:
                    final_target_v = self.target_critic(final_x)
                    next_vs = torch.cat([target_vs[1:], final_target_v.unsqueeze(0)], 0)
                    baselines = target_vs
                else:
                    final_v = critic(final_x)
                    next_vs = torch.cat([vs[1:], final_v.unsqueeze(0)], 0)
                    baselines = vs

                next_masks = utils.get_mask(1 - next_terms.to(next_rs.dtype))
                seq_masks = next_masks.cumulative_sequence(shifted=True)
                next_gammas = next_masks.values * self.gamma
                rets = utils.lamdba_return(self.reward_act(next_rs), next_vs, next_gammas, self.lmbda)

                if return_norm is not None:
                    return_norm.update(rets)
                    adv = return_norm(rets) - return_norm(baselines)
                else:
                    adv = rets - baselines

                x, a, ret, adv, seq_mask = [utils.flatten_seq(val) for val in (xs, as_, rets, adv, seq_masks)]
                if self.has_target:
                    target_v = utils.flatten_seq(target_vs)

                batch_metrics = {
                    'rewards': next_rs.mean(),
                    'terminals': next_terms.float().mean(),
                    'values': vs.mean(),
                    'advantages': adv.mean(),
                    'returns': rets.mean()
                }

        policy.train()
        metrics = self._optimize(x, a, target_v, ret, adv, seq_mask, it)

        if self.has_target:
            while (it - self._target_it) >= self.target_every:
                utils.ema_update(critic, self.target_critic, self.target_decay)
                self._target_it += self.target_every

        metrics.update(batch_metrics)
        return metrics


# adopted from https://github.com/danijar/dreamerv3/blob/main/dreamerv3/jaxutils.py
class ReturnNorm(nn.Module):

    def __init__(self, low_percentile=5.0, high_percentile=95.0, decay=0.99, maximum=1.0, device=None):
        super().__init__()
        self.register_buffer('inv_max', torch.tensor(1 / maximum, device=device))
        self.register_buffer('q', torch.tensor([low_percentile / 100, high_percentile / 100], device=device))
        self.register_buffer('decay', torch.tensor(decay, device=device))
        self.register_buffer('low', torch.zeros(1, device=device))
        self.register_buffer('high', torch.zeros(1, device=device))
        self.register_buffer('inv_scale', torch.zeros(1, device=device))

    def update(self, ret):
        ret = ret.type(torch.float32)
        ret_low, ret_high = torch.quantile(ret.flatten(), self.q)
        decay = self.decay
        self.low.data = decay * self.low + (1 - decay) * ret_low
        self.high.data = decay * self.high + (1 - decay) * ret_high
        self.inv_scale.data = torch.maximum(self.inv_max, self.high - self.low)

    def forward(self, ret):
        return (ret - self.low) / self.inv_scale

# MODDED AC (dual head: game+eye actions)

class ModActorCriticPolicy(nn.Module):
    """ Actor-Critic for discrete action spaces (atari) """

    def __init__(self, x_dim, a_dim, e_dim, actor, critic, *, compile_, eye_pos_dim=0, device=None):
        super().__init__()
        # We now incorporate eye position in the actor+critic
        self.eye_pos_dim = eye_pos_dim
        self.actor = compile_(ModActor(x_dim, a_dim, e_dim, **actor, eye_pos_dim=eye_pos_dim, device=device))
        self.critic = compile_(nets.DualHeadScalarMLP(x_dim + eye_pos_dim, **critic, device=device))

    @torch.no_grad()
    def forward(self, x, temperature=1, e_valid_mask=None, pos_emb=None):
        assert not self.actor.training
        acts = self.actor(x, temperature=temperature, e_valid_mask=e_valid_mask, pos_emb=pos_emb)
        return acts

    def create_trainer(self, config, *, eye_cadence, center_gaze, total_its, rng, autocast, compile_):
        return ModActorCriticTrainer(
            self,
            **config,
            eye_cadence=eye_cadence,
            center_gaze=center_gaze,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

class ModActor(nn.Module):
    """ Actor for discrete action spaces (atari) """

    def __init__(self, x_dim, a_dim, e_dim, dims, norm, act, init, out_init, eye_pos_dim=0, device=None):
        super().__init__()
        self.eye_pos_dim = eye_pos_dim
        g_modules, g_backbone_dim = nets.mlp(x_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        e_modules, e_backbone_dim = nets.mlp(x_dim + eye_pos_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        g_end = nets.init_(nn.Linear(g_backbone_dim, a_dim, bias=True, device=device), out_init)
        e_end = nets.init_(nn.Linear(e_backbone_dim, e_dim, bias=True, device=device), out_init)
        g_modules.append(g_end)
        e_modules.append(e_end)
        self.g_head = nn.Sequential(*g_modules)
        self.e_head = nn.Sequential(*e_modules)

    def get_stats(self, inp, temperature=1, full_precision=False, e_valid_mask=None, pos_emb=None):
        if self.eye_pos_dim > 0:
            if pos_emb is None:
                raise ValueError("pos_emb is required when eye_pos_dim > 0")
            head_inp = torch.cat([inp, pos_emb.to(inp.dtype)], dim=-1)
        else:
            head_inp = inp

        # Game action stats
        g_logits = self.g_head(inp)
        if full_precision:
            g_logits = g_logits.type(torch.float32)
        if temperature != 1:
            g_logits = g_logits / temperature
        g_log_probs = torch.log_softmax(g_logits, -1)
        g_probs = torch.exp(g_log_probs)

        # Eye action stats
        e_logits = self.e_head(head_inp)
        if full_precision:
            e_logits = e_logits.type(torch.float32)
        if temperature != 1:
            e_logits = e_logits / temperature
        if e_valid_mask is not None:
            mask_val = -1e4 if e_logits.dtype == torch.float16 else -1e9
            e_logits = e_logits.masked_fill(~e_valid_mask, mask_val)
        e_log_probs = torch.log_softmax(e_logits, -1)
        e_probs = torch.exp(e_log_probs)

        return g_log_probs, g_probs, e_log_probs, e_probs

    @torch.no_grad()
    def predict(self, stats):
        _, g_probs, _, e_probs = stats
        g_sample = utils.sample_categorical(g_probs)
        e_sample = utils.sample_categorical(e_probs)
        return g_sample, e_sample

    @torch.no_grad()
    def forward(self, x, temperature=1, e_valid_mask=None, pos_emb=None):
        stats = self.get_stats(x, temperature=temperature, full_precision=False, e_valid_mask=e_valid_mask, pos_emb=pos_emb)
        g_sample, e_sample = self.predict(stats)
        return g_sample, e_sample

    def reinforce_loss(self, stats, a, e, adv_g, adv_e, mask):
        assert self.training
        g_log_probs, _, e_log_probs, _ = stats
        dtype = g_log_probs.dtype

        # detach() prevents actor gradients from interfering with critic/wm heads.
        adv_g = adv_g.detach().type(dtype)
        adv_e = adv_e.detach().type(dtype)
        mask = mask.type(dtype)

        g_log_like = g_log_probs.gather(-1, a.long().unsqueeze(-1)).squeeze(-1)
        e_log_like = e_log_probs.gather(-1, e.long().unsqueeze(-1)).squeeze(-1)

        g_reinforce_loss = mask.mean(-(adv_g * g_log_like))
        e_reinforce_loss = mask.mean(-(adv_e * e_log_like))
        return g_reinforce_loss, e_reinforce_loss

    def entropy_loss(self, stats, mask):
        assert self.training
        g_log_probs, g_probs, e_log_probs, e_probs = stats
        mask = mask.type(g_log_probs.dtype)

        g_log_probs = g_log_probs.clone()
        g_log_probs[g_probs == 0] = 0
        g_ent_loss = mask.mean((g_probs * g_log_probs).sum(-1))

        e_log_probs = e_log_probs.clone()
        e_log_probs[e_probs == 0] = 0
        e_ent_loss = mask.mean((e_probs * e_log_probs).sum(-1))

        return g_ent_loss, e_ent_loss

class ModActorCriticTrainer:
    """ Trainer for AC """

    def __init__(self, policy, actor_optimizer, critic_optimizer, reward_act, return_norm,
                gamma_extr, gamma_intr, lmbda, g_entropy_coef, g_warmup, init_e_entropy,
                target_e_ratio_start, target_e_ratio_end, target_e_entropy, 
                e_anneal_start, e_anneal_end, alpha_e_min, alpha_e_max, alpha_e_lr,
                extr_coef, intr_coef, intr_scale, sacc_cost_coef,
                target_decay, target_returns, target_coef, target_every,
                *, eye_cadence, center_gaze, total_its, rng, autocast, compile_):

        self.policy = policy
        self.reward_act = nets.activation(reward_act)
        self.return_norm_extr = ReturnNorm(device=utils.device(policy) if return_norm else None)
        self.return_norm_intr = ReturnNorm(maximum=10, device=utils.device(policy) if return_norm else None)

        self.actor_optim = nets.Optimizer(policy.actor, **actor_optimizer, total_its=total_its, autocast=autocast)
        self.critic_optim = nets.Optimizer(policy.critic, **critic_optimizer, total_its=total_its, autocast=autocast)

        self.gamma_extr = gamma_extr
        self.gamma_intr = gamma_intr
        self.lmbda = lmbda
        self.g_entropy_coef = g_entropy_coef
        self.g_warmup = g_warmup
        self.extr_coef = extr_coef
        self.intr_coef = intr_coef
        self.intr_scale = intr_scale
        self.sacc_cost_coef = sacc_cost_coef

        # We now have a learnable parameter for the eye head entropy coefficient.
        # This is to prevent the extremely sensitive tradeoff behavior of:
        #   1. high entropy: no real learned behavior
        #   2. low entropy:  overfitting bad gaze behavior
        self.target_e_ratio = target_e_ratio_start
        self.target_e_ratio_start = target_e_ratio_start
        self.target_e_ratio_end = target_e_ratio_end
        self.target_e_entropy = target_e_entropy
        self.e_anneal_start = e_anneal_start
        self.e_anneal_end = e_anneal_end
        self.log_alpha_e_min = math.log(alpha_e_min)
        self.log_alpha_e_max = math.log(alpha_e_max)
        device = next(policy.parameters()).device
        self.log_alpha_e = nn.Parameter(
            torch.tensor(
                math.log(init_e_entropy), 
                dtype=torch.float32, 
                device=device
            )
        )
        self.alpha_e_optim = torch.optim.Adam([self.log_alpha_e], lr=alpha_e_lr)

        self.eye_cadence = eye_cadence
        self.center_gaze = center_gaze

        if target_decay < 1 and target_every > 0:
            self.has_target = True
            self.target_critic = utils.target_network(policy.critic)
            self.target_every = target_every
            self.target_decay = target_decay
            self.target_returns = target_returns
            self.target_coef = target_coef
            self._target_it = 0
        else:
            self.has_target = False

        self.total_its = total_its
        self.rng = rng
        self.autocast = autocast

        self._optimize = compile_(self._optimize)

    def _get_target_e_ratio(self, step):
        if step <= self.e_anneal_start:
            return self.target_e_ratio_start
        frac = min(1.0, (step - self.e_anneal_start) / max(1, self.e_anneal_end - self.e_anneal_start))
        return self.target_e_ratio_start + frac * (self.target_e_ratio_end - self.target_e_ratio_start)

    def _optimize(
            self, 
            x, a, e, 
            target_v_extr, target_v_intr, 
            ret_extr, ret_intr, 
            adv_extr, adv_extr_e, adv_intr, 
            seq_mask, e_seq_mask, it, alpha_e,
            e_valid_mask=None, pos_emb=None
        ):
        actor, critic = self.policy.actor, self.policy.critic

        # Actor loss train
        with self.autocast():
            actor_stats = actor.get_stats(x, full_precision=True, e_valid_mask=e_valid_mask, pos_emb=pos_emb)
            entr_g_loss, _ = actor.entropy_loss(actor_stats, seq_mask)

            if self.center_gaze:
                adv_e = torch.zeros_like(adv_extr)
                reinf_g_loss, _ = actor.reinforce_loss(actor_stats, a, e, adv_extr, adv_e, seq_mask)
                actor_g_loss = reinf_g_loss + self.g_entropy_coef * entr_g_loss
                entr_e_loss = torch.zeros_like(entr_g_loss)
                reinf_e_loss = torch.zeros_like(reinf_g_loss)
                actor_e_loss = torch.zeros_like(actor_g_loss)
            else:
                _, entr_e_loss = actor.entropy_loss(actor_stats, e_seq_mask)

                # advantage for the eye is extrinsic + intrinsic reward.
                # NOOP CENTER TEST
                if it <= self.g_warmup:
                    adv_e = (0.0 * adv_extr_e) + (self.intr_coef * adv_intr)
                else:
                    adv_e = (self.extr_coef * adv_extr_e) + (self.intr_coef * adv_intr)
                reinf_g_loss, _ = actor.reinforce_loss(actor_stats, a, e, adv_extr, adv_e, seq_mask)
                _, reinf_e_loss = actor.reinforce_loss(actor_stats, a, e, adv_extr, adv_e, e_seq_mask)

                actor_g_loss = reinf_g_loss + self.g_entropy_coef * entr_g_loss

                # Play with this limit, to take advantage of the eye exploration (but not too much).
                if it <= self.g_warmup:
                    actor_e_loss = torch.zeros_like(reinf_e_loss)
                else:
                    actor_e_loss = reinf_e_loss + alpha_e * entr_e_loss

            metrics = {
                'game_reinforce_loss': reinf_g_loss,
                'game_entropy_loss': entr_g_loss,
                'game_actor_loss': actor_g_loss,
                'eye_reinforce_loss': reinf_e_loss,
                'eye_entropy_loss': entr_e_loss,
                'eye_actor_loss': actor_e_loss
            }

        batch_size = x.shape[0]
        actor_loss = actor_g_loss + actor_e_loss
        self.actor_optim.step(actor_loss, batch_size, it)

        # Critic loss train
        with self.autocast():
            if self.policy.eye_pos_dim > 0:
                if pos_emb is None:
                    raise ValueError("pos_emb is required when eye_pos_dim > 0")
                c_inp = torch.cat([x, pos_emb.to(x.dtype)], dim=-1)
            else:
                c_inp = x
            critic_stats = critic.get_stats(c_inp, full_precision=True)
            return_extr_loss, return_intr_loss = critic.loss(critic_stats, ret_extr, ret_intr, seq_mask)

            if self.has_target:
                target_extr_loss, target_intr_loss = critic.loss(critic_stats, target_v_extr, target_v_intr, seq_mask)
                critic_extr_loss = return_extr_loss + self.target_coef * target_extr_loss
                critic_intr_loss = return_intr_loss + self.target_coef * target_intr_loss
                metrics.update({
                    'extrinsic_return_loss': return_extr_loss,
                    'extrinsic_target_loss': target_extr_loss,
                    'extrinsic_critic_loss': critic_extr_loss,
                    'intrinsic_return_loss': return_intr_loss,
                    'intrinsic_target_loss': target_intr_loss,
                    'intrinsic_critic_loss': critic_intr_loss,
                })
            else:
                critic_extr_loss = return_extr_loss
                critic_intr_loss = return_intr_loss
                metrics['extrinsic_critic_loss'] = critic_extr_loss
                metrics['intrinsic_critic_loss'] = critic_intr_loss

        if self.center_gaze:
            critic_loss = critic_extr_loss
        else:
            critic_loss = critic_extr_loss + critic_intr_loss
        self.critic_optim.step(critic_loss, batch_size, it)
        return metrics

    def train(self, it, xs, final_x, as_, es_, next_rs_extr, next_rs_intr, next_terms, e_valid_masks=None, eye_decision_mask=None, pos_embs=None, final_pos_emb=None):
        policy = self.policy
        return_norm_extr = self.return_norm_extr
        return_norm_intr = self.return_norm_intr
        critic = policy.critic

        critic.eval()
        with self.autocast(), torch.no_grad():
            if policy.eye_pos_dim > 0:
                if pos_embs is None or final_pos_emb is None:
                    raise ValueError("pos_embs and final_pos_emb are required when eye_pos_dim > 0")
                critic_xs = torch.cat([xs, pos_embs.to(xs.dtype)], dim=-1)
                critic_final_x = torch.cat([final_x, final_pos_emb.to(final_x.dtype)], dim=-1)
            else:
                critic_xs = xs
                critic_final_x = final_x

            if self.has_target:
                self.target_critic.eval()
                target_vs_extr, target_vs_intr = utils.apply_seq(self.target_critic, critic_xs)

            if self.has_target and self.target_returns:
                final_target_v_extr, final_target_v_intr = self.target_critic(critic_final_x)

                next_vs_extr = torch.cat([target_vs_extr[1:], final_target_v_extr.unsqueeze(0)], 0)
                baselines_extr = target_vs_extr

                next_vs_intr = torch.cat([target_vs_intr[1:], final_target_v_intr.unsqueeze(0)], 0)
                baselines_intr = target_vs_intr
            else:
                # We moved this out of the top
                vs_extr, vs_intr = utils.apply_seq(critic, critic_xs)
                final_v_extr, final_v_intr = critic(critic_final_x)

                next_vs_extr = torch.cat([vs_extr[1:], final_v_extr.unsqueeze(0)], 0)
                baselines_extr = vs_extr

                next_vs_intr = torch.cat([vs_intr[1:], final_v_intr.unsqueeze(0)], 0)
                baselines_intr = vs_intr

            next_masks = utils.get_mask(1 - next_terms.to(next_rs_extr.dtype))
            seq_masks = next_masks.cumulative_sequence(shifted=True)
            next_gammas_extr = next_masks.values * self.gamma_extr
            next_gammas_intr = next_masks.values * self.gamma_intr

            rets_extr = utils.lamdba_return(
                self.reward_act(next_rs_extr), 
                next_vs_extr, 
                next_gammas_extr, 
                self.lmbda
            )
            # SHORT HORIZON EYE UPDATES
            sh = 5
            rets_extr_e = utils.lamdba_return(
                self.reward_act(next_rs_extr[:sh]), 
                next_vs_extr[:sh], 
                next_gammas_extr[:sh], 
                self.lmbda
            )

            # Saccade penalty
            scaled_rs_intr = next_rs_intr * self.intr_scale
            r_scale = seq_masks.mean(scaled_rs_intr).detach().clamp(1e-6)
            move_mask = (es_ != 0).to(scaled_rs_intr.dtype)
            sacc_penalty = (self.sacc_cost_coef * r_scale) * move_mask
            shaped_rs_intr = scaled_rs_intr - sacc_penalty

            rets_intr = utils.lamdba_return(
                shaped_rs_intr, 
                next_vs_intr, 
                next_gammas_intr, 
                self.lmbda
            )
            # SHORT HORIZON EYE UPDATES
            rets_intr_e = utils.lamdba_return(
                shaped_rs_intr[:sh],
                next_vs_intr[:sh],
                next_gammas_intr[:sh],
                self.lmbda
            )

            if return_norm_extr is not None:  
                # We might need to only get the returns which fit in the episode.
                return_norm_extr.update(seq_masks.select(rets_extr))
                adv_extr = return_norm_extr(rets_extr) - return_norm_extr(baselines_extr)
                adv_extr_e_short = return_norm_extr(rets_extr_e) - return_norm_extr(baselines_extr[:sh])
            else:
                adv_extr = rets_extr - baselines_extr
                adv_extr_e_short = rets_extr_e - baselines_extr[:sh]

            if return_norm_intr is not None:
                return_norm_intr.update(seq_masks.select(rets_intr))
                adv_intr = return_norm_intr(rets_intr) - return_norm_intr(baselines_intr)
                adv_intr_e_short = return_norm_intr(rets_intr_e) - return_norm_intr(baselines_intr[:sh])
            else:
                adv_intr = rets_intr - baselines_intr
                adv_intr_e_short = rets_intr_e - baselines_intr[:sh]

            # Pad back the adv_extr_e_short so we match original dimensions
            adv_extr_e = torch.zeros_like(adv_extr)
            adv_extr_e[:sh] = adv_extr_e_short

            adv_intr_e = torch.zeros_like(adv_intr)
            adv_intr_e[:sh] = adv_intr_e_short

            eye_mask_vals = seq_masks.values.clone()
            eye_mask_vals[sh:] = 0

            if eye_decision_mask is not None:
                eye_dec = eye_decision_mask.reshape_as(eye_mask_vals).to(eye_mask_vals.dtype)
                eye_mask_vals = eye_mask_vals * eye_dec

            eye_seq_masks = utils.get_mask(eye_mask_vals)

            # We now pass adv_intr_e, instead of adv_intr to the eye so we don't hallucinate on too many imagined steps.
            pos_emb = utils.flatten_seq(pos_embs) if pos_embs is not None else None
            x, a, e, ret_e, ret_i, adv_e, adv_e_e, adv_i, seq_mask, e_seq_mask = [utils.flatten_seq(val) for val in (xs, as_, es_, rets_extr, rets_intr, adv_extr, adv_extr_e, adv_intr_e, seq_masks, eye_seq_masks)]

            # This is an edge case since we usually run has_target, but oh well.
            target_v_extr, target_v_intr = None, None
            if self.has_target:
                target_v_extr = utils.flatten_seq(target_vs_extr)
                target_v_intr = utils.flatten_seq(target_vs_intr)

            zero_scalar = xs.new_zeros(())
            if self.center_gaze:
                adv_extr_e_std = zero_scalar
                adv_intr_e_std = zero_scalar
                eye_move_rate = zero_scalar
                sacc_pen_mean = zero_scalar
            else:
                adv_extr_e_std = eye_seq_masks.select(adv_extr_e).std()
                adv_intr_e_std = eye_seq_masks.select(adv_intr_e).std()
                eye_move_rate = eye_seq_masks.mean(move_mask)
                sacc_pen_mean = eye_seq_masks.mean(sacc_penalty)

            batch_metrics = {
                'extrinsic_rewards': seq_masks.mean(next_rs_extr),
                'intrinsic_rewards': seq_masks.mean(next_rs_intr),
                'extrinsic_values': seq_masks.mean(baselines_extr),
                'intrinsic_values': seq_masks.mean(baselines_intr),
                'extrinsic_advantages': seq_masks.mean(adv_extr),
                'extrinsic_advantages_eye_std': adv_extr_e_std,
                'intrinsic_advantages': seq_masks.mean(adv_intr),
                'intrinsic_advantages_eye_std': adv_intr_e_std,
                'extrinsic_returns': seq_masks.mean(rets_extr),
                'intrinsic_returns': seq_masks.mean(rets_intr),
                'terminals': next_terms.float().mean(),
                'eye_move_rate': eye_move_rate,
                'sacc_penalty': sacc_pen_mean,
                'imag_rew_t0': next_rs_extr[0].mean(),        # Step-1 prediction (catches real-state bias)
                'imag_rew_mid': next_rs_extr[len(next_rs_extr) // 2].mean(),
                'imag_rew_end': next_rs_extr[-1].mean(),      # Final horizon step (catches late drift)
                'imag_rew_max': seq_masks.select(next_rs_extr).max(),           # Catches isolated reward-pocket spikes
                'imag_rew_intr_start': next_rs_intr[0].mean(),
                'imag_rew_intr_end': next_rs_intr[-1].mean(),
                'imag_rew_intr_max': seq_masks.select(next_rs_intr).max()
            }

            # If we have eye masks:
            if e_valid_masks is not None and not self.center_gaze:
                e_valid_mask = utils.flatten_seq(e_valid_masks)
                valid_counts = e_valid_masks.sum(dim=-1).float().reshape_as(eye_seq_masks.values)
                self.target_e_ratio = self._get_target_e_ratio(it)
                target_h_seq = self.target_e_ratio * torch.log(valid_counts)
                target_h_e = eye_seq_masks.mean(target_h_seq).float()

                batch_metrics['eye_valid_actions'] = eye_seq_masks.mean(valid_counts)
                batch_metrics['target_e_entropy'] = target_h_e
                batch_metrics['target_e_ratio'] = self.target_e_ratio
            else:
                e_valid_mask = None
                target_h_e = self.target_e_entropy

        # Additional alpha_e training outside of compiled optimize()
        alpha_e = self.log_alpha_e.exp().detach()

        policy.train()
        metrics = self._optimize(
            x, a, e, 
            target_v_extr, target_v_intr, 
            ret_e, ret_i, 
            adv_e, adv_e_e, adv_i, 
            seq_mask, e_seq_mask, 
            it, alpha_e,
            e_valid_mask=e_valid_mask,
            pos_emb=pos_emb
        )

        # alpha_e updates
        if (not self.center_gaze) and (it > self.g_warmup):
            h_e = -metrics['eye_entropy_loss'].detach().float()
            alpha_e_loss = self.log_alpha_e * (h_e - target_h_e)

            self.alpha_e_optim.zero_grad(set_to_none=True)
            alpha_e_loss.backward()
            self.alpha_e_optim.step()

            with torch.no_grad():
                self.log_alpha_e.clamp_(self.log_alpha_e_min, self.log_alpha_e_max)

        metrics['alpha_e'] = self.log_alpha_e.exp().detach()

        if self.has_target:
            while (it - self._target_it) >= self.target_every:
                utils.ema_update(critic, self.target_critic, self.target_decay)
                self._target_it += self.target_every

        metrics.update(batch_metrics)
        return metrics