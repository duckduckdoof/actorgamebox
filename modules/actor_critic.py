"""
actor_critic.py

Author: Caleb Scott

---

NN Design of the AC module.

"""

# IMPORTS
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

    def __init__(self, x_dim, a_dim, e_dim, actor, critic, *, compile_, device=None):
        super().__init__()
        self.actor = compile_(ModActor(x_dim, a_dim, e_dim, **actor, device=device))
        self.critic = compile_(nets.ScalarMLP(x_dim, **critic, device=device))

    @torch.no_grad()
    def forward(self, x, temperature=1):
        assert not self.actor.training
        acts = self.actor(x, temperature=temperature)
        return acts

    def create_trainer(self, config, *, total_its, rng, autocast, compile_):
        return ModActorCriticTrainer(
            self,
            **config,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

class ModActor(nn.Module):
    """ Actor for discrete action spaces (atari) """

    def __init__(self, x_dim, a_dim, e_dim, dims, norm, act, init, out_init, device=None):
        super().__init__()
        modules, backbone_dim = nets.mlp(x_dim, dims, norm, act, init, out_bias=True, out_norm=True, device=device)
        self.share = nn.Sequential(*modules)
        self.g_head = nets.init_(nn.Linear(backbone_dim, a_dim, bias=True, device=device), out_init)
        self.e_head = nets.init_(nn.Linear(backbone_dim, e_dim, bias=True, device=device), out_init)

    def get_stats(self, inp, temperature=1, full_precision=False):
        x = self.share(inp)

        # Game action stats
        g_logits = self.g_head(x)
        if full_precision:
            g_logits = g_logits.type(torch.float32)
        if temperature != 1:
            g_logits = g_logits / temperature
        g_log_probs = torch.log_softmax(g_logits, -1)
        g_probs = torch.exp(g_log_probs)

        # Eye action stats
        e_logits = self.e_head(x)
        if full_precision:
            e_logits = e_logits.type(torch.float32)
        if temperature != 1:
            e_logits = e_logits / temperature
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
    def forward(self, x, temperature=1):
        stats = self.get_stats(x, temperature=temperature)
        g_sample, e_sample = self.predict(stats)
        return g_sample, e_sample

    def reinforce_loss(self, stats, a, adv, mask):
        assert self.training
        g_log_probs, _, e_log_probs, _ = stats

        g_dtype = g_log_probs.dtype
        adv, mask = adv.type(g_dtype), mask.type(g_dtype)
        g_log_like = g_log_probs.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        g_reinforce_loss = mask.mean(-(adv * g_log_like))

        e_dtype = e_log_probs.dtype
        adv, mask = adv.type(e_dtype), mask.type(e_dtype)
        e_log_like = e_log_probs.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        e_reinforce_loss = mask.mean(-(adv * e_log_like))
        return g_reinforce_loss + e_reinforce_loss

    def entropy_loss(self, stats, mask):
        assert self.training
        g_log_probs, g_probs, e_log_probs, e_probs = stats

        g_log_probs = g_log_probs.clone()
        g_log_probs[g_probs == 0] = 0
        g_neg_entropy = (g_probs * g_log_probs).sum(-1)
        g_loss = mask.type(g_probs.dtype).mean(g_neg_entropy)

        e_log_probs = e_log_probs.clone()
        e_log_probs[e_probs == 0] = 0
        e_neg_entropy = (e_probs * e_log_probs).sum(-1)
        e_loss = mask.type(e_probs.dtype).mean(e_neg_entropy)

        return g_loss + e_loss

class ModActorCriticTrainer:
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
        print(f"xs: {xs.shape}")
        print(f"final_x: {final_x.shape}")
        print(f"as_: {as_.shape}")
        print(f"next_rs: {next_rs.shape}")
        print(f"next_terms: {next_terms.shape}")

        print(f"as_: {as_[0]}")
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