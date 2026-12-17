"""
agent.py

Author: Caleb Scott

---

Agent wrapper for actor.

"""

# IMPORTS
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from modules import utils


# CLASSES
@dataclass
class AgentState:
    action_stack: Any | None

    def map(self, fn):
        """ Apply a function to the state, element-wise """
        action_stack = utils.map_structure(fn, self.action_stack)
        return AgentState(action_stack)

class Agent(nn.Module):
    """ Policy wrapper for agent state """

    def __init__(self, policy, single_action_space, action_stack):
        super().__init__()
        self.policy = policy
        self.single_act_space = single_action_space
        self.stack_act_space = gym.vector.utils.batch_space(single_action_space, action_stack)
        self.act_stack = action_stack

    @torch.no_grad()
    def start(self):
        stack = None
        state = AgentState(stack)
        return state

    @torch.no_grad()
    def _advance_state(self, state, cont_mask, a):
        stack = state.action_stack
        # When the stack is None (on init), make a stack of 0s mimicking the datatype of the action chosen.
        # In the case of atari, '0' as a choice means NOOP.
        if stack is None:
            stack = torch.stack(tuple(torch.zeros_like(a) for _ in range(self.act_stack)), 1)

        # Otherwise, we'll need to shape the mask (init: 1s) to match the size of the stack
        else:
            stack = cont_mask.apply(stack)

        # Add the newly selected action to the stack of copied actions
        # This applies a shift to the action stack, with the most recent action taken at the end.
        stack = torch.cat([stack[:, 1:], a.unsqueeze(1)], 1)
        stacked_a = stack
        state = AgentState(stack)
        return state, stacked_a

    def act_random(self, state, cont_mask, rng):
        batch_size = cont_mask.shape[0]
        a = torch.as_tensor(
            rng.choice(self.single_act_space.n, batch_size),
            dtype=torch.long,
            device=cont_mask.device
        )
        next_state, stacked_a = self._advance_state(state, cont_mask, a)
        return a, stacked_a, next_state

    def act(self, state, cont_mask, x, temperature=1):
        a = self.policy(x, temperature=temperature)
        next_state, stacked_a = self._advance_state(state, cont_mask, a)
        return a, stacked_a, next_state

class AgentTrainer:

    def __init__(self, env_select, game, agent, world_model, replay_buffer, batch_size, horizon, policy_trainer,
                eval_env, eval_num_parallel, eval_temperature, eval_epsilon, eval_episodes,
                final_eval_episodes, eval_mode, *, total_its, rng, autocast, compile_=None):
        if eval_mode not in ('none', 'final', 'all'):
            raise ValueError("Agent eval mode must be in (none, final, all)")

        self.agent = agent
        self.world_model = world_model
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.horizon = horizon
        self.eval_temp = eval_temperature
        self.eval_eps = eval_epsilon
        self.eval_epi = eval_episodes
        self.final_eval_epi = final_eval_episodes
        self.eval_mode = eval_mode
        self.rng = rng
        self.autocast = autocast

        if eval_mode in ('all', 'final'):
            eval_env_id, eval_env_wrappers, eval_env_kwargs = env_select(game, make=False, **eval_env)
            self.eval_collector = utils.EpisodeCollector(eval_env_id, eval_env_wrappers, eval_env_kwargs, eval_num_parallel)

        self.policy_trainer = agent.policy.create_trainer(
            policy_trainer,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

    def train(self, it, start_y=None):
        """ Single-iteration training step """

        agent = self.agent
        wm = self.world_model
        buffer = self.replay_buffer
        batch_size = self.batch_size

        wm.eval()
        agent.eval()
        with self.autocast(), torch.no_grad():
            if start_y is None:
                idx = buffer.sample_idx(batch_size, self.rng)
                o = buffer.get(idx, 'next_o')[0]
                start_y = wm.encode(o)
            elif start_y.shape[0] >= batch_size:
                start_y = start_y[:batch_size]
            else:
                idx = buffer.sample_idx(batch_size - start_y.shape[0], self.rng)
                remaining_o = buffer.get(idx, 'next_o')[0]
                remaining_y = wm.encode(remaining_o)
                start_y = torch.cat([start_y, remaining_y], 0)

            ys, as_, _, next_ys, next_rs, next_terms = wm.imagine(agent, self.horizon, start_y)

            ys = torch.stack(ys, 0)
            as_ = torch.stack(as_, 0)
            next_terms = torch.stack(next_terms, 0)
            next_rs = torch.stack(next_rs, 0)

        metrics = self.policy_trainer.train(it, ys, next_ys[-1], as_, next_rs, next_terms)
        return metrics

    @torch.no_grad()
    def evaluate(self, is_final, seed):
        """ Actor evaluation """

        if self.eval_mode not in ('all', 'final') or (self.eval_mode == 'final' and not is_final):
            return {}

        agent = self.agent
        wm = self.world_model
        device = utils.device(agent)
        agent.eval()
        wm.eval()

        rng = utils.rng(seed)

        num_eps = self.final_eval_epi if is_final else self.eval_epi

        @torch.no_grad()
        def policy(os, state, just_done):
            with self.autocast():
                if state is not None:
                    mask = torch.as_tensor(~just_done, device=device)
                    state = state.map(lambda x: x[mask])
                else:
                    state = agent.start()

                n = os.shape[0]
                o = torch.as_tensor(os, device=device)
                y = wm.encode(o)
                cont_mask = utils.get_mask(torch.ones(n, dtype=torch.bool, device=device))
                if rng.random() < self.eval_eps:
                    a, _, state = agent.act_random(state, cont_mask, rng)
                else:
                    a, _, state = agent.act(state, cont_mask, y, temperature=self.eval_temp)
                a_cpu = a.cpu().numpy()
                # This is to keep compatibility with the eye saccade policy stats
                return a_cpu, state

        stats = self.eval_collector.collect_episode_stats(seed, num_eps, policy)

        def aggregate(xs, key):
            return {
                key: np.mean(xs),
                f"{key}_std": np.std(xs),
                f"{key}_min": np.min(xs),
                f"{key}_max": np.max(xs)
            }

        metrics = {
            **aggregate(stats['episode_reward'], 'episode_reward'),
            **aggregate(stats['episode_length'], 'episode_length')
        }

        return metrics

    def close(self):
        if self.eval_collector:
            self.eval_collector.close()

class SaccAgent(nn.Module):
    """ Policy wrapper for agent state """

    def __init__(self, act_policy, sacc_policy, single_action_space, action_stack, eye_space, eye_stack):
        super().__init__()
        self.policy = act_policy
        self.single_act_space = single_action_space
        self.act_stack = action_stack
        self.stack_act_space = gym.vector.utils.batch_space(single_action_space, action_stack)

        self.sacc_policy = sacc_policy
        self.eye_space = eye_space
        self.eye_stack = eye_stack
        self.stack_eye_space = (eye_stack, eye_space)

    @torch.no_grad()
    def start(self):
        stack = (None, None)
        state = AgentState(stack)
        return state

    @torch.no_grad()
    def _advance_state(self, state, cont_mask, a, e):
        a_stack, e_stack = state.action_stack
        if a_stack is None:
            a_stack = torch.stack(tuple(torch.zeros_like(a) for _ in range(self.act_stack)), 1)
        else:
            a_stack = cont_mask.apply(a_stack)
        if e_stack is None:
            e_stack = torch.stack(tuple(torch.zeros_like(e) for _ in range(self.eye_stack)), 1)
        else:
            e_stack = cont_mask.apply(e_stack)

        # Add the newly selected action to the stack of copied actions
        # This applies a shift to the action stack, with the most recent action taken at the end.
        a_stack = torch.cat([a_stack[:, 1:], a.unsqueeze(1)], 1)
        stacked_a = a_stack
        e_stack = torch.cat([e_stack[:, 1:], e.unsqueeze(1)], 1)
        stacked_e = e_stack
        state = AgentState((a_stack, e_stack))
        return state, stacked_a, stacked_e

    def act_random(self, state, cont_mask, rng):
        batch_size = cont_mask.shape[0]
        # Make choice from discrete actions, batch_size times
        a = torch.as_tensor(
            rng.choice(self.single_act_space.n, batch_size),
            dtype=torch.long,
            device=cont_mask.device
        )

        # Make 2d-vector choice on interval [-1, 1], batch_size times
        e = torch.as_tensor(
            rng.uniform(-1, 1, size=(batch_size, self.eye_space)),
            dtype=torch.float32,
            device=cont_mask.device
        )

        next_state, stacked_a, stacked_e = self._advance_state(state, cont_mask, a, e)
        return a, stacked_a, stacked_e, next_state

    def act(self, state, cont_mask, x, temperature=1):
        # Action decided by the actor-critic policy
        a = self.policy(x, temperature=temperature)

        # Saccade decided by the BoundedGaussianPolicy
        e = self.sacc_policy(x)

        next_state, stacked_a, stacked_e, = self._advance_state(state, cont_mask, a, e)
        return a, stacked_a, stacked_e, next_state

class SaccAgentTrainer:

    def __init__(self, env_select, game, agent, world_model, replay_buffer, batch_size, horizon, 
                policy_trainer, sacc_trainer,
                eval_env, eval_num_parallel, eval_temperature, eval_epsilon, eval_episodes,
                final_eval_episodes, eval_mode, *, total_its, rng, autocast, compile_=None):
        if eval_mode not in ('none', 'final', 'all'):
            raise ValueError("Agent eval mode must be in (none, final, all)")

        self.agent = agent
        self.world_model = world_model
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.horizon = horizon
        self.eval_temp = eval_temperature
        self.eval_eps = eval_epsilon
        self.eval_epi = eval_episodes
        self.final_eval_epi = final_eval_episodes
        self.eval_mode = eval_mode
        self.rng = rng
        self.autocast = autocast

        if eval_mode in ('all', 'final'):
            eval_env_id, eval_env_wrappers, eval_env_kwargs = env_select(game, make=False, **eval_env)
            self.eval_collector = utils.EpisodeCollector(eval_env_id, eval_env_wrappers, eval_env_kwargs, eval_num_parallel)

        self.policy_trainer = agent.policy.create_trainer(
            policy_trainer,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )
        self.sacc_trainer = agent.sacc_policy.create_trainer(
            sacc_trainer,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

    def train(self, it, start_y=None):
        """ Single-iteration training step """

        agent = self.agent
        wm = self.world_model
        buffer = self.replay_buffer
        batch_size = self.batch_size

        wm.eval()
        agent.eval()
        with self.autocast(), torch.no_grad():
            if start_y is None:
                idx = buffer.sample_idx(batch_size, self.rng)
                e, o = buffer.get(idx, 'e', 'next_o')[0]
                start_y = wm.encode(o, e)
            elif start_y.shape[0] >= batch_size:
                start_y = start_y[:batch_size]
            else:
                idx = buffer.sample_idx(batch_size - start_y.shape[0], self.rng)
                remaining_e, remaining_o = buffer.get(idx, 'e', 'next_o')[0]
                remaining_y = wm.encode(remaining_o, remaining_e)
                start_y = torch.cat([start_y, remaining_y], 0)

            ys, as_, _, next_ys, next_rs, next_terms = wm.imagine(agent, self.horizon, start_y)

            ys = torch.stack(ys, 0)
            as_ = torch.stack(as_, 0)
            next_terms = torch.stack(next_terms, 0)
            next_rs = torch.stack(next_rs, 0)

        p_metrics = self.policy_trainer.train(it, ys, next_ys[-1], as_, next_rs, next_terms)
        # TODO: calculate the 'ideal' locations using activity in the frames
        xs = torch.zeros_like(ys)
        s_metrics = self.sacc_trainer.train(it, ys, xs)
        metrics = p_metrics | s_metrics
        return metrics

    @torch.no_grad()
    def evaluate(self, is_final, seed):
        """ Actor evaluation """

        if self.eval_mode not in ('all', 'final') or (self.eval_mode == 'final' and not is_final):
            return {}

        agent = self.agent
        wm = self.world_model
        device = utils.device(agent)
        agent.eval()
        wm.eval()

        rng = utils.rng(seed)

        num_eps = self.final_eval_epi if is_final else self.eval_epi

        @torch.no_grad()
        def policy(os, state, just_done):
            with self.autocast():
                if state is not None:
                    mask = torch.as_tensor(~just_done, device=device)
                    state = state.map(lambda x: x[mask])
                else:
                    state = agent.start()

                n = os.shape[0]
                o = torch.as_tensor(os, device=device)
                y = wm.encode(o)
                cont_mask = utils.get_mask(torch.ones(n, dtype=torch.bool, device=device))
                if rng.random() < self.eval_eps:
                    a, e, _, state = agent.act_random(state, cont_mask, rng)
                else:
                    a, e, _, state = agent.act(state, cont_mask, y, temperature=self.eval_temp)
                a_cpu = a.cpu().numpy()
                e_cpu = e.cpu().numpy()
                return a_cpu, e_cpu, state

        stats = self.eval_collector.collect_episode_stats(seed, num_eps, policy)

        def aggregate(xs, key):
            return {
                key: np.mean(xs),
                f"{key}_std": np.std(xs),
                f"{key}_min": np.min(xs),
                f"{key}_max": np.max(xs)
            }

        metrics = {
            **aggregate(stats['episode_reward'], 'episode_reward'),
            **aggregate(stats['episode_length'], 'episode_length')
        }

        return metrics

    def close(self):
        if self.eval_collector:
            self.eval_collector.close()
@dataclass
class ModAgentState:
    action_stack:   Any | None
    eye_step:       Any | None

    def map(self, fn):
        """ Apply a function to the state, element-wise """
        action_stack = utils.map_structure(fn, self.action_stack)
        eye_step = None if self.eye_step is None else utils.map_structure(fn, self.eye_step)
        return ModAgentState(action_stack, eye_step)

class ModAgent(nn.Module):
    """ Policy wrapper for agent state """

    def __init__(self, act_policy, single_action_space, eye_space, eye_cadence, center_gaze, action_stack):
        super().__init__()
        self.policy = act_policy
        self.act_stack = action_stack
        self.single_act_space = single_action_space
        self.stack_act_space = gym.vector.utils.batch_space(single_action_space, action_stack)

        self.eye_space = eye_space
        self.stack_eye_space = gym.vector.utils.batch_space(eye_space, action_stack)
        self.eye_cadence = eye_cadence

        self.center_gaze = center_gaze

    @torch.no_grad()
    def start(self, eye_step=None):
        stack = (None, None)
        state = ModAgentState(stack, eye_step)
        return state

    @torch.no_grad()
    def _advance_state(self, state, cont_mask, a, e):
        # Update eye step wrt eye cadence
        eye_step = state.eye_step
        if eye_step is None:
            eye_step = torch.zeros_like(a, dtype=torch.long)
        elif cont_mask is not None:
            eye_step = cont_mask.apply(eye_step).long()

        if self.center_gaze:
            e = torch.zeros_like(e)
        else:
            is_eye_step = (eye_step % self.eye_cadence) == 0
            e = torch.where(is_eye_step, e, torch.zeros_like(e))

        next_eye_step = (eye_step + 1) % self.eye_cadence

        a_stack, e_stack = state.action_stack
        if a_stack is None:
            a_stack = torch.stack(tuple(torch.zeros_like(a) for _ in range(self.act_stack)), 1)
        else:
            a_stack = cont_mask.apply(a_stack)
        if e_stack is None:
            e_stack = torch.stack(tuple(torch.zeros_like(e) for _ in range(self.act_stack)), 1)
        else:
            e_stack = cont_mask.apply(e_stack)

        # Add the newly selected action to the stack of copied actions
        # This applies a shift to the action stack, with the most recent action taken at the end.
        a_stack = torch.cat([a_stack[:, 1:], a.unsqueeze(1)], 1)
        stacked_a = a_stack
        e_stack = torch.cat([e_stack[:, 1:], e.unsqueeze(1)], 1)
        stacked_e = e_stack
        state = ModAgentState((a_stack, e_stack), next_eye_step)
        return state, stacked_a, e, stacked_e

    def act_random(self, state, cont_mask, rng, e_valid_mask=None):
        batch_size = cont_mask.shape[0]
        # Make choice from discrete actions, batch_size times
        a = torch.as_tensor(
            rng.choice(self.single_act_space.n, batch_size),
            dtype=torch.long,
            device=cont_mask.device
        )

        # When the eye is stuck in a corner, we can't allow it to make movements
        #   which don't actually move the eye further out of bounds.
        if e_valid_mask is not None:
            e_probs = e_valid_mask.float()
            e_probs = e_probs / e_probs.sum(dim=-1, keepdim=True)
            e = utils.sample_categorical(e_probs)
        else:
            e = torch.as_tensor(
                rng.choice(self.eye_space.n, batch_size),
                dtype=torch.long,
                device=cont_mask.device
            )

        next_state, stacked_a, e, stacked_e = self._advance_state(state, cont_mask, a, e)
        return a, stacked_a, e, stacked_e, next_state

    def act(self, state, cont_mask, x, temperature=1, e_valid_mask=None, pos_emb=None):
        # Action decided by the actor-critic policy
        a, e = self.policy(x, temperature=temperature, e_valid_mask=e_valid_mask, pos_emb=pos_emb)

        next_state, stacked_a, e, stacked_e, = self._advance_state(state, cont_mask, a, e)
        return a, stacked_a, e, stacked_e, next_state

class ModAgentTrainer:

    def __init__(self, env_select, game, agent, world_model, replay_buffer, eye_cadence, 
                center_gaze, batch_size, horizon, policy_trainer,
                eval_env, eval_num_parallel, eval_temperature, eval_epsilon, eval_episodes,
                final_eval_episodes, eval_mode, *, total_its, rng, autocast, compile_=None):
        if eval_mode not in ('none', 'final', 'all'):
            raise ValueError("Agent eval mode must be in (none, final, all)")

        self.agent = agent
        self.world_model = world_model
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.horizon = horizon
        self.eval_temp = eval_temperature
        self.eval_eps = eval_epsilon
        self.eval_epi = eval_episodes
        self.final_eval_epi = final_eval_episodes
        self.eval_mode = eval_mode
        self.rng = rng
        self.autocast = autocast

        if eval_mode in ('all', 'final'):
            eval_env_id, eval_env_wrappers, eval_env_kwargs = env_select(game, make=False, **eval_env)
            self.eval_collector = utils.ModEpisodeCollector(eval_env_id, eval_env_wrappers, eval_env_kwargs, eval_num_parallel)

        self.policy_trainer = agent.policy.create_trainer(
            policy_trainer,
            eye_cadence=eye_cadence,
            center_gaze=center_gaze,
            total_its=total_its,
            rng=rng,
            autocast=autocast,
            compile_=compile_
        )

    def train(self, it, start_y=None, start_eye_pos=None):
        """ Single-iteration training step """

        agent = self.agent
        wm = self.world_model
        buffer = self.replay_buffer
        batch_size = self.batch_size

        wm.eval()
        agent.eval()
        with self.autocast(), torch.no_grad():
            if start_y is None:
                idx = buffer.sample_idx(batch_size, self.rng)
                o = buffer.get(idx, 'next_o')[0]
                start_y = wm.encode(o)
                start_eye_pos = wm.extract_eye_pos(o)
            elif start_y.shape[0] >= batch_size:
                start_y = start_y[:batch_size]
                if start_eye_pos is not None:
                    start_eye_pos = (start_eye_pos[0][:batch_size], start_eye_pos[1][:batch_size])
            else:
                idx = buffer.sample_idx(batch_size - start_y.shape[0], self.rng)
                remaining_o = buffer.get(idx, 'next_o')[0]
                remaining_y = wm.encode(remaining_o)
                start_y = torch.cat([start_y, remaining_y], 0)
                if start_eye_pos is not None:
                    rem_y, rem_x = wm.extract_eye_pos(remaining_o)
                    start_eye_pos = (
                        torch.cat([start_eye_pos[0], rem_y], 0),
                        torch.cat([start_eye_pos[1], rem_x], 0)
                    )

            ys, as_, _, es_, _, e_valid_masks, next_ys, next_rs, intr_rs, next_terms, is_eye_step, pos_embs_, next_pos_embs = wm.imagine(agent, self.horizon, start_y, start_eye_pos=start_eye_pos)

            ys = torch.stack(ys, 0)
            as_ = torch.stack(as_, 0)
            es_ = torch.stack(es_, 0)
            e_valid_masks = None if e_valid_masks[0] is None else torch.stack(e_valid_masks, 0)
            next_terms = torch.stack(next_terms, 0)
            next_rs = torch.stack(next_rs, 0)
            intr_rs = torch.stack(intr_rs, 0)
            eye_decision_mask = torch.stack(is_eye_step, 0)
            pos_embs = None if pos_embs_[0] is None else torch.stack(pos_embs_, 0)
            final_pos_emb = next_pos_embs[-1]

        p_metrics = self.policy_trainer.train(it, ys, next_ys[-1], as_, es_, next_rs, intr_rs, next_terms, e_valid_masks, eye_decision_mask, pos_embs=pos_embs, final_pos_emb=final_pos_emb)
        return p_metrics

    @torch.no_grad()
    def evaluate(self, is_final, seed):
        """ Actor evaluation """

        if self.eval_mode not in ('all', 'final') or (self.eval_mode == 'final' and not is_final):
            return {}

        agent = self.agent
        wm = self.world_model
        device = utils.device(agent)
        agent.eval()
        wm.eval()

        rng = utils.rng(seed)

        num_eps = self.final_eval_epi if is_final else self.eval_epi

        @torch.no_grad()
        def policy(os, state, just_done):
            with self.autocast():
                if state is not None:
                    mask = torch.as_tensor(~just_done, device=device)
                    state = state.map(lambda x: x[mask])
                else:
                    state = agent.start()

                n = os.shape[0]
                o = torch.as_tensor(os, device=device)
                y = wm.encode(o)

                eye_y, eye_x = wm.extract_eye_pos(o)
                norm_eye_pos = wm.eye_bounds.norm_pos(eye_y, eye_x, dtype=y.dtype)
                pos_emb = wm.encode_eye_pos(norm_eye_pos)

                e_valid_mask = wm.get_eye_valid_mask(o)
                cont_mask = utils.get_mask(torch.ones(n, dtype=torch.bool, device=device))
                if rng.random() < self.eval_eps:
                    a, _, e, _, state = agent.act_random(state, cont_mask, rng, e_valid_mask)
                else:
                    a, _, e, _, state = agent.act(state, cont_mask, y, temperature=self.eval_temp, e_valid_mask=e_valid_mask, pos_emb=pos_emb)
                a_cpu = a.cpu().numpy()
                e_cpu = e.cpu().numpy()
                return a_cpu, e_cpu, state

        stats = self.eval_collector.collect_episode_stats(seed, num_eps, policy)

        def aggregate(xs, key):
            return {
                key: np.mean(xs),
                f"{key}_std": np.std(xs),
                f"{key}_min": np.min(xs),
                f"{key}_max": np.max(xs)
            }

        metrics = {
            **aggregate(stats['episode_reward'], 'episode_reward'),
            **aggregate(stats['episode_length'], 'episode_length')
        }

        return metrics

    def close(self):
        if self.eval_collector:
            self.eval_collector.close()