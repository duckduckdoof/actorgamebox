"""
environment.py

Author: Caleb Scott

---

Create and run atari-based environment.

"""

# IMPORTS
# This is needed to specify which video driver to use (linux).
import os

os.environ['SDL_VIDEODRIVER'] = "x11"

from functools import partial

import ale_py
import cv2
import gymnasium as gym
import numpy as np

from configs.constants import LUMA_VALS
from configs.globals import ROM

# Register ALE before using the Atari ROMs
gym.register_envs(ale_py)

# For a custom atari environment. Bring-your-own wrappers (BYOW).
def byow_atari_env(
        wrappers:           list[partial | gym.Env],
        game_name:          str  = ROM.Pong_NoFrameskip,
        full_action_space:  bool = False,
        make:               bool = True
    ):
    env_id = game_name
    kwargs = {'full_action_space': full_action_space}
    if make:
        env = gym.make(env_id, **kwargs)
        for wrapper in wrappers:
            env = wrapper(env)
        return env
    else:
        return env_id, wrappers, kwargs


def simple_atari_env(
        game_name:          str  = ROM.Pong_NoFrameskip, 
        max_frames:         int  = 108000, 
        full_action_space:  bool = False, 
        frame_skip:         int  = 1,
        frame_stack:        int  = 1,
        episodic_life:      bool = True,
        grayscale:          bool = False,
        make:               bool = True
    ):
    """ Much simpler atari environment. Does not resize the game frames. """
    env_id = game_name
    wrappers = [
        partial(
            gym.wrappers.TimeLimit,
            max_episode_steps=max_frames
        ),
        partial(
            gym.wrappers.RepeatAction,
            num_repeats=frame_skip
        ),
        partial(
            gym.wrappers.FrameStackObservation,
            stack_size=frame_stack
        ),
        partial(
            gym.wrappers.GrayscaleObservation,
            keep_dim=True
        ) if grayscale else None,
        EpisodicLifeWrapper if episodic_life else None,
        FireResetWrapper if episodic_life and 'Breakout' in game_name else None,
        FireLifeWrapper if not episodic_life and 'Breakout' in game_name  else None,
    ]
    wrappers = [w for w in wrappers if w]
    kwargs = {'full_action_space': full_action_space}

    if make:
        env = gym.make(env_id, **kwargs)
        for wrapper in wrappers:
            env = wrapper(env)
        return env
    else:
        return env_id, wrappers, kwargs

def eye_env(
        # Gym game args
        game_name:          str  = ROM.Pong_NoFrameskip,
        max_frames:         int  = 108000, 
        full_action_space:  bool = False, 
        frame_skip:         int  = 1,
        frame_stack:        int  = 1,
        episodic_life:      bool = True,
        grayscale:          bool = False,

        # Eye env args
        patch_size:         int | tuple[int, int]           = 64,
        mov_scale:          float                           = 1.0,
        multi_patch:        list | None                     = None,
        coord_conv:         bool                            = True,
        show_frame_info:    bool                            = False,
        init_eye_pos:       str                             = "random",

        # Make the game or set it up for later
        make: bool = True
    ):
    """
    Atari environment, including eye sacchade wrapper for additional actions.
    """
    env_id = game_name
    wrappers = [
        partial(
            gym.wrappers.TimeLimit,
            max_episode_steps=max_frames
        ),
        partial(
            gym.wrappers.RepeatAction,
            num_repeats=frame_skip
        ),
        partial(
            gym.wrappers.GrayscaleObservation,
            keep_dim=True
        ) if grayscale else None,
        partial(
            EyePatchWrapper,
            patch_size=patch_size,
            mov_scale=mov_scale,
            multi_patch=multi_patch,
            show_frame_info=show_frame_info,
            init_eye_pos=init_eye_pos
        ),
        CoordEyePatchWrapper if coord_conv else None,
        partial(
            gym.wrappers.FrameStackObservation,
            stack_size=frame_stack
        ) if frame_stack else None,
        ModEpisodicLifeWrapper if episodic_life else None,
        ModFireResetWrapper if episodic_life and 'Breakout' in game_name else None,
        ModFireLifeWrapper if not episodic_life and 'Breakout' in game_name  else None,
    ]
    wrappers = [w for w in wrappers if w]
    kwargs = {'full_action_space': full_action_space}

    if make:
        env = gym.make(env_id, **kwargs)
        for wrapper in wrappers:
            env = wrapper(env)
        return env
    else:
        return env_id, wrappers, kwargs

def atari_env(
        game_name:          str                             = ROM.Pong_NoFrameskip,
        episodic_life:      bool                            = False,
        full_action_space:  bool                            = False,
        make:               bool                            = True,
        grayscale:          bool                            = False,
        frame_skip:         int | None                      = 1,
        frame_stack:        int | None                      = None,
        resolution:         int | tuple[int, int] | None    = None,
        noop_max:           int                             = 30,
        max_frames:         int                             = 108000,
    ):
    if max_frames > 108000:
        raise NotImplementedError("NoFrameskip-v4 does not support max frames > 108000")

    atari_args = {
        'noop_max': noop_max,
        'frame_skip': frame_skip,
        'terminal_on_life_loss': False,
        'grayscale_obs': grayscale,
        'grayscale_newaxis': True
    }
    if resolution:
        atari_args['screen_size'] = resolution

    env_id = game_name
    wrappers = [
        partial(
            gym.wrappers.TimeLimit,
            max_episode_steps=max_frames
        ),
        partial(
            gym.wrappers.AtariPreprocessing, 
            **atari_args
        ),
        partial(
            gym.wrappers.FrameStackObservation,
            stack_size=frame_stack
        ) if frame_stack else None,
        EpisodicLifeWrapper if episodic_life else None,
        FireResetWrapper if episodic_life and 'Breakout' in game_name else None,
        FireLifeWrapper if not episodic_life and 'Breakout' in game_name  else None,
    ]
    wrappers = [w for w in wrappers if w]

    kwargs = {'full_action_space': full_action_space}

    if make:
        env = gym.make(env_id, **kwargs)
        for wrapper in wrappers:
            env = wrapper(env)
        return env
    else:
        return env_id, wrappers, kwargs


def rgb_to_gray_1ch(frames: np.ndarray) -> np.ndarray:
    """Converts an RGB uint8 array to 1-channel grayscale."""
    weights = np.array(LUMA_VALS)
    gray = np.sum(frames * weights, axis=-1, keepdims=True)
    return gray.astype(frames.dtype)


# CLASSES
class EyePatchWrapper(gym.Wrapper):
    """ 
    Custom environment wrapper for 'eye' sacchade movements given
    frames fed from the overarching game environment.

    For this project, it is expected that there is a framestack dimension:
    (F, C, H, W)

    We give (H, W, C), so a dimension is added, but this must be reflected
    in the config YAML file.
    """

    def __init__(
            self, 
            env:                gym.Env,
            multi_patch:        list[float] | None              = None,
            patch_size:         int | tuple[int, int]           = 64,
            mov_scale:          float                           = 1.0,
            show_frame_info:    bool                            = False,
            init_eye_pos:       str                             = "random"
        ):
        super().__init__(env)
        self.game_env = env

        self.frame_size = self.observation_space.shape[:2]

        # Perform sanity checks here.
        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size)
        elif isinstance(patch_size, tuple):
            self.patch_size = patch_size
        else:
            raise TypeError("patch_size must be either int or tuple[int, int].")

        # The last dim of frame is color channels (RGB)
        if multi_patch and isinstance(multi_patch, list):
            # Multi-patches must be bigger, and thus have higher coefficients for magnification.
            # They are also captured in grayscale.
            num_large_frames = sum([p > 1.0 for p in multi_patch])
            self.obs_shape = (*self.patch_size, self.game_env.observation_space.shape[-1] + num_large_frames)
            self.multi_patch = multi_patch
        else:
            self.obs_shape = (*self.patch_size, self.game_env.observation_space.shape[-1])
            self.multi_patch = None
        self.observation_space = gym.spaces.Box(0, 255, self.obs_shape, dtype=np.uint8)

        self.init_eye_pos = init_eye_pos

        # Eye movement map from discrete space.
        self.mov_scale = mov_scale
        self.eye_action_to_displacement = {
            0: np.array([0., 0.]) * mov_scale,    # NOOP
            1: np.array([1., 0.]) * mov_scale,    # DOWN
            2: np.array([-1., 0.]) * mov_scale,   # UP
            3: np.array([0., 1.]) * mov_scale,    # RIGHT
            4: np.array([0., -1.]) * mov_scale,   # LEFT
            5: np.array([1., 1.]) * mov_scale,    # DOWN_RIGHT
            6: np.array([-1., 1.]) * mov_scale,   # UP_RIGHT
            7: np.array([-1., -1.]) * mov_scale,  # UP_LEFT
            8: np.array([1., -1.]) * mov_scale,   # DOWN_LEFT
        }

        self.show_frame_info = show_frame_info

        # Organize action spaces for eye + game
        self.game_action_space_ = env.action_space
        self.eye_action_space_ = gym.spaces.Discrete(len(self.eye_action_to_displacement))
        self.action_space = gym.spaces.MultiDiscrete([
            self.game_action_space.n,
            self.eye_action_space.n
        ])

    @property
    def game_action_space(self):
        return self.game_action_space_

    @property
    def eye_action_space(self):
        return self.eye_action_space_

    def _get_bounds(self):
        return self.frame.shape[0] - self.patch_size[0], self.frame.shape[1] - self.patch_size[1]

    def _in_bounds(self, y: int, x: int):
        # Optimized for better performance than using np array copies
        max_y = self.frame.shape[0] - self.patch_size[0]
        max_x = self.frame.shape[1] - self.patch_size[1]
        return 0 <= y < max_y and 0 <= x < max_x

    def _in_frame(self, pos: np.ndarray):
        br = np.array([self.frame.shape[0], self.frame.shape[1]])
        tl = np.array([0,0])
        return np.all((pos >= tl) & (pos < br))

    def _rand_patch_pos(self):
        """ Returns a random position within the frame (accounting for patch size) """
        h, w = self._get_bounds()
        return self.np_random.integers((0, 0), (h, w))

    def _get_patch(self):
        return self._get_multi_patch() if self.multi_patch else self._get_single_patch()

    def _get_single_patch(self):
        """ Given the location of the top-left position of the patch, return the patch. """
        y, x = self.patch_pos
        h, w = self.patch_size[0], self.patch_size[1]
        return self.frame[y:y+h, x:x+w, :]

    def _get_multi_patch(self):
        """ 
        Given the location of the top-left position of the patch, return
        a 3-channel stack of patches, where:
            - the first patch is a 1:1 copy of the perceptual area
            - the second patch is a larger (1.5x) field, downscaled to fit the patch size
            - the third patch is a larger (2.0x) field, downscaled to fit the patch size
        """
        # Get first patch, coords, size
        p1 = self._get_single_patch()
        y, x = self.patch_pos
        h, w = self.patch_size[0], self.patch_size[1]

        # Return (y,x), (h,w) of new larger patch derived from original patch.
        def get_larger_patch(y, x, h, w, size):
            h2, w2 = int(size * h), int(size * w)
            dh2, dw2 = 0.5*(h2 - h), 0.5*(w2 - w)
            y2, x2 = int(y - dh2), int(x - dw2)
            return y2, x2, h2, w2

        # Fill new patch with original frame, or 0 if out of bounds.
        def fill_patch_from_frame(y, x, h, w):
            fh, fw, c = self.frame.shape
            p2 = np.zeros((h, w, c), dtype=np.uint8)

            src_y0 = max(0, y)
            src_x0 = max(0, x)
            src_y1 = min(fh, y + h)
            src_x1 = min(fw, x + w)

            if src_y1 <= src_y0 or src_x1 <= src_x0:
                return p2

            dst_y0 = src_y0 - y
            dst_x0 = src_x0 - x
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x1 = dst_x0 + (src_x1 - src_x0)

            p2[dst_y0:dst_y1, dst_x0:dst_x1] = self.frame[src_y0:src_y1, src_x0:src_x1]
            return p2

        # Get patches from the first, then resize to original patch size.
        multi_patches = [p1]
        for scale in self.multi_patch:
            y2, x2, h2, w2 = get_larger_patch(y, x, h, w, scale) 
            p2 = fill_patch_from_frame(y2, x2, h2, w2)
            if scale > 1.0:
                p2 = rgb_to_gray_1ch(p2)
                # For the time being, it seems that the downscaled gray area is
                # Still too fine detail for the model to rely on fine-grained color
                #   foveal crop for focus.
                # So, we'll need to downsample the gray area more to prevent it from
                #   relying too heavily on the gray info.
                p2 = cv2.resize(p2, (12, 12), interpolation=cv2.INTER_AREA)
                p2 = cv2.resize(p2, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                p2 = cv2.resize(p2, (w, h), interpolation=cv2.INTER_AREA)
            if p2.ndim == 2:
                p2 = np.expand_dims(p2, axis=-1)
            multi_patches.append(p2)

        # Stack multiple patches into RGB-axis of (H, W, RGB) without new dim
        return np.concatenate(multi_patches, axis=2)

    def _update_patch_pos(self, disp: np.ndarray):
        """ Given vector displacement of patch position, update location """
        # Clamp the movement on the edges of the frame.
        max_y, max_x = self._get_bounds()
        updated_pos = self.patch_pos + disp
        updated_pos = np.clip(updated_pos, [0, 0], [max_y, max_x])
        self.patch_pos = updated_pos.astype(int)

    def _get_info(self):
        return {
            'patch_pos': self.patch_pos,
            'frame': self.frame,
            'bounds': self._get_bounds()
        }

    def reset(self, seed: int | None = None, options = None):
        """ Starts a new episode. """
        # Reset the game environment + eye postition on frame.
        self.frame, _ = self.game_env.reset(seed=seed, options=options)
        assert self.frame_size ==  self.frame.shape[:2]

        # Get initial patch position
        if self.init_eye_pos == "random":
            self.patch_pos = self._rand_patch_pos()
        elif self.init_eye_pos == "center":
            # NOOP CENTER TEST
            y, x = self._get_bounds()
            self.patch_pos = np.array([y//2, x//2], dtype=int)
        else:
            raise ValueError(f"Invalid init eye pos type: {self.init_eye_pos}")

        if not self._in_bounds(self.patch_pos[0], self.patch_pos[1]):
            raise ValueError(f"Initial position {self.patch_pos} must be within bounds: {self._get_bounds()}")

        p = self._get_patch()
        info = self._get_info() if self.show_frame_info else {}
        return p, info

    def _eye_act(self, action):
        """ Eye sacchade movement. """
        di = self.eye_action_to_displacement[action]
        self._update_patch_pos(di)
        obs = self._get_patch()
        return obs

    def _game_act(self, action):
        """ Game actions. """
        self.frame, rew, term, trunc, _ = self.game_env.step(action)
        return rew, term, trunc

    def step(self, action):
        game_action, eye_action = int(action[0]), int(action[1])
        
        # Get reward from selected action (+termination)
        rew, term, trunc = self._game_act(game_action)

        # Using the updated frame after the game action, update the eye action and return the patch
        eye_patch = self._eye_act(eye_action)

        # Optionally return info on the game.
        info = self._get_info() if self.show_frame_info else {}

        return eye_patch, rew, term, trunc, info

class CoordEyePatchWrapper(gym.Wrapper):
    """
    CoordConv ref: https://arxiv.org/abs/1807.03247

    Uses hard-coded YX channels appended in the channel dimension of images to
    embed positional information about the pixels, which the model can take
    advantage of.

    We will use this implementation, with the added feature of translating the entire
    YX channels by an amount determined by the eye position of the sacchade on the screen frame.

    Requires that an EyePatchWrapper is used before this one.
    """

    def __init__(self, env: EyePatchWrapper):
        super().__init__(env)

        # We are adding two channels with positional information, so edit the observation shape
        self.obs_shape = (*self.env.obs_shape[:-1], self.env.obs_shape[-1] + 2)
        self.observation_space = gym.spaces.Box(0, 255, self.obs_shape, dtype=np.uint8)
        self.action_space = self.env.action_space
        self.grid = None

    def _get_coord_channels(self):
        """ Places Coord channels (y,x) into the channels of the image payload. """
        h, w = self.env.patch_size
        dy, dx = self.env.patch_pos
        return self.grid[dy:dy+h, dx:dx+w]

    def _update_grid(self):
        fh, fw = self.env.frame.shape[:2]
        ys = np.round(np.linspace(0, 255, fh)).astype(np.uint8)
        xs = np.round(np.linspace(0, 255, fw)).astype(np.uint8)
        grid = np.empty((fh, fw, 2), dtype=np.uint8)
        grid[:, :, 0] = ys[:, None]
        grid[:, :, 1] = xs[None, :]
        self.grid = grid

    def reset(self, seed: int | None = None, options = None):
        frame, info = self.env.reset(seed, options)
        # We don't need to compute the grid more than once.
        if self.grid is None or self.grid.shape[:2] != self.env.frame.shape[:2]:
            self._update_grid()
        # Concat on the channel axis
        cat = np.concatenate((frame, self._get_coord_channels()), axis=-1)
        return cat, info

    def step(self, action):
        frame, rew, term, trunc, info = self.env.step(action)
        # Concat on the channel axis
        cat = np.concatenate((frame, self._get_coord_channels()), axis=-1)
        return cat, rew, term, trunc, info

class EpisodicLifeWrapper(gym.Wrapper):
    # different from AtariPreprocessing: real reset only when game over

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.game_over = True

    def _ale_lives(self):
        return self.env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        if self.game_over:
            o, info = self.env.reset(**kwargs)
        else:
            # noop after lost life
            o, _, _, _, info = self.env.step(0)
        self.lives = self._ale_lives()
        return o, info

    def step(self, action):
        next_o, next_r, next_term, next_trunc, info = self.env.step(action)
        self.game_over = next_term or next_trunc or self.game_over
        lives = self._ale_lives()
        if lives < self.lives and lives > 0:
            next_term = True
        self.lives = lives
        return next_o, next_r, next_term, next_trunc, info

class FireResetWrapper(gym.Wrapper):
    # adopted from https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/atari_wrappers.py

    def __init__(self, env):
        super().__init__(env)
        action_meanings = env.unwrapped.get_action_meanings()
        self.fire = len(action_meanings) >= 3 and action_meanings[1] == 'FIRE'
        self.reset_reward = None

    def reset(self, **kwargs):
        if not self.fire:
            return self.env.reset(**kwargs)

        self.env.reset(**kwargs)

        _, next_r, next_term, next_trunc, _ = self.env.step(1)
        self.reset_reward = next_r
        if next_term or next_trunc:
            self.env.reset(**kwargs)
            self.reset_reward = 0

        o, next_r, next_term, next_trunc, info = self.env.step(2)
        self.reset_reward += next_r
        if next_term or next_trunc:
            o, info = self.env.reset(**kwargs)
            self.reset_reward = None

        return o, info

    def step(self, action):
        next_o, next_r, next_term, next_trunc, info = self.env.step(action)
        if self.reset_reward is not None:
            next_r += self.reset_reward
            self.reset_reward = None
        return next_o, next_r, next_term, next_trunc, info


class FireLifeWrapper(gym.Wrapper):
    # adopted from https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/atari_wrappers.py

    def __init__(self, env):
        super().__init__(env)
        action_meanings = env.unwrapped.get_action_meanings()
        self.fire = len(action_meanings) >= 3 and action_meanings[1] == 'FIRE'
        self.lives = 0
        self.reset_reward = None

    def _ale_lives(self):
        return self.env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        if not self.fire:
            return self.env.reset(**kwargs)

        self.env.reset(**kwargs)

        _, next_reward, next_term, next_trunc, _ = self.env.step(1)
        self.reset_reward = next_reward
        if next_term or next_trunc:
            self.env.reset(**kwargs)
            self.reset_reward = 0

        o, next_reward, next_term, next_trunc, info = self.env.step(2)
        self.reset_reward += next_reward
        if next_term or next_trunc:
            o, info = self.env.reset(**kwargs)
            self.reset_reward = None

        self.lives = self._ale_lives()
        return o, info

    def step(self, action):
        next_o, next_r, next_term, next_trunc, info = self.env.step(action)
        if self.reset_reward is not None:
            next_r += self.reset_reward
            self.reset_reward = None

        if not self.fire:
            return next_o, next_r, next_term, next_trunc, info

        lives = self._ale_lives()
        if not (next_term or next_trunc) and lives < self.lives and lives > 0:
            _, next_r_, next_term, next_trunc, _ = self.env.step(1)
            self.reset_reward = next_r_
            if not (next_term or next_trunc):
                _, next_r_, next_term, next_trunc, _ = self.env.step(2)
                self.reset_reward += next_r_
        self.lives = lives
        return next_o, next_r, next_term, next_trunc, info

class ModEpisodicLifeWrapper(gym.Wrapper):
    # different from AtariPreprocessing: real reset only when game over
    # Modified for multi action space for saccade models.

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.game_over = True

    def _ale_lives(self):
        return self.env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        if self.game_over:
            o, info = self.env.reset(**kwargs)
        else:
            # noop after lost life
            o, _, _, _, info = self.env.step((0, 0))
        self.lives = self._ale_lives()
        return o, info

    def step(self, action):
        next_o, next_r, next_term, next_trunc, info = self.env.step(action)
        self.game_over = next_term or next_trunc or self.game_over
        lives = self._ale_lives()
        if lives < self.lives and lives > 0:
            next_term = True
        self.lives = lives
        return next_o, next_r, next_term, next_trunc, info

class ModFireResetWrapper(gym.Wrapper):
    # adopted from https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/atari_wrappers.py
    # Modified for multi action space for saccade models.

    def __init__(self, env):
        super().__init__(env)
        action_meanings = env.unwrapped.get_action_meanings()
        self.fire = len(action_meanings) >= 3 and action_meanings[1] == 'FIRE'
        self.reset_reward = None

    def reset(self, **kwargs):
        if not self.fire:
            return self.env.reset(**kwargs)

        self.env.reset(**kwargs)

        _, next_r, next_term, next_trunc, _ = self.env.step((1, 0))
        self.reset_reward = next_r
        if next_term or next_trunc:
            self.env.reset(**kwargs)
            self.reset_reward = 0

        o, next_r, next_term, next_trunc, info = self.env.step((2, 0))
        self.reset_reward += next_r
        if next_term or next_trunc:
            o, info = self.env.reset(**kwargs)
            self.reset_reward = None

        return o, info

    def step(self, action):
        next_o, next_r, next_term, next_trunc, info = self.env.step(action)
        if self.reset_reward is not None:
            next_r += self.reset_reward
            self.reset_reward = None
        return next_o, next_r, next_term, next_trunc, info


class ModFireLifeWrapper(gym.Wrapper):
    # adopted from https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/atari_wrappers.py
    # Modified for multi action space for saccade models.

    def __init__(self, env):
        super().__init__(env)
        action_meanings = env.unwrapped.get_action_meanings()
        self.fire = len(action_meanings) >= 3 and action_meanings[1] == 'FIRE'
        self.lives = 0
        self.reset_reward = None

    def _ale_lives(self):
        return self.env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        if not self.fire:
            return self.env.reset(**kwargs)

        self.env.reset(**kwargs)

        _, next_reward, next_term, next_trunc, _ = self.env.step((1, 0))
        self.reset_reward = next_reward
        if next_term or next_trunc:
            self.env.reset(**kwargs)
            self.reset_reward = 0

        o, next_reward, next_term, next_trunc, info = self.env.step((2, 0))
        self.reset_reward += next_reward
        if next_term or next_trunc:
            o, info = self.env.reset(**kwargs)
            self.reset_reward = None

        self.lives = self._ale_lives()
        return o, info

    def step(self, action):
        next_o, next_r, next_term, next_trunc, info = self.env.step(action)
        if self.reset_reward is not None:
            next_r += self.reset_reward
            self.reset_reward = None

        if not self.fire:
            return next_o, next_r, next_term, next_trunc, info

        lives = self._ale_lives()
        if not (next_term or next_trunc) and lives < self.lives and lives > 0:
            _, next_r_, next_term, next_trunc, _ = self.env.step((1, 0))
            self.reset_reward = next_r_
            if not (next_term or next_trunc):
                _, next_r_, next_term, next_trunc, _ = self.env.step((2, 0))
                self.reset_reward += next_r_
        self.lives = lives
        return next_o, next_r, next_term, next_trunc, info
