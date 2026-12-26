"""
eval.py

Evaluation and gaze-tracking visualization for ModWorldModel + ModAgent checkpoints.
"""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import torch
from ruamel import yaml
from torchvision.utils import make_grid
from tqdm import tqdm

from configs.constants import LUMA_VALS
from configs.globals import ROM
from modules import environment as e
from modules import utils
from modules.actor_critic import ModActorCriticPolicy
from modules.agent import ModAgent
from modules.wm import ModWorldModel

FOVEA_COLOR = np.array([255, 255, 0], dtype=np.uint8)      # Yellow: 1.0x RGB fovea
PERIPH_COLOR = np.array([0, 220, 255], dtype=np.uint8)    # Cyan: multi_patch periphery
CENTER_DOT_COLOR = np.array([255, 60, 60], dtype=np.uint8)


def strip_orig_mod(state_dict: dict) -> dict:
    """Remove torch.compile '_orig_mod.' prefixes if present."""
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


def rgb_to_gray_3ch(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 frame to 3-channel grayscale."""
    weights = np.array(LUMA_VALS, dtype=np.float32)
    gray = np.sum(frame.astype(np.float32) * weights, axis=-1, keepdims=True)
    return np.repeat(gray, 3, axis=-1).clip(0, 255).astype(np.uint8)


def paint_box(
    frame: np.ndarray,
    y0: int,
    x0: int,
    h: int,
    w: int,
    rgb: np.ndarray,
    thickness: int = 1,
) -> None:
    """Draw a hollow rectangle from top-left (y0, x0) with size (h, w) in-place."""
    fh, fw = frame.shape[:2]
    y1 = y0 + h - 1
    x1 = x0 + w - 1

    x_min = max(0, x0)
    x_max = min(fw, x1 + 1)
    y_min = max(0, y0)
    y_max = min(fh, y1 + 1)

    if x_min >= x_max or y_min >= y_max:
        return

    for t in range(thickness):
        if 0 <= y0 + t < fh:
            frame[y0 + t, x_min:x_max] = rgb
        if 0 <= y1 - t < fh:
            frame[y1 - t, x_min:x_max] = rgb
        if 0 <= x0 + t < fw:
            frame[y_min:y_max, x0 + t] = rgb
        if 0 <= x1 - t < fw:
            frame[y_min:y_max, x1 - t] = rgb


def paint_dot(frame: np.ndarray, cy: int, cx: int, rgb: np.ndarray, radius: int = 1) -> None:
    """Draw a small filled dot at (cy, cx) in-place."""
    fh, fw = frame.shape[:2]
    y_min = max(0, cy - radius)
    y_max = min(fh, cy + radius + 1)
    x_min = max(0, cx - radius)
    x_max = min(fw, cx + radius + 1)
    if x_min < x_max and y_min < y_max:
        frame[y_min:y_max, x_min:x_max] = rgb


def render_annotated_frames(
    raw_frames: list[np.ndarray],
    patch_positions: list[np.ndarray],
    patch_size: tuple[int, int],
    multi_patch: list[float] | None = None,
    fovea_color_only: bool = False,
    draw_periph: bool = True,
) -> list[np.ndarray]:
    """Annotate full-resolution frames with exact foveal and peripheral gaze boxes."""
    ph, pw = patch_size
    annotated = []

    for raw, pos in zip(raw_frames, patch_positions):
        y0, x0 = int(pos[0]), int(pos[1])

        if fovea_color_only:
            canvas = rgb_to_gray_3ch(raw)
            canvas[y0:y0 + ph, x0:x0 + pw] = raw[y0:y0 + ph, x0:x0 + pw]
        else:
            canvas = raw.copy()

        # Draw peripheral crop box(es) using EyePatchWrapper._get_multi_patch geometry
        if draw_periph and multi_patch:
            for scale in multi_patch:
                h2, w2 = int(scale * ph), int(scale * pw)
                y2 = int(y0 - 0.5 * (h2 - ph))
                x2 = int(x0 - 0.5 * (w2 - pw))
                paint_box(canvas, y2, x2, h2, w2, PERIPH_COLOR, thickness=1)

        # Draw 1.0x foveal box and center dot
        paint_box(canvas, y0, x0, ph, pw, FOVEA_COLOR, thickness=2)
        paint_dot(canvas, y0 + ph // 2, x0 + pw // 2, CENTER_DOT_COLOR, radius=1)
        annotated.append(canvas)

    return annotated


def save_video(frames: list[np.ndarray], dest: Path, fps: int = 30) -> None:
    """Write annotated frames to an MP4 video."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with iio.imopen(dest, "w", plugin="pyav") as writer:
        writer.init_video_stream("libx264", fps=fps)
        for frame in tqdm(frames, desc="Encoding video", unit="frame"):
            writer.write_frame(frame)
    print(f"Wrote {len(frames)} frames to {dest}")


def save_png_frames(frames: list[np.ndarray], out_dir: Path, every: int = 1) -> None:
    """Dump annotated full-resolution PNG frames for paper figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for idx in range(0, len(frames), every):
        iio.imwrite(out_dir / f"frame_{idx:05d}.png", frames[idx])
        saved += 1
    print(f"Saved {saved} PNG frames to {out_dir}")


def main(game=ROM.Breakout_NoFrameskip):
    parser = ArgumentParser()
    parser.add_argument("--device", type=str, required=True, help="Device for inference (e.g., cuda:0 or cpu)")
    parser.add_argument("--game", type=str, default=game, help="Atari ROM name")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--config", type=str, required=True, help="YAML config file path")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing wm.pt and agent.pt")
    parser.add_argument("--num", type=int, default=1, help="Number of evaluation episodes")
    parser.add_argument("--temp", type=float, default=None, help="Override policy sampling temperature")
    parser.add_argument("--amp", default=False, action="store_true", help="Enable autocast")
    parser.add_argument("--compile", default=False, action="store_true", help="Enable torch.compile")
    parser.add_argument("--episodic_life", default=False, action="store_true", help="Keep episodic life termination")
    parser.add_argument("--fovea_color_only", default=False, action="store_true", help="Grayscale outside fovea")
    parser.add_argument("--no_periph_box", default=False, action="store_true", help="Hide peripheral crop box")
    parser.add_argument("--viz", default=False, action="store_true", help="Display sampled frame grid")
    parser.add_argument("--recons", type=int, default=8, help="Number of frames in sampled grid")
    parser.add_argument("--record", default=False, action="store_true", help="Save MP4 video")
    parser.add_argument("--record_dir", type=str, default="recordings", help="Output directory for videos/frames")
    parser.add_argument("--save_frames", default=False, action="store_true", help="Export PNG frames")
    parser.add_argument("--frame_stride", type=int, default=1, help="Save every Nth PNG frame")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_dict = yaml.YAML(typ="safe", pure=True).load(f)
    config = SimpleNamespace(**config_dict)

    device = torch.device(args.device)
    autocast = lambda: torch.autocast(device_type=device.type, enabled=args.amp)
    compile_ = lambda mod: torch.compile(mod, dynamic=True, disable=not args.compile)

    seed = (args.seed + 42) * 27
    rng = utils.seed_all(seed)

    # Build eye environment with full-resolution frame info enabled
    env_kwargs = dict(config.env)
    env_kwargs["show_frame_info"] = True
    env_kwargs["episodic_life"] = args.episodic_life
    env = e.eye_env(args.game, **env_kwargs)

    y_dim = config.wm["y_dim"]
    game_action_space = env.get_wrapper_attr("game_action_space")
    eye_action_space = env.get_wrapper_attr("eye_action_space")
    a_dim = game_action_space.n
    e_dim = eye_action_space.n
    eye_cadence = config.eye_cadence
    center_gaze = config.env["init_eye_pos"] == "center"

    eye_bounds_cfg = {
        "frame_shape": env.get_wrapper_attr("frame_size"),
        "patch_size": env.get_wrapper_attr("patch_size"),
        "mov_scale": env.get_wrapper_attr("mov_scale"),
    }
    eye_pos_dim = 2 + 4 * config.wm["num_pos_freqs"]

    policy = ModActorCriticPolicy(
        y_dim,
        a_dim,
        e_dim,
        config.policy["actor"],
        config.policy["critic"],
        compile_=compile_,
        eye_pos_dim=eye_pos_dim,
        device=device,
    )
    agent = ModAgent(
        policy,
        game_action_space,
        eye_action_space,
        eye_cadence,
        center_gaze,
        config.action_stack,
    )
    wm = ModWorldModel(
        env.observation_space,
        agent.stack_act_space,
        agent.stack_eye_space,
        eye_cadence,
        **config.wm,
        eye_bounds_cfg=eye_bounds_cfg,
        compile_=compile_,
        device=device,
    )

    ckpt_dir = Path(args.dir)
    wm_ckpt = strip_orig_mod(torch.load(ckpt_dir / "wm.pt", map_location=device, weights_only=True))
    ag_ckpt = strip_orig_mod(torch.load(ckpt_dir / "agent.pt", map_location=device, weights_only=True))
    wm.load_state_dict(wm_ckpt, strict=True)
    agent.load_state_dict(ag_ckpt, strict=True)

    wm.eval()
    agent.eval()

    eval_temp = args.temp
    if eval_temp is None:
        eval_temp = config.trainer.get("agent_trainer", {}).get(
            "eval_temp", config.trainer.get("env_temp", 1.0)
        )
    print(f"Loaded checkpoints from {ckpt_dir} | eval_temp={eval_temp} | center_gaze={center_gaze}")

    cont_mask = utils.get_mask(torch.ones(1, dtype=torch.bool, device=device))
    episodes = []

    with autocast(), torch.no_grad():
        for ep in range(args.num):
            o, info = env.reset(seed=seed + ep)
            agent_state = agent.start()
            done = False
            ep_reward = 0.0
            frames = [info["frame"].copy()]
            positions = [info["patch_pos"].copy()]

            while not done:
                o_t = torch.as_tensor(np.asarray(o), dtype=torch.uint8, device=device).unsqueeze(0)
                y = wm.encode(o_t)
                e_valid_mask = wm.get_eye_valid_mask(o_t)

                eye_y, eye_x = wm.extract_eye_pos(o_t)
                norm_eye_pos = wm.eye_bounds.norm_pos(eye_y, eye_x, dtype=y.dtype)
                pos_emb = wm.encode_eye_pos(norm_eye_pos)

                a, _, e_act, _, agent_state = agent.act(
                    agent_state,
                    cont_mask,
                    y,
                    temperature=eval_temp,
                    e_valid_mask=e_valid_mask,
                    pos_emb=pos_emb,
                )

                o, reward, term, trunc, info = env.step((a.cpu().item(), e_act.cpu().item()))
                frames.append(info["frame"].copy())
                positions.append(info["patch_pos"].copy())
                ep_reward += float(reward)
                done = term or trunc

            print(f"Episode {ep}: return={ep_reward:.1f}, steps={len(frames) - 1}")
            episodes.append({"episode": ep, "return": ep_reward, "frames": frames, "patch_pos": positions})

    env.close()

    # Select the highest-scoring episode for visualization
    best_ep = max(episodes, key=lambda d: d["return"])
    patch_size = env_kwargs["patch_size"]
    if isinstance(patch_size, int):
        patch_size = (patch_size, patch_size)
    multi_patch = env_kwargs.get("multi_patch")

    annotated = render_annotated_frames(
        best_ep["frames"],
        best_ep["patch_pos"],
        patch_size=patch_size,
        multi_patch=multi_patch,
        fovea_color_only=args.fovea_color_only,
        draw_periph=not args.no_periph_box,
    )

    out_root = Path(args.record_dir)
    run_tag = ckpt_dir.name

    if args.record:
        save_video(annotated, out_root / f"{args.game}_{run_tag}_gaze.mp4", fps=30)

    if args.save_frames:
        save_png_frames(annotated, out_root / f"{args.game}_{run_tag}_frames", every=args.frame_stride)

    if args.viz:
        n = min(args.recons, len(annotated))
        start = int(rng.integers(0, max(1, len(annotated) - n + 1)))
        sample = annotated[start:start + n]
        grid_t = make_grid(torch.from_numpy(np.stack(sample)).permute(0, 3, 1, 2), nrow=4, padding=2)
        plt.figure(figsize=(8, 6))
        plt.imshow(grid_t.permute(1, 2, 0).numpy())
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()