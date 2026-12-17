"""
main_sgf.py

Author: Caleb Scott

---

Kick-off file for SGF-like training/eval of agent.
"""

# IMPORTS
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import torch
from ruamel import yaml

import wandb
from configs.globals import ROM
from modules import environment as e
from modules import utils
from modules.actor_critic import ModActorCriticPolicy
from modules.agent import ModAgent
from modules.trainer import ModTrainer
from modules.wm import ModWorldModel


# MAIN
def main(game=ROM.Pong_NoFrameskip):
    parser = ArgumentParser()
    parser.add_argument("--device", type=str, required=True, help='Device used for training')
    parser.add_argument("--game", type=str, required=True, default=game, help="Choice of Atari game")
    parser.add_argument("--seed", type=int, required=True, help="Random seed for reproducibility")
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--mode", type=str, nargs='?', help="W&B mode")
    parser.add_argument("--project", type=str, nargs='?', help="W&B project")
    parser.add_argument("--name", type=str, nargs='?', help="W&B run name")
    parser.add_argument("--group", type=str, nargs='?', help="W&B group name")
    parser.add_argument("--notes", type=str, nargs='?', help="W&B notes")
    parser.add_argument("--wm_eval", type=str, default='none', help="World model evaluation: 'none', 'decoder'")
    parser.add_argument("--agent_eval", type=str, default='all', help="Agent model evaluation: 'none', 'all', 'final'")
    parser.add_argument("--amp", default=False, action='store_true', help="Use automatic mixed precision training")
    parser.add_argument("--compile", default=False, action='store_true', help="Whether to use torch.compile")
    parser.add_argument("--save", default=False, action='store_true', help="Save the model after training.")
    parser.add_argument("--debug", default=False, action='store_true', help="Debug the model without sending to wandb")
    args = parser.parse_args()

    # Load from config file
    with open(args.config, 'r') as f:
        config = yaml.YAML(typ='safe', pure=True).load(f)

    # Update config with command line args
    config = {
        **config, 
        'config': args.config, 
        'game': args.game,
        'seed': args.seed,
        'wm_eval': args.wm_eval,
        'agent_eval': args.agent_eval,
        'amp': args.amp,
        'compile': args.compile,
        'save': args.save,
        'debug': args.debug
    }

    # W&B setup
    if not config['debug']:
        wandb.init(
            project=args.project, 
            name=args.name,
            group=args.group,
            mode=args.mode, 
            notes=args.notes, 
            config=config
        )
        config = wandb.config
    else:
        config = SimpleNamespace(**config)

    # Device, autocast, compile
    device = torch.device(args.device)
    autocast = lambda: torch.autocast(device_type=device.type, enabled=config.amp)
    compile_ = lambda mod: torch.compile(mod, dynamic=True, disable=not config.compile)

    # Env, policy, agent, wm
    seed = (config.seed + 42) * 27
    rng = utils.seed_all(seed)
    
    # Create eye-sacchade game wrapper env
    env_selection = e.eye_env
    env = env_selection(config.game, **config.env)

    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space}\n")

    y_dim = config.wm['y_dim']
    game_action_space = env.get_wrapper_attr("game_action_space")
    eye_action_space = env.get_wrapper_attr("eye_action_space")
    print(f"Game Action Space: {game_action_space}")
    print(f"Eye Action Space: {eye_action_space}\n")

    a_dim = game_action_space.n
    e_dim = eye_action_space.n

    eye_cadence = config.eye_cadence

    center_gaze = config.env['init_eye_pos'] == 'center'

    eye_bounds_cfg = {
        'frame_shape': env.get_wrapper_attr('frame_size'),
        'patch_size': env.get_wrapper_attr('patch_size'),
        'mov_scale': env.get_wrapper_attr('mov_scale')
    }
    eye_pos_dim = 2 + 4 * config.wm['num_pos_freqs']
    policy = ModActorCriticPolicy(
        y_dim,
        a_dim,
        e_dim,
        config.policy['actor'],
        config.policy['critic'],
        compile_=compile_,
        eye_pos_dim=eye_pos_dim,
        device=device
    )
    agent = ModAgent(
        policy, 
        game_action_space, 
        eye_action_space, 
        eye_cadence,
        center_gaze,
        config.action_stack
    )
    wm = ModWorldModel(
        env.observation_space, 
        agent.stack_act_space, 
        agent.stack_eye_space,
        eye_cadence,
        **config.wm, 
        eye_bounds_cfg=eye_bounds_cfg,
        compile_=compile_, 
        device=device
    )

    # Trainer
    trainer = ModTrainer(
        env, 
        env_selection,
        config.game,
        wm,
        agent,
        seed,
        eye_cadence,
        center_gaze,
        **config.trainer,
        wm_eval=config.wm_eval,
        agent_eval=config.agent_eval,
        buffer_device=device,
        rng=rng,
        autocast=autocast,
        compile_=compile_
    )

    if config.debug:
        print("\n =============== DEBUG MODE ===============\n")
    print(f"\nStarting... (seed: {seed})\n")
    print(f"World Model # params: {utils.num_params(wm)}")
    print(f"Game Agent  # params: {utils.num_params(agent)}\n")

    # Train agent and WM
    while not trainer.is_finished():
        metrics = trainer.train()

        if len(metrics) > 0 and not config.debug:
            wandb.log(metrics, step=trainer.it)

        if trainer.it == 0:
            print("Training...\n")

    # Save models if we indicated so
    if config.save and not config.debug:
        torch.save(wm.state_dict(), Path(wandb.run.dir) / 'wm.pt')
        torch.save(agent.state_dict(), Path(wandb.run.dir) / 'agent.pt')
        torch.save(trainer.agent_trainer.policy_trainer.log_alpha_e.detach().cpu(), Path(wandb.run.dir) / 'log_alpha_e.pt')
        wandb.save('wm.pt')
        wandb.save('agent.pt')
        wandb.save('log_alpha_e.pt')
        if config.wm_eval == "decoder":
            torch.save(trainer.wm_trainer.decoder.state_dict(), Path(wandb.run.dir) / 'decoder.pt')
            wandb.save('decoder.pt')

    # Clean up
    trainer.close()
    wandb.finish()

if __name__ == "__main__":
    main()