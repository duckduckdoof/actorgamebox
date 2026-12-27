# Quick script for retrieving wandb run info
import argparse
import json
import math

import pandas as pd

import wandb


def _get(row, key, default=None):
    val = row.get(key, default)
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return float(val)


def check_run_health(row, step=None, num_game_actions=18):
    """Evaluate active-gaze W&B metrics at a given step and return diagnostic flags."""
    step = int(step if step is not None else _get(row, "_step", 0))
    flags = []

    eval_rew = _get(row, "eval/episode_reward")
    buf_rew = _get(row, "stats/buffer_total_reward")

    move_rate = _get(row, "agent/eye_move_rate", 0.0)
    valid_acts = _get(row, "agent/eye_valid_actions")
    alpha_e = _get(row, "agent/alpha_e")
    eye_ent_loss = _get(row, "agent/eye_entropy_loss")
    target_e_ent = _get(row, "agent/target_e_entropy")

    g_ent_loss = _get(row, "agent/game_entropy_loss")
    if g_ent_loss is None:
        g_ent_loss = _get(row, "agent/entropy_loss")

    v_extr = _get(row, "agent/extrinsic_values")
    v_intr = _get(row, "agent/intrinsic_values")
    sacc_pen = _get(row, "agent/sacc_penalty")
    imag_mid = _get(row, "agent/imag_rew_mid")

    trans_loss = _get(row, "wm/transition_loss")
    y_fix = _get(row, "wm/y_mse_fix")
    y_sacc = _get(row, "wm/y_mse_sacc")
    rew_mae = _get(row, "wm/reward_mae")
    r_center = _get(row, "wm/r_ctrl_center")
    r_border = _get(row, "wm/r_ctrl_border")

    is_active = move_rate is not None and move_rate > 0.0
    max_g_ent = math.log(num_game_actions)
    g_ent_pct = (-g_ent_loss / max_g_ent) if g_ent_loss is not None else None

    # 1. Border collapse (active gaze only)
    if is_active and valid_acts is not None and valid_acts < 7.5:
        extra = (
            f" (low transition_loss={trans_loss:.4f} is likely static-border artifact)"
            if trans_loss is not None and trans_loss < 0.018
            else ""
        )
        flags.append(("FAIL", f"Border collapse: eye_valid_actions={valid_acts:.2f} < 7.5{extra}"))

    # 2. Counterfactual control signal inversion
    if is_active and r_center is not None and r_border is not None and r_border > 0:
        ctrl_ratio = r_center / r_border
        if ctrl_ratio <= 1.0:
            flags.append(("FAIL", f"Control reward inverted: r_ctrl center/border={ctrl_ratio:.2f} <= 1.0"))
        elif ctrl_ratio < 1.25:
            flags.append(("WARN", f"Weak control contrast: r_ctrl center/border={ctrl_ratio:.2f} < 1.25"))

    # 3. Extrinsic reward hallucination / imagination exploitation
    if rew_mae is not None and rew_mae > 0.0035:
        hallucinating = (
            (v_extr is not None and v_extr > 2.0)
            and ((buf_rew is not None and buf_rew <= 0) or (eval_rew is not None and eval_rew <= 0))
        )
        level = "FAIL" if hallucinating else "WARN"
        mid_str = f", imag_rew_mid={imag_mid:.4f}" if imag_mid is not None else ""
        flags.append((level, f"Reward hallucination risk: reward_mae={rew_mae:.5f}, V_extr={v_extr}{mid_str}"))

    # 4. Saccade off-manifold latent drift
    if is_active and y_fix is not None and y_sacc is not None and y_fix > 0:
        y_ratio = y_sacc / y_fix
        if y_ratio > 1.5:
            flags.append(("FAIL", f"Saccade latent drift: y_mse_sacc/fix={y_ratio:.2f}x > 1.5x"))
        elif y_ratio > 1.25:
            flags.append(("WARN", f"Elevated saccade error: y_mse_sacc/fix={y_ratio:.2f}x"))

    # 5. Dual eye-entropy controller saturation
    if is_active and alpha_e is not None and eye_ent_loss is not None and target_e_ent is not None:
        eye_ent = -eye_ent_loss
        if alpha_e >= 0.19 and eye_ent < 0.5 * target_e_ent:
            flags.append(("WARN", f"alpha_e saturated ({alpha_e:.3f}) while eye_ent={eye_ent:.2f} << target={target_e_ent:.2f}"))

    # 6. Post-annealing saccade rate and policy checks (>= 45k steps)
    if is_active and step >= 45000:
        if move_rate > 0.55:
            flags.append(("FAIL", f"Hyperactive saccading: eye_move_rate={100*move_rate:.1f}% > 55%"))
        elif move_rate < 0.05:
            flags.append(("WARN", f"Frozen gaze: eye_move_rate={100*move_rate:.1f}% < 5%"))

        if v_intr is not None and sacc_pen is not None and v_intr > 3.0 and move_rate > 0.50:
            flags.append(("WARN", f"V_intr ({v_intr:.2f}) outweighs sacc_penalty ({sacc_pen:.3f})"))

    # 7. Buffer starvation and game policy stagnation (>= 50k steps)
    if step >= 50000:
        if buf_rew is not None and buf_rew <= 0:
            flags.append(("FAIL", f"Buffer starvation: buffer_total_reward={buf_rew:.0f} <= 0"))
        if g_ent_pct is not None and g_ent_pct > 0.80:
            flags.append(("WARN", f"Game policy near-random: entropy={100*g_ent_pct:.1f}% of ln({num_game_actions})"))
        if eval_rew is not None and eval_rew <= 0:
            flags.append(("WARN", f"Non-positive eval return at {step}: {eval_rew:.2f}"))

    if not flags:
        flags.append(("OK", f"All checks healthy at step {step}"))

    return flags


def print_health_report(run_name, row, step=None):
    print(f"=== Health Check: {run_name} (step {step or int(_get(row, '_step', 0))}) ===")
    for level, msg in check_run_health(row, step=step):
        print(f"  [{level:4s}] {msg}")


def main():
    parser = argparse.ArgumentParser(description="Download WandB run data.")
    parser.add_argument(
        "run_path",
        help="WandB run path in the format '<entity>/<project>/<run_id>'.",
    )
    parser.add_argument(
        "run_name",
        help="WandB run name (user described).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Save history only at this specific iteration/step.",
    )
    parser.add_argument(
        "--step-key",
        default="_step",
        help="Logged metric name for the iteration axis (default: '_step').",
    )
    args = parser.parse_args()

    api = wandb.Api()
    run = api.run(args.run_path)

    config = dict(run.config)
    summary = dict(run.summary._json_dict)

    if args.step is not None and args.step_key == "_step":
        # Fetch only the target step from the server
        rows = run.scan_history(min_step=args.step, max_step=args.step + 1)
        history = [r for r in rows if r.get("_step") == args.step]
    elif args.step is not None:
        rows = run.scan_history()
        history = [r for r in rows if r.get(args.step_key) == args.step]
    else:
        history = list(run.scan_history())

    # Print stat health
    # for row in history:
    #     print_health_report(run.name, row)

    history_df = pd.DataFrame(history)
    rname = args.run_name
    suffix = f"_step{args.step}" if args.step is not None else ""
    csv_path = f"tmp/fig3/{rname}_{run.id}_history{suffix}.csv"

    with open(f"tmp/fig3/{rname}_{run.id}_config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(f"tmp/fig3/{rname}_{run.id}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    history_df.to_csv(csv_path, index=False)

    if history_df.empty and args.step is not None:
        print(
            f"No rows found where {args.step_key} == {args.step} "
            f"for run '{rname}: {run.name}'."
        )
    else:
        print(
            f"Saved {len(history_df)} rows and {len(history_df.columns)} columns "
            f"to {csv_path} for run {rname}: '{run.name}'."
        )

if __name__ == "__main__":
    main()