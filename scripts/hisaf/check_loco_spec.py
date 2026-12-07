"""Export the frozen-locomotion spec from the simulator (joint order, default pose, PD gains, limits) and verify
loco_core.build_obs / action_to_target against hisaf.locomotion on random states. Run with isaaclab.sh -p."""
import argparse, json, os, sys
import sys

from hisaf.compat import strip_legacy_launcher_flags  # Isaac Lab 3.0: drop 2.x --headless/--enable_cameras flags

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="scripts/hisaf/loco_spec.json")
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); app = AppLauncher(args); sim_app = app.app
import gymnasium as gym, torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
import hisaf.tasks  # noqa: F401,E402
from hisaf.locomotion import Go2FlatObsBuilder, Go2OfficialJointPositionActionBridge  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loco_core  # noqa: E402
TASK = "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV8-Direct-v0"
cfg = parse_env_cfg(TASK, device=args.device, num_envs=2); cfg.force_scenario = 16
env = gym.make(TASK, cfg=cfg); raw = env.unwrapped; env.reset(); robot = raw.robot
names = list(robot.joint_names); dq0 = robot.data.default_joint_vel.torch[0].cpu().tolist()
act = list(robot.actuators.values())[0]
spec = {"joint_names": names, "default_joint_pos": robot.data.default_joint_pos.torch[0].cpu().tolist(), "default_joint_vel": dq0,
        "stiffness": act.stiffness[0].cpu().tolist(), "damping": act.damping[0].cpu().tolist(),
        "effort_limit": act.effort_limit[0].cpu().tolist(),
        "joint_pos_min": robot.data.soft_joint_pos_limits.torch[0, :, 0].cpu().tolist(), "joint_pos_max": robot.data.soft_joint_pos_limits.torch[0, :, 1].cpu().tolist(),
        "action_scale": float(raw.cfg.locomotion_action_scale), "obs_dim": 48, "policy": str(raw.cfg.locomotion_policy_path),
        "actuator_class": type(act).__name__}
json.dump(spec, open(args.out, "w"), indent=1); print("[SPEC]", json.dumps({k: (v if not isinstance(v, list) else [round(x, 3) if isinstance(x, float) else x for x in v]) for k, v in spec.items()}, ensure_ascii=False))
S = loco_core.LocoSpec(args.out); torch.manual_seed(0); ok = True
for t in range(20):
    cmd = torch.randn(raw.num_envs, 3, device=raw.device); last = torch.randn(raw.num_envs, 12, device=raw.device)
    ref = Go2FlatObsBuilder().build(robot, cmd, last)[0:1]
    q = robot.data.joint_pos.torch[0]; dq = robot.data.joint_vel.torch[0]; quat = robot.data.root_quat_w.torch[0]
    mine = loco_core.build_obs(S, robot.data.root_lin_vel_b.torch[0].cpu(), robot.data.root_ang_vel_b.torch[0].cpu(),
                               loco_core.projected_gravity_b(*quat.cpu().tolist()), cmd[0].cpu(), q.cpu(), dq.cpu(), last[0].cpu()).to(raw.device)
    err = (mine - ref).abs().max().item()
    a = torch.randn(2, 12, device=raw.device)
    tgt_ref = raw.locomotion_action_bridge.make_full_joint_position_target(a)[0]
    tgt_err = (loco_core.action_to_target(S, a[0].cpu()).to(raw.device) - tgt_ref).abs().max().item()
    ok = ok and err < 1e-4 and tgt_err < 1e-5
    if t < 3: print(f"[CHECK] step {t}: obs max|err|={err:.2e} target max|err|={tgt_err:.2e}")
    env.step(torch.zeros(raw.num_envs, 9, device=raw.device))
print("[CHECK] joint order iso->uni:", S.iso2uni, " gravity_b at rest:", loco_core.projected_gravity_b(*robot.data.root_quat_w.torch[0].cpu().tolist()).tolist())
print("[CHECK] RESULT:", "PASS" if ok else "FAIL"); env.close(); sim_app.close()
