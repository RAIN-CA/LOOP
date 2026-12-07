# Oracle 目标直检 (无shebang, bash 调用): 把观测尾巴目标图当作"预测"喂进探针,
# 与 warp 后观测未来逐k对比+渲染 -> 直接回答"目标到底动没动"
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
CKPT="outputs/paper_results/v6_full_seed42/checkpoints/agent_320000_final.pt"
[ -f "$CKPT" ] || { echo "[ABORT] ckpt缺失"; exit 1; }
OUT="outputs/v6_eval/oracle_check"
mkdir -p "$OUT"
( unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK HISAF_VELPROBE 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_MODEL_TYPE=v6_full HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned
  export HISAF_ROLLOUT_INTERVAL_STEPS=10
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
  export HISAF_YAW_CONTROL_MODE=goal_heading HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_EVAL_SCENARIO=16
  export HISAF_PROBE_ROLLOUT=1 HISAF_PROBE_STRIDE=10
  export HISAF_PROBE_EGO_DECOUPLE=1 HISAF_PROBE_EXPECT_OBS=17449 HISAF_PROBE_POSE_OFFSET=12326
  export HISAF_PROBE_APPLY_SIGMOID=0 HISAF_PROBE_PRED_FROM_TAIL=1
  export HISAF_PROBE_DUMP_DIR="$OUT/dump_scn16" HISAF_PROBE_DUMP_N=16
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
  "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracle-Direct-v0" --num_envs 256 --checkpoint "$CKPT" --steps 500 --action_hold 1 --seed 42 --target_episodes 400 --output_json "$OUT/tailcheck_scn16.json" env.force_scenario=16 env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
) > "$OUT/scn16.log" 2>&1 || echo "[WARN] eval failed (see $OUT/scn16.log)"
echo "-- r(tail, Fw) rows (通过标准: 显著高于r_CF且k越大差越大):"
cat "$OUT/tailcheck_scn16_probe.json" 2>/dev/null || tail -8 "$OUT/scn16.log"
"${HISAF_PY}" scripts/hisaf/render_rollout_viz_v5.py "$OUT/dump_scn16"
"${HISAF_PY}" - << 'PY'
import glob
import numpy as np
fs = sorted(glob.glob("outputs/v6_eval/oracle_check/dump_scn16/sample_*.npz"))[:6]
print("\n== 尾巴数值sanity ==")
for f in fs:
    d = np.load(f)
    P = d["P"]
    lo, hi = float(P.min()), float(P.max())
    drift = []
    for k in range(P.shape[0]):
        idx = int(P[k].argmax())
        drift.append((round((idx % 32) * 4 / 31 - 2, 2), round((idx // 32) * 4 / 31 - 2, 2)))
    print(f"{f.split('/')[-1]}: range=[{lo:.3f},{hi:.3f}] argmax漂移(x,y)@k1..5={drift}")
print("判读: range应在[0,1](出现米级数值=尾巴切片错位); 漂移应沿速度方向单调移动(全一样=目标静止)")
PY
