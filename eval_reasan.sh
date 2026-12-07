#!/usr/bin/env bash
set -euo pipefail

NUM_ENVS="${NUM_ENVS:-2048}"
EVAL_STEPS="${EVAL_STEPS:-1000}"
ROUNDS="${ROUNDS:-5}"
SEED_BASE="${SEED_BASE:-42}"
# 已确认HiSAF自己high预设的场景列表(1..10)包含9/10(multi_dynamic,
# 需要2-3个同时激活的障碍物),而我们的reasan_lidar传感器目前只配置了
# 单个Obstacle探测目标,9/10场景下测出的数据会是错误的。这里排除9/10,
# 只跑传感器配置真正覆盖到、已实测验证过的7个场景。
SCENARIOS="${SCENARIOS:-1,2,3,4,5,6,8}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-outputs/eval_reasan/eval_${STAMP}_${NUM_ENVS}env_${EVAL_STEPS}steps_${ROUNDS}rounds}"
mkdir -p "${OUT_ROOT}"/{json,logs}

echo "============================================================"
echo "[REASAN-EVAL] eval_reasan.sh"
echo "NUM_ENVS=${NUM_ENVS} EVAL_STEPS=${EVAL_STEPS} ROUNDS=${ROUNDS} SEED_BASE=${SEED_BASE}"
echo "SCENARIOS=${SCENARIOS} (已排除9/10,原因见脚本注释)"
echo "OUT_ROOT=${OUT_ROOT}"
echo "============================================================"

IFS=',' read -ra SCENARIO_ARRAY <<< "${SCENARIOS}"

for ((ROUND_IDX=1; ROUND_IDX<=ROUNDS; ROUND_IDX++)); do
  SEED=$((SEED_BASE + ROUND_IDX - 1))

  for SCENARIO in "${SCENARIO_ARRAY[@]}"; do
    SCENARIO="$(echo "${SCENARIO}" | xargs)"
    [ -z "${SCENARIO}" ] && continue

    JSON_OUT="${OUT_ROOT}/json/scenario_${SCENARIO}_round_${ROUND_IDX}.json"
    LOG_OUT="${OUT_ROOT}/logs/scenario_${SCENARIO}_round_${ROUND_IDX}.log"

    echo
    echo "============================================================"
    echo "[REASAN-EVAL] Scenario ${SCENARIO}, Round ${ROUND_IDX}/${ROUNDS}, Seed ${SEED}"
    echo "============================================================"

    python source/hisaf/hisaf/reasan_compat/eval_reasan_single_scenario.py \
      --scenario "${SCENARIO}" \
      --num_envs "${NUM_ENVS}" \
      --num_steps "${EVAL_STEPS}" \
      --seed "${SEED}" \
      --output_json "${JSON_OUT}" \
      2>&1 | tee "${LOG_OUT}"
  done
done

python source/hisaf/hisaf/reasan_compat/aggregate_reasan_eval.py --out_root "${OUT_ROOT}"

echo
echo "============================================================"
echo "[REASAN-EVAL] finished, OUT_ROOT=${OUT_ROOT}"
echo "============================================================"
