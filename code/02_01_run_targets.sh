#!/usr/bin/env bash
#
# 02_01_run_targets.sh
# C3-EXO 여러 대상을 02_01 전처리+플레이트솔빙 파이프라인으로 '한 번에' 실행한다.
# (파이프라인의 --target 는 여러 번 지정 가능하도록 수정됨: --target A --target B ...)
#
# 사용:
#   ./02_01_run_targets.sh                     # 아래 TARGETS 전체 실행
#   ./02_01_run_targets.sh --dry-run true      # 파이프라인 옵션을 그대로 덧붙여 전달(먼저 확인 권장)
#   ./02_01_run_targets.sh --steps qc          # 특정 단계만
#   PYTHON=/path/to/conda/python ./02_01_run_targets.sh   # 인터프리터 지정
#
# 처리에서 빼려면 해당 대상 줄 앞에 '#' 를 붙여 주석 처리하면 된다.

set -euo pipefail

# 스크립트 위치 기준으로 파이프라인 경로를 잡아 어디서 실행해도 동작하게 한다.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE="$SCRIPT_DIR/02_01_preprocess_and_solve_pipeline.py"
PYTHON="${PYTHON:-python}"

# 기본 옵션(사용자 요청과 동일: 워커 8, cal 최대 60일). 필요 시 여기서 조정.
BASE_OPTS=(--workers 8 --cal-max-days 60)

# 처리할 대상 목록
TARGETS=(
  WASP-38b
  WASP-48b
  WASP-52b
  WASP-65b
  WASP-66b
  WASP-68b
  WASP-92b
  WASP-93b
  XO-1b
  XO-2Nb
  XO-3b
  XO-4b
  XO-5b
  XO-6b
)

# TARGETS 를 "--target A --target B ..." 로 전개
target_args=()
for t in "${TARGETS[@]}"; do
  target_args+=(--target "$t")
done

echo ">>> 파이프라인: $PIPELINE"
echo ">>> ${#TARGETS[@]}개 대상: ${TARGETS[*]}"
echo ">>> 옵션: ${BASE_OPTS[*]} $*"
echo

# 한 번의 파이썬 호출로 전체 대상 처리. 뒤에 붙인 인자("$@")가 BASE_OPTS 를 덮어쓸 수 있다.
exec "$PYTHON" "$PIPELINE" "${BASE_OPTS[@]}" "${target_args[@]}" "$@"
