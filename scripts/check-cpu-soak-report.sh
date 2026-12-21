#!/usr/bin/env bash
set -euo pipefail

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/bin"
cat > "$scratch/bin/cargo" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
host=$(rustc -vV | awk '/^host: / {print $2}')
host=${host//-/_}
runner_var=CARGO_TARGET_${host^^}_RUNNER
read -r -a runner <<< "${!runner_var}"
exec "${runner[@]}" bash -c '
  case "$SOAK_SCENARIO" in
    pass)
      echo "test soak_engine_million_steps ... ok"
      echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out"
      ;;
    zero|multiple)
      echo "test soak_engine_million_steps ... ok"
      count=0
      if [[ $SOAK_SCENARIO == multiple ]]; then count=2; fi
      echo "test result: ok. $count passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"
      ;;
    fail) echo "test soak_engine_million_steps ... FAILED"; exit 101 ;;
    timeout) echo "test started"; exec sleep 30 ;;
  esac
'
EOF
chmod +x "$scratch/bin/cargo"

check() {
  local scenario=$1 limit=$2 expected=$3 outcome=$4 command_status=$5 status=0
  local dir=$scratch/$scenario
  PATH="$scratch/bin:$PATH" SOAK_SCENARIO=$scenario \
    bash scripts/run-cpu-soak.sh "$limit" "$dir" > "$scratch/$scenario.out" 2>&1 || status=$?
  if [[ $status != "$expected" ]] \
    || ! grep -Fxq "outcome=$outcome" "$dir/report.txt" \
    || ! grep -Fxq "command_exit_status=$command_status" "$dir/report.txt"; then
    cat "$scratch/$scenario.out" >&2
    echo "unexpected $scenario result: exit $status, expected $expected ($outcome)" >&2
    exit 1
  fi
}

check pass 10s 0 passed 0
grep -Eq '^soak_peak_rss_kib=[1-9][0-9]*$' "$scratch/pass/report.txt"
check zero 10s 1 invalid_report 0
check multiple 10s 1 invalid_report 0
check fail 10s 101 failed 101
grep -Fq 'soak_engine_million_steps ... FAILED' "$scratch/fail/soak.log"
check timeout 1s 124 timeout 124
grep -Fxq 'test started' "$scratch/timeout/soak.log"
echo 'CPU soak reporting: pass, zero/multiple matches, failure, and timeout verified'
