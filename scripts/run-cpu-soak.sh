#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

limit=$1
report_dir=$2
mkdir -p -- "$report_dir"
report=$report_dir/report.txt
log=$report_dir/soak.log
command=(cargo test --locked --release --test soak soak_engine_million_steps -- --ignored --nocapture)
{
  printf 'commit=%s\n' "$(git rev-parse HEAD)"
  printf 'command=%s\n' "${command[*]}"
  printf 'fixture=tests/soak.rs::soak_engine_million_steps\nseed=0x5A17_1338\nsteps=1000000\n'
  printf 'command_timeout=%s\n' "$limit"
} | tee "$report"

rustc -vV | tee -a "$report"
host=$(awk '/^host: / {print $2}' "$report")
host=${host//-/_}
# Cargo applies the runner only to the test executable, not the compiler.
runner="CARGO_TARGET_${host^^}_RUNNER=/usr/bin/time --quiet --format=soak_peak_rss_kib=%M"
started=$SECONDS
statuses=(0 0)
timeout --verbose --kill-after=5s "$limit" env "$runner" "${command[@]}" 2>&1 \
  | tee "$log" || statuses=("${PIPESTATUS[@]}")
elapsed=$((SECONDS - started))
status=${statuses[0]}
peak=$(awk -F= '/^soak_peak_rss_kib=[1-9][0-9]*$/ {print $2}' "$log")

outcome=passed
result=$status
if (( status == 124 )); then
  outcome=timeout
elif (( status != 0 )); then
  outcome=failed
elif (( statuses[1] != 0 )) || [[ ! $peak =~ ^[1-9][0-9]*$ ]] \
  || [[ $(grep -c '^test result:' "$log" || true) != 1 ]] \
  || ! grep -Eq '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$log" \
  || ! grep -Fxq 'test soak_engine_million_steps ... ok' "$log"; then
  outcome=invalid_report
  result=1
fi

printf 'elapsed_seconds=%s\ncommand_exit_status=%s\nsoak_peak_rss_kib=%s\noutcome=%s\n' \
  "$elapsed" "$status" "${peak:-unavailable}" "$outcome" | tee -a "$report"
exit "$result"
