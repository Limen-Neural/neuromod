#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

reference_files=(
  tests/reference/{corinth_gif_parity,neuromod_0_7_checkpoint}.NOTICE.md
  tests/reference/{hh_reference,corinth_gif_parity,neuromod_0_7_checkpoint,neuromod_0_7_replay_oracle}.json
)

package_files=$(cargo package --list --locked --all-features --allow-dirty | tr '\\' '/')
while IFS= read -r file; do
  case "$file" in
    Cargo.toml|Cargo.toml.orig|Cargo.lock|.cargo_vcs_info.json) ;;
    LICENSE-MIT|LICENSE-APACHE-2.0|README.md|CHANGELOG.md) ;;
    src/*.rs) ;;
    tests/reference/*/*|examples/*/*|benches/*/*) echo "Nested package file: $file" >&2; exit 1 ;;
    tests/reference/*)
      if ! printf '%s\n' "${reference_files[@]}" | grep -Fx "$file" >/dev/null; then
        echo "Unexpected reference file: $file" >&2
        exit 1
      fi
      ;;
    tests/*/*) echo "Unexpected test file: $file" >&2; exit 1 ;;
    examples/*.rs|benches/*.rs|tests/*.rs) ;;
    *) echo "Unexpected package file: $file" >&2; exit 1 ;;
  esac
done <<<"$package_files"

for required in LICENSE-MIT LICENSE-APACHE-2.0 README.md CHANGELOG.md \
  "${reference_files[@]}" \
  examples/*.rs benches/*.rs tests/*.rs; do
  if ! grep -Fxq "$required" <<<"$package_files"; then
    echo "Missing package file: $required" >&2
    exit 1
  fi
done
