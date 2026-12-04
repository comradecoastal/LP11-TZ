#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: apply_code_work_v2.sh [--check] CODE_ROOT

Verify the recorded Test1116 starting state, install the reviewed overlay into
one target checkout, run the regression suite, and restore targets if the run
fails. --check performs the same staging and tests without writing CODE_ROOT.
TARGET_STATE=current accepts only the exact staged state used for the final
review; the default "initial" accepts only the recorded starting state.
EOF
}

mode=apply
if [[ ${1:-} == --check ]]; then
  mode=check
  shift
fi
if [[ $# -ne 1 ]]; then
  usage >&2
  exit 2
fi

source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
code_root=$(cd "$1" && pwd)
expected_commit=${EXPECTED_COMMIT:-47a191962fb29d333fd0d95a3771c26069086614}
target_state=${TARGET_STATE:-initial}
python="$code_root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  python=$(command -v python3 || true)
fi
if [[ -z "$python" ]]; then
  echo "error: no Python interpreter found; expected CODE_ROOT/.venv/bin/python" >&2
  exit 1
fi

if [[ ! -d "$code_root/.git" ]]; then
  echo "error: CODE_ROOT is not a git checkout: $code_root" >&2
  exit 1
fi
base_commit=$(git -C "$code_root" rev-parse --verify "$expected_commit^{commit}" 2>/dev/null || true)
current_commit=$(git -C "$code_root" rev-parse HEAD)
if [[ -z "$base_commit" || "$current_commit" != "$base_commit" ]]; then
  echo "error: expected HEAD $base_commit, found $current_commit" >&2
  exit 1
fi

targets=(
  README.md
  examples/step_index_mm.csv
  fiber_modes/__init__.py
  fiber_modes/analysis.py
  fiber_modes/cli.py
  fiber_modes/io.py
  fiber_modes/models.py
  fiber_modes/plotting.py
  fiber_modes/profiles.py
  fiber_modes/solver.py
  scripts/analyze_lp11_sweep.py
  scripts/apply_code_work_v2.sh
  scripts/find_two_mode_point.py
  tests/test_fiber_modes.py
)

for path in "${targets[@]}"; do
  if [[ ! -f "$source_root/$path" ]]; then
    echo "error: overlay file is missing: $source_root/$path" >&2
    exit 1
  fi
done

check_hash() {
  local path=$1
  local expected=$2
  local actual
  actual=$(sha256sum "$code_root/$path" | cut -d' ' -f1)
  if [[ "$actual" != "$expected" ]]; then
    echo "error: target differs from the recorded starting state: $path" >&2
    echo "  expected $expected" >&2
    echo "  found    $actual" >&2
    exit 1
  fi
}

case "$target_state" in
  initial)
    check_hash README.md 57908f6499fd6af05492bdd4dfe50a053abfde42c7d1ed74f6b746daedff6810
    check_hash fiber_modes/__init__.py 6ccbe601deb4862865511abf35e8e71e6c6df4ec397a4fe1bed1fd460c87cc5b
    check_hash fiber_modes/analysis.py 13d3650acf9e2ff48d735c4de611ddf2ba700dcf403fdf7570f1230faf113fa3
    check_hash fiber_modes/cli.py 36a793e6c525ea74d97f9d0fcac339481cb8ee2ed50b837f6b713a1805d3cfa9
    check_hash fiber_modes/io.py 3e5fba1e3b7c7f6681c4a49064cfd041136b499be4984c3facf851f695384cc6
    check_hash fiber_modes/models.py cd0e31268dbb42cd72f4df0bc54f1fbdf1b3007ff66748b14347091298171e00
    check_hash fiber_modes/plotting.py ad5e6225167db6d56f61205e11ebe99c8564d935391d726e799297e7f481be46
    check_hash fiber_modes/solver.py 66d449d8a9bde5bc2ecaca6536167063f1d0bd2be408e420606aff7b80656018
    check_hash tests/test_fiber_modes.py 49778fbb491bffe65f8fb919230074913f18638203a09584af2cea8931f012ca
    if [[ -e "$code_root/examples/step_index_mm.csv" ]]; then
      check_hash examples/step_index_mm.csv ee4a54670f92d6c2faf1044736bbdfe4bdd5bce84fc373d8a0d917ad4586608a
    fi
    if [[ -e "$code_root/fiber_modes/profiles.py" ]]; then
      check_hash fiber_modes/profiles.py 2d83522a83f9f8bd2506aab62c5ffe86fec2474d78456139e704d214529b0509
    fi
    if [[ -e "$code_root/scripts/analyze_lp11_sweep.py" ]]; then
      check_hash scripts/analyze_lp11_sweep.py ae64eff2c34e658ba2ffc5c695fb0a14806e36e0f7e8f9cc286401e6c424d359
    fi
    for path in scripts/find_two_mode_point.py scripts/apply_code_work_v2.sh; do
      if [[ -e "$code_root/$path" ]]; then
        echo "error: target must be absent before first application: $path" >&2
        exit 1
      fi
    done
    ;;
  current)
    for path in "${targets[@]}"; do
      expected=$(sha256sum "$source_root/$path" | cut -d' ' -f1)
      actual=$(sha256sum "$code_root/$path" | cut -d' ' -f1)
      if [[ "$actual" != "$expected" ]]; then
        echo "current target will be replaced after verification: $path" >&2
      fi
    done
    ;;
  *)
    echo "error: TARGET_STATE must be initial or current, found $target_state" >&2
    exit 2
    ;;
esac

stage=$(mktemp -d "${TMPDIR:-/tmp}/test1116-overlay-stage.XXXXXX")
backup=""
cleanup() {
  rm -rf "$stage"
}
trap cleanup EXIT

git -C "$code_root" archive --format=tar "$base_commit" | tar -xf - -C "$stage"
if [[ $mode == check ]]; then
  mkdir -p "$stage/.venv/bin"
  ln -s "$python" "$stage/.venv/bin/python"
fi
for path in "${targets[@]}"; do
  install -D -m 0644 "$source_root/$path" "$stage/$path"
done
chmod 0755 "$stage/scripts/analyze_lp11_sweep.py" "$stage/scripts/find_two_mode_point.py" "$stage/scripts/apply_code_work_v2.sh"

run_checks() {
  local root=$1
  (
  cd "$root"
  env -u LD_LIBRARY_PATH -u LD_LIBRARY_PATH_ORIG \
    MPLCONFIGDIR="$(mktemp -d "${TMPDIR:-/tmp}/fiber-modes-mpl.XXXXXX")" \
    PYTHONPATH="$root" \
    "$python" -m unittest discover -s tests -v
  )
}

verify_installed_hashes() {
  local root=$1
  local path expected actual
  for path in "${targets[@]}"; do
    expected=$(sha256sum "$source_root/$path" | cut -d' ' -f1)
    actual=$(sha256sum "$root/$path" | cut -d' ' -f1)
    if [[ "$actual" != "$expected" ]]; then
      echo "error: installed file does not match reviewed overlay: $path" >&2
      return 1
    fi
  done
}

run_protocol_contract() {
  local root=$1
  local protocol_root
  protocol_root=$(mktemp -d "${TMPDIR:-/tmp}/test1116-protocol.XXXXXX")
  (
    cd "$root"
    env -u LD_LIBRARY_PATH -u LD_LIBRARY_PATH_ORIG \
      MPLCONFIGDIR="$(mktemp -d "${TMPDIR:-/tmp}/fiber-modes-mpl-protocol.XXXXXX")" \
      PYTHONPATH="$root" \
      "$python" scripts/find_two_mode_point.py --output "$protocol_root/search" \
        --field-points 40 --scan-points 16 --samples-per-feature 8 \
        --min-samples 64 --max-samples 128
  )
  (
    cd "$root"
    env -u LD_LIBRARY_PATH -u LD_LIBRARY_PATH_ORIG \
      MPLCONFIGDIR="$(mktemp -d "${TMPDIR:-/tmp}/fiber-modes-mpl-protocol.XXXXXX")" \
      PYTHONPATH="$root" \
      "$python" scripts/analyze_lp11_sweep.py --profiles-only --output "$protocol_root/profiles"
  )
  rm -rf "$protocol_root"
}

if [[ $mode == check ]]; then
  run_checks "$stage"
  run_protocol_contract "$stage"
  echo "check passed: $source_root -> $code_root"
  exit 0
fi

backup=$(mktemp -d "$code_root/.code-update-backup.XXXXXX")
restore() {
  for path in "${targets[@]}"; do
    if [[ -e "$backup/files/$path" ]]; then
      install -D -m 0644 "$backup/files/$path" "$code_root/$path"
    else
      rm -f "$code_root/$path"
    fi
  done
}
fail() {
  echo "error: installation failed; restoring target files from $backup" >&2
  restore
  exit 1
}
trap 'fail' ERR

if [[ $target_state == initial ]]; then
  for path in "${targets[@]}"; do
    if [[ -e "$code_root/$path" ]]; then
      install -D -m 0644 "$code_root/$path" "$backup/files/$path"
    fi
  done
  for path in "${targets[@]}"; do
    install -D -m 0644 "$stage/$path" "$code_root/$path"
  done
else
  # The current state already matches the packaged overlay; still create a
  # complete snapshot so installation remains recoverable.
  for path in "${targets[@]}"; do
    install -D -m 0644 "$code_root/$path" "$backup/files/$path"
  done
fi
chmod 0755 "$code_root/scripts/analyze_lp11_sweep.py" "$code_root/scripts/find_two_mode_point.py" "$code_root/scripts/apply_code_work_v2.sh"

run_checks "$code_root"
verify_installed_hashes "$code_root"
run_protocol_contract "$code_root"
trap cleanup EXIT
echo "applied: $source_root -> $code_root"
echo "backup: $backup"
