#!/usr/bin/env bash
# Provision a VM for trace collection: codex + SWE-bench + deps. Idempotent.
# Usage: ./vm_setup.sh [--with-tasks]
#   --with-tasks  also clone swe-bench-tasks, needed only when building instance
#                 images locally (ARM). On x86_64 evaluation pulls prebuilt
#                 images from the registry, so this is skipped by default.
set -euo pipefail

WITH_TASKS=0
[[ "${1:-}" == "--with-tasks" ]] && WITH_TASKS=1

SUDO=""; [[ $EUID -ne 0 ]] && SUDO="sudo"
APT="$SUDO apt-get -o DPkg::Lock::Timeout=600 -y"

step() { printf '\n==> %s\n' "$1"; }

step "apt: force IPv4"
# GCP VMs are IPv4-only; apt resolves AAAA records and fails with
# "Network is unreachable" before ever trying IPv4.
echo 'Acquire::ForceIPv4 "true";' | $SUDO tee /etc/apt/apt.conf.d/99force-ipv4 >/dev/null

step "system packages"
$APT update
$APT install -y git jq curl ca-certificates gnupg python3-pip bubblewrap

step "docker"
if ! command -v docker >/dev/null; then
  $APT install -y docker.io
  $SUDO systemctl enable --now docker
fi
$SUDO groupadd -f docker
$SUDO usermod -aG docker "$USER"

step "uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

step "node 22 + codex"
if ! command -v node >/dev/null || [[ "$(node -v | sed 's/v\([0-9]*\).*/\1/')" -lt 22 ]]; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | $SUDO -E bash -
  $APT install -y nodejs
fi
command -v codex >/dev/null || $SUDO npm install -g @openai/codex

step "swe-bench"
if [[ ! -d "$HOME/SWE-bench" ]]; then
  git clone https://github.com/SWE-bench/SWE-bench.git "$HOME/SWE-bench"
fi
cd "$HOME/SWE-bench"
uv venv --allow-existing
uv pip install -e .

if [[ $WITH_TASKS -eq 1 ]]; then
  step "swe-bench-tasks (local image builds)"
  [[ -d ./swe-bench-tasks ]] || \
    git clone --depth 1 https://github.com/SWE-bench/swe-bench-tasks.git ./swe-bench-tasks
  uv run swebench dataset check ./swe-bench-tasks
fi

step "augur deps"
if [[ -d "$HOME/augur" ]]; then
  cd "$HOME/augur" && uv sync
else
  echo "skipped: ~/augur not found, clone it and run 'uv sync'"
fi

step "verify"
node -v
codex --version
uv --version
docker --version

cat <<'MSG'

Done. Two things to note:
  1. docker group membership needs a fresh login (or use sudo docker to verify)
  2. uv lives in ~/.local/bin; make sure new shells pick it up:
       echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
MSG
