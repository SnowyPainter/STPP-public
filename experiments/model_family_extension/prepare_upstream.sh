#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
target="$repo_root/external/hotpp-official"
commit="b1fcfbe36888e682dc69166a10fae432f53b0aef"

if [[ ! -d "$target/.git" ]]; then
  git clone https://github.com/ivan-chai/hotpp-benchmark.git "$target"
fi

git -C "$target" fetch origin "$commit"
git -C "$target" checkout --detach "$commit"

/opt/conda/bin/python -m pip install \
  'pytorch-lifestream>=0.6.0' 'hydra-core>=1.1.2' pymonad
