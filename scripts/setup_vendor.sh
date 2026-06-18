#!/usr/bin/env bash
# Clone the upstream repos we reuse into vendor/ (shallow). Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor && cd vendor

clone() {  # clone <url> <dir>
  if [ -d "$2" ]; then echo "skip $2 (exists)"; else git clone --depth 1 "$1" "$2"; fi
}

clone https://github.com/thuml/Time-Series-Library.git        Time-Series-Library
clone https://github.com/if-loops/selective-synaptic-dampening.git selective-synaptic-dampening
clone https://github.com/xuwkk/task_aware_machine_unlearning.git   task_aware_machine_unlearning

echo "vendor ready:"; du -sh */
