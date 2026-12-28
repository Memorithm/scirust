#!/usr/bin/env bash
# Read-only, CPU-only regression checks for the Thor GPU occupation policy.
# Never starts CUDA, touches GPU devices, or modifies a running service.
set -euo pipefail
cd "$(dirname "$0")/.."
guard="scripts/native_arm64_gpu_occupant.sh"
bash -n "$guard"

cases=0
assert_code() {
  local expected="$1" label="$2"
  shift 2
  local actual
  if bash "$guard" "$@" >/dev/null 2>&1; then
    actual=0
  else
    actual=$?
  fi
  if [[ "$actual" -ne "$expected" ]]; then
    echo "::error::GPU_OCCUPANT_POLICY_FAIL label=$label expected=$expected got=$actual" >&2
    exit 1
  fi
  cases=$((cases + 1))
}

# All previously recognised services remain deferred, not admitted.
assert_code 0 scirust-pretrain root 1 \
  "0::/user.slice/user-0.slice/session-31.scope" \
  "/root/scirust/target/release/examples/cuda_pretrain" \
  "/root/scirust/target/release/examples/cuda_pretrain --epochs 1"
assert_code 0 viggle-managed remoteops 1 \
  "0::/system.slice/memorithm-viggle-lan.service" \
  "/srv/models/qwen-image-2.1-viggle-turbo/python" \
  "python /srv/models/qwen-image-2.1-viggle-turbo/lan-server.py"
assert_code 0 clm-managed memorithm-clm 19 \
  "0::/system.slice/memorithm-clm.service" "clm-serve" \
  "/srv/models/clm-v0.1-8b/target/clm-serve"
assert_code 0 clm-encoder memorithm-clm 27 \
  "0::/system.slice/memorithm-clm-encoder.service" \
  "VLLM::EngineCore" "VLLM::EngineCore --worker"

# Exact service identities observed on Thor in GitHub job 135149502283.
checkup_cmd="/srv/models/checkupauto-character/venv/bin/python /srv/models/checkupauto-character/app/worker.py"
ollama_cmd="/usr/local/lib/ollama/llama-server --model /usr/share/ollama/.ollama/models/blobs/sha256-abcdef01234 --port 45875 --host 127.0.0.1 --offline"
assert_code 0 checkup-character remoteops 1 \
  "0::/system.slice/checkupauto-character.service" \
  "/srv/models/checkupauto-character/venv/bin/python" "$checkup_cmd"
assert_code 0 ollama-managed ollama 1973 \
  "0::/system.slice/ollama.service" \
  "/usr/local/lib/ollama/llama-server" "$ollama_cmd"

# Name-only matches, wrong cgroups, wrong users, altered binaries,
# nonlocal endpoints and unknown GPU workloads must not be whitelisted.
assert_code 1 checkup-wrong-user root 1 \
  "0::/system.slice/checkupauto-character.service" \
  "/srv/models/checkupauto-character/venv/bin/python" "$checkup_cmd"
assert_code 1 checkup-wrong-parent remoteops 2 \
  "0::/system.slice/checkupauto-character.service" \
  "/srv/models/checkupauto-character/venv/bin/python" "$checkup_cmd"
assert_code 1 checkup-wrong-unit remoteops 1 \
  "0::/system.slice/checkupauto-character-copy.service" \
  "/srv/models/checkupauto-character/venv/bin/python" "$checkup_cmd"
assert_code 1 checkup-wrong-binary remoteops 1 \
  "0::/system.slice/checkupauto-character.service" \
  "/tmp/python" "$checkup_cmd"
assert_code 1 ollama-wrong-user root 1973 \
  "0::/system.slice/ollama.service" \
  "/usr/local/lib/ollama/llama-server" "$ollama_cmd"
assert_code 1 ollama-wrong-unit ollama 1973 \
  "0::/system.slice/custom.service" \
  "/usr/local/lib/ollama/llama-server" "$ollama_cmd"
assert_code 1 ollama-nonlocal ollama 1973 \
  "0::/system.slice/ollama.service" \
  "/usr/local/lib/ollama/llama-server" \
  "/usr/local/lib/ollama/llama-server --model /usr/share/ollama/.ollama/models/blobs/sha256-abcdef01234 --host 0.0.0.0 --offline"
assert_code 1 unknown-workload unknown 1 \
  "0::/system.slice/unknown.service" \
  "/tmp/cuda-burn" "/tmp/cuda-burn"
assert_code 2 malformed-identity remoteops 1 "" "/tmp/proc" "/tmp/proc"
assert_code 2 missing-fields remoteops 1


# Exact observed RemoteOps GPU services (synthetic identities, no GPU access).
sentinel_exe="/opt/remoteops/sentinel-llamacpp/bin/llama-server"
sentinel_unit="0::/system.slice/sentinel-catalog.service"
sentinel_cmd="/opt/remoteops/sentinel-llamacpp/bin/llama-server --model /srv/models/sentinel-catalog/516b1c49028157a82df4f828f2d078ef92840501643b6c84c5b4f0680a6dd54b.gguf --alias sentinel-catalog --host 127.0.0.1 --port 39878 --ctx-size 4096 --n-gpu-layers all --device CUDA0 --threads 8"
assert_code 0 sentinel-managed cybercheck 1 "$sentinel_unit" "$sentinel_exe" "$sentinel_cmd"
assert_code 0 sentinel-proc-trailing-space cybercheck 1 "$sentinel_unit" "$sentinel_exe" "$sentinel_cmd "
assert_code 1 sentinel-wrong-user root 1 "$sentinel_unit" "$sentinel_exe" "$sentinel_cmd"
assert_code 1 sentinel-wrong-parent cybercheck 2 "$sentinel_unit" "$sentinel_exe" "$sentinel_cmd"
assert_code 1 sentinel-wrong-unit cybercheck 1 "0::/system.slice/sentinel-catalog-copy.service" "$sentinel_exe" "$sentinel_cmd"
assert_code 1 sentinel-wrong-binary cybercheck 1 "$sentinel_unit" "/tmp/llama-server" "$sentinel_cmd"
assert_code 1 sentinel-wrong-host cybercheck 1 "$sentinel_unit" "$sentinel_exe" "${sentinel_cmd/127.0.0.1/0.0.0.0}"
assert_code 1 sentinel-wrong-port cybercheck 1 "$sentinel_unit" "$sentinel_exe" "${sentinel_cmd/39878/12345}"
assert_code 1 sentinel-wrong-model cybercheck 1 "$sentinel_unit" "$sentinel_exe" "${sentinel_cmd/.gguf/.other.gguf}"
assert_code 1 sentinel-extra-option cybercheck 1 "$sentinel_unit" "$sentinel_exe" "$sentinel_cmd --host 0.0.0.0"
assert_code 1 sentinel-wrong-command cybercheck 1 "$sentinel_unit" "$sentinel_exe" "/tmp/llama-server $sentinel_cmd"

qwen_exe="/home/remoteops/.local/share/remoteops/qwen4-hermes/build-cuda/bin/llama-server"
qwen_unit="0::/system.slice/remoteops-qwen4-hermes.service"
qwen_cmd="/home/remoteops/.local/share/remoteops/qwen4-hermes/build-cuda/bin/llama-server --model /home/remoteops/.local/share/remoteops/qwen4-hermes/Qwen4-35B-A3B-abliterated-Mix-33G.gguf --alias qwen4-35b-a3b:mix-33g --host 127.0.0.1 --port 11443 --ctx-size 524288 --parallel 1 --device CUDA0 --n-gpu-layers all --fit off --jinja --load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU --flash-attn on --reasoning auto --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --no-webui --metrics"
assert_code 0 qwen-managed remoteops 1 "$qwen_unit" "$qwen_exe" "$qwen_cmd"
assert_code 0 qwen-proc-trailing-space remoteops 1 "$qwen_unit" "$qwen_exe" "$qwen_cmd "
assert_code 1 qwen-wrong-user root 1 "$qwen_unit" "$qwen_exe" "$qwen_cmd"
assert_code 1 qwen-wrong-parent remoteops 2 "$qwen_unit" "$qwen_exe" "$qwen_cmd"
assert_code 1 qwen-wrong-unit remoteops 1 "0::/system.slice/remoteops-qwen4-hermes-copy.service" "$qwen_exe" "$qwen_cmd"
assert_code 1 qwen-wrong-binary remoteops 1 "$qwen_unit" "/tmp/llama-server" "$qwen_cmd"
assert_code 1 qwen-wrong-host remoteops 1 "$qwen_unit" "$qwen_exe" "${qwen_cmd/127.0.0.1/0.0.0.0}"
assert_code 1 qwen-wrong-port remoteops 1 "$qwen_unit" "$qwen_exe" "${qwen_cmd/11443/12345}"
assert_code 1 qwen-wrong-model remoteops 1 "$qwen_unit" "$qwen_exe" "${qwen_cmd/.gguf/.other.gguf}"
assert_code 1 qwen-extra-option remoteops 1 "$qwen_unit" "$qwen_exe" "$qwen_cmd --host 0.0.0.0"
assert_code 1 qwen-wrong-command remoteops 1 "$qwen_unit" "$qwen_exe" "/tmp/llama-server $qwen_cmd"

echo "NATIVE_ARM64_GPU_OCCUPANT_POLICY_PASS cases=$cases (no hardware touched)"

# Use two temporary regular files. No device is opened by this test.
source scripts/native_arm64_gpu_lock.sh
lock_dir="$(mktemp -d)"
trap 'rm -rf "$lock_dir"' EXIT
legacy="$lock_dir/legacy"
device="$lock_dir/device"
touch "$legacy" "$device"
if SCIRUST_THOR_GPU_LOCK="$device" lock_native_gpu 2>/dev/null; then
  echo "A regular file must not qualify as the production device" >&2
  exit 1
fi
(
  lock_native_gpu_pair "$legacy" "$device"
  for path in "$legacy" "$device"; do
    if flock -n -E 42 "$path" true; then
      echo "Another job acquired a reserved GPU lock" >&2
      exit 1
    else
      [[ $? == 42 ]]
    fi
  done
)
flock -n "$legacy" true
flock -n "$device" true
echo "GPU lock contention and release passed"

# A runner-private lock would pass the contention test above in one runner
# while allowing other runners to overlap on the same physical device.
for workflow in native-arm64 elastic-latent-kv-phase28 flat-m28-thor-release-evidence sciagent-thor-gate; do
  file=".github/workflows/$workflow.yml"
  [[ "$(awk '$1 == "SCIRUST_THOR_GPU_LOCK:" {print $2}' "$file")" == /dev/nvidia0 ]]
done
echo "Thor workflows share the device lock"
