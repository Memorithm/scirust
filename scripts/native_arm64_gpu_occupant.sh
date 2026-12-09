#!/usr/bin/env bash
# Exact process provenance classifier for the SciRust Thor occupancy guard.
# Exit 0: verified managed *busy* GPU service (CUDA must be deferred).
# Exit 1: unrecognised occupant (CUDA must be refused).
# Exit 2: bad inputs; never grants GPU admission. No device interaction.
set -euo pipefail
if [[ "$#" -ne 5 ]]; then
  echo "expected: USER PPID CGROUP PROCESS_NAME CMDLINE" >&2
  exit 2
fi
proc_user="$1"
ppid="$2"
cgroup="$3"
process_name="$4"
cmdline="$5"
if [[ -z "$proc_user" || -z "$ppid" || -z "$cgroup" || -z "$process_name" || -z "$cmdline" ]]; then
  exit 2
fi

            if [[ "$process_name" == "/root/scirust/target/release/examples/cuda_pretrain" ]] \
              && [[ "$cmdline" == *"/root/scirust/target/release/examples/cuda_pretrain"* ]] \
              && [[ "$proc_user" == "root" ]] \
              && [[ "$ppid" == "1" ]] \
              && [[ "$cgroup" == 0::/user.slice/user-0.slice/session-*.scope ]]; then
              exit 0
            elif [[ "$proc_user" == "remoteops" ]] \
              && [[ "$ppid" == "1" ]] \
              && [[ "$cgroup" == "0::/system.slice/memorithm-viggle-lan.service" ]] \
              && [[ "$cmdline" == *"/srv/models/qwen-image-2.1-viggle-turbo/lan-server.py"* ]]; then
              exit 0
            elif [[ "$proc_user" == "memorithm-clm" ]] \
              && [[ "$cgroup" == "0::/system.slice/memorithm-clm.service" ]] \
              && [[ "$cmdline" == *"/srv/models/clm-v0.1-8b/"* ]] \
              && [[ "$cmdline" == *"clm-serve"* ]]; then
              exit 0
            elif [[ "$proc_user" == "memorithm-clm" ]] \
              && [[ "$cgroup" == "0::/system.slice/memorithm-clm-encoder.service" ]] \
              && [[ "$process_name" == "VLLM::EngineCore" ]]; then
              exit 0
            # Existing CheckupAuto/OLLAMA system services can reserve the GPU.
            # They are never stopped or preempted by SciRust. Require exact
            # service account, cgroup and executable/command provenance to
            # classify them as *occupied*, not as safe to run CUDA alongside.
            elif [[ "$proc_user" == "remoteops" ]] \
              && [[ "$ppid" == "1" ]] \
              && [[ "$cgroup" == "0::/system.slice/checkupauto-character.service" ]] \
              && [[ "$process_name" == "/srv/models/checkupauto-character/venv/bin/python" ]] \
              && [[ "$cmdline" == *"/srv/models/checkupauto-character/app/worker.py"* ]]; then
              exit 0
            elif [[ "$proc_user" == "ollama" ]] \
              && [[ "$cgroup" == "0::/system.slice/ollama.service" ]] \
              && [[ "$process_name" == "/usr/local/lib/ollama/llama-server" ]] \
              && [[ "$cmdline" == *"/usr/local/lib/ollama/llama-server --model /usr/share/ollama/.ollama/models/blobs/sha256-"* ]] \
              && [[ "$cmdline" == *" --host 127.0.0.1 "* ]] \
              && [[ "$cmdline" == *" --offline"* ]]; then
              exit 0
            # Exact managed service identities observed in jobs 147050343180
            # and 147676323848; RemoteOps owns their lifecycle. A match means
            # busy/defer only, never permission to execute CUDA concurrently.
            # /proc/cmdline ends in NUL, flattened by the caller to one space.
            elif [[ "$proc_user" == "cybercheck" ]] \
              && [[ "$ppid" == "1" ]] \
              && [[ "$cgroup" == "0::/system.slice/sentinel-catalog.service" ]] \
              && [[ "$process_name" == "/opt/remoteops/sentinel-llamacpp/bin/llama-server" ]] \
              && [[ "${cmdline% }" == "/opt/remoteops/sentinel-llamacpp/bin/llama-server --model /srv/models/sentinel-catalog/516b1c49028157a82df4f828f2d078ef92840501643b6c84c5b4f0680a6dd54b.gguf --alias sentinel-catalog --host 127.0.0.1 --port 39878 --ctx-size 4096 --n-gpu-layers all --device CUDA0 --threads 8" ]]; then
              exit 0
            elif [[ "$proc_user" == "remoteops" ]] \
              && [[ "$ppid" == "1" ]] \
              && [[ "$cgroup" == "0::/system.slice/remoteops-qwen4-hermes.service" ]] \
              && [[ "$process_name" == "/home/remoteops/.local/share/remoteops/qwen4-hermes/build-cuda/bin/llama-server" ]] \
              && [[ "${cmdline% }" == "/home/remoteops/.local/share/remoteops/qwen4-hermes/build-cuda/bin/llama-server --model /home/remoteops/.local/share/remoteops/qwen4-hermes/Qwen4-35B-A3B-abliterated-Mix-33G.gguf --alias qwen4-35b-a3b:mix-33g --host 127.0.0.1 --port 11443 --ctx-size 524288 --parallel 1 --device CUDA0 --n-gpu-layers all --fit off --jinja --load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU --flash-attn on --reasoning auto --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --no-webui --metrics" ]]; then
              exit 0
            fi
exit 1
