#!/usr/bin/env bash
# Source this file in the shell that will run the CUDA command. Both file
# descriptors must stay open for the entire command, including child processes.
lock_native_gpu_pair() {
  exec 9<>"$1" || return 1
  flock -x 9 || return 1
  exec 8<>"$2" || return 1
  flock -x 8 || return 1
}

lock_native_gpu() {
  # Keep the older ARM64/Phase 25 reservation and also serialize with M28
  # and SciAgent on the device inode, even across runner-private /tmp mounts.
  if [[ ! -c "$SCIRUST_THOR_GPU_LOCK" ]]; then
    echo "Expected the shared Thor GPU character device" >&2
    return 1
  fi
  lock_native_gpu_pair /tmp/scirust-thor-gpu.lock "$SCIRUST_THOR_GPU_LOCK"
}
