#!/usr/bin/env bash
# Work script of the wbbs_bone_lguq_nnunetcbam_multidecoder_retrain service: runs the bone-label LGUQ sweep for the retrained
# a3_dual_decoder_cbam checkpoint through the nnU-Net venv's own python (no uv needed on the service's PATH).
# Resumable: the underlying script skips any case already recorded in records.jsonl, so a rerun after a stop or a crash picks up where it left off.
# See start_bone_lguq_nnunetcbam_multidecoder_retrain.sh. Heavy: run it on the GPU machine the project owner allows.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/dataset_paths.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/dataset_paths.sh" ] || { echo "Missing general/scripts/dataset_paths.sh" >&2; exit 1; }
. "$d/general/scripts/dataset_paths.sh"

python=$REPOSITORIES/experiments/.venv/bin/python
script=$REPOSITORIES/experiments/code/uq/scripts/uq/run_wbbs_bone_lguq_nnunetcbam_multidecoder_retrain.py
log_dir=$UQ_ROOT
mkdir -p "$log_dir"
log=$log_dir/bone_lguq_nnunetcbam_multidecoder_retrain_job.log
write_status_line() { local line; line="$(date '+%Y-%m-%d %H:%M:%S')  $*"; echo "$line" >>"$log"; echo "$line"; }

write_status_line "launcher started, pid $$"
"$python" "$script" 2>&1 | tee -a "$log"
code=${PIPESTATUS[0]}
if ((code != 0)); then write_status_line "FAILED: exited with code $code"; exit "$code"; fi
write_status_line 'bone LGUQ sweep finished'
