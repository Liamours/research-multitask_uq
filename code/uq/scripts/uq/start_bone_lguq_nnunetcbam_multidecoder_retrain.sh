#!/usr/bin/env bash
# Retrained a3_dual_decoder_cbam bone LGUQ sweep, detached from whatever shell launches it.
#
# Runs as a transient systemd user service (wbbs_bone_lguq_nnunetcbam_multidecoder_retrain): it has no parent shell to outlive, so it survives the session ending and the terminal closing.
# To survive a sign-out as well, enable lingering once: loginctl enable-linger $USER
# Stopping the service ends its whole process group, including nnU-Net's multiprocessing workers.
#
#   start_bone_lguq_nnunetcbam_multidecoder_retrain.sh [start]   start it now (default)
#   start_bone_lguq_nnunetcbam_multidecoder_retrain.sh status    show the state and the progress
#   start_bone_lguq_nnunetcbam_multidecoder_retrain.sh stop      end the run
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
d=$here
while [ ! -f "$d/general/scripts/dataset_paths.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/dataset_paths.sh" ] || { echo "Missing general/scripts/dataset_paths.sh" >&2; exit 1; }
. "$d/general/scripts/dataset_paths.sh"

unit=wbbs_bone_lguq_nnunetcbam_multidecoder_retrain
script=$here/run_bone_lguq_nnunetcbam_multidecoder_retrain_job.sh
status_file=$WORKSPACE/uncertainty_quantification/bone_lguq_status_nnunetcbam_multidecoder.json

case ${1:-start} in
    start)
        systemctl --user reset-failed "$unit.service" 2>/dev/null
        systemd-run --user --unit="$unit" --collect --property=KillMode=control-group --description="Retrained a3_dual_decoder_cbam bone LGUQ sweep" "$script"
        sleep 5
        echo "registered and started: $unit"
        echo "state: $(systemctl --user is-active "$unit.service")"
        ;;
    status)
        systemctl --user is-active "$unit.service" >/dev/null 2>&1 || { echo 'service not running'; }
        systemctl --user status "$unit.service" --no-pager 2>&1 | head -n 12
        echo "job pids: $(pgrep -f 'run_wbbs_bone_lguq_nnunetcbam_multidecoder_retrain' | paste -sd, -)"
        if [ -f "$status_file" ]; then echo '--- status ---'; tail -n 8 "$status_file"; fi
        ;;
    stop)
        systemctl --user stop "$unit.service" 2>&1
        sleep 2
        echo "stopped; $(pgrep -f 'run_wbbs_bone_lguq_nnunetcbam_multidecoder_retrain' | wc -l) process(es) still match"
        ;;
    *) echo 'usage: start_bone_lguq_nnunetcbam_multidecoder_retrain.sh [start|status|stop]' >&2; exit 2 ;;
esac
