#!/usr/bin/env bash
# While the A2 training runs, stops any A3 dual-decoder process that starts; exits when A2 is no longer running. Log: training_logs/stop_a3_guard.log
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
log=$d/training_logs/stop_a3_guard.log
mkdir -p "$(dirname "$log")"
echo "$(date --iso-8601=seconds) guard started" >>"$log"
while true; do
    a2=$(pgrep -f 'nnUNetv2_train.*nnUNetTrainerMultiTask_100epochs.*nnUNetPlansMultiTask2GB')
    for pid in $(pgrep -f 'nnUNetv2_train.*(DualDecoder|nnUNetPlansMultiTaskDualDecoder)'); do
        [ "$pid" = "$$" ] && continue
        echo "$(date --iso-8601=seconds) stopping A3 process pid=$pid command=$(tr '\0' ' ' </proc/"$pid"/cmdline 2>/dev/null)" >>"$log"
        kill -9 "$pid" 2>/dev/null
    done
    if [ -z "$a2" ]; then
        echo "$(date --iso-8601=seconds) A2 no longer running; guard exiting" >>"$log"
        break
    fi
    sleep 10
done
