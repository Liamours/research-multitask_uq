# Every filesystem location the nnU-Net and SegFormer wrapper scripts read or write, resolved once.
# Mirrors the override pattern in repositories/experiments/code/uq/src/wbbs_lguq/paths.py:
# the same env vars work on both sides, so one override affects the Python and Bash tooling together,
# and both read the same .env file for their defaults.
#
# Source it from a script:  . "$(dirname "${BASH_SOURCE[0]}")/../dataset_paths.sh"
# Then use $DATASET_ROOT, $NNUNET_ROOT, $SEGFORMER_ROOT, $NNUNET_RAW, $NNUNET_PREPROCESSED, $WEIGHTS_ROOT,
# $ANALYSES_ROOT, $METRICS_ROOT, $NNUNET_RESULTS, $INFERENCES_ROOT, $UQ_ROOT and $LOGS_ROOT.

WORKSPACE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

# Load <workspace>/.env as environment-variable defaults, same semantics as paths.py's _load_dotenv:
# plain KEY=value lines, an environment variable that is already set wins over a line here.
# Deliberately minimal: no quoting or escapes.
if [ -f "$WORKSPACE/.env" ]; then
    while IFS= read -r __line || [ -n "$__line" ]; do
        __line=${__line%$'\r'}
        __line=$(sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' <<<"$__line")
        case $__line in '' | '#'*) continue ;; esac
        [[ $__line == *=* ]] || continue
        __key=$(sed 's/[[:space:]]*$//' <<<"${__line%%=*}")
        __value=$(sed 's/^[[:space:]]*//' <<<"${__line#*=}")
        if [ -n "$__key" ] && [ -z "${!__key+x}" ]; then export "$__key=$__value"; fi
    done <"$WORKSPACE/.env"
    unset __line __key __value
fi

DATA_PARENT=${WBBS_DATA_PARENT:-$WORKSPACE/dataset}

DATASET_ROOT=${WBBS_DATASET_ROOT:-$DATA_PARENT/source}
NNUNET_ROOT=${WBBS_NNUNET_ROOT:-$DATA_PARENT/nnunet}
SEGFORMER_ROOT=${WBBS_SEGFORMER_ROOT:-$DATA_PARENT/segformer}

NNUNET_RAW=$NNUNET_ROOT/nnUNet_raw
NNUNET_PREPROCESSED=$NNUNET_ROOT/nnUNet_preprocessed

# The roots this repo's own generated results live under, same names as src/wbbs_lguq/paths.py.
WEIGHTS_ROOT=${WBBS_WEIGHTS_ROOT:-$WORKSPACE/weights}
ANALYSES_ROOT=${WBBS_ANALYSES_ROOT:-$WORKSPACE/analyses}
METRICS_ROOT=${WBBS_METRICS_ROOT:-$WORKSPACE/metrics}

# Trained checkpoints are compute output, not dataset scaffolding: still nnU-Net's own DatasetNNN_Name layout, rooted at WEIGHTS_ROOT.
NNUNET_RESULTS=${WBBS_NNUNET_RESULTS_ROOT:-$WEIGHTS_ROOT/nnunet}
INFERENCES_ROOT=${WBBS_INFERENCES_ROOT:-$WORKSPACE/inferences}
UQ_ROOT=${WBBS_UQ_ROOT:-$WORKSPACE/uncertainty_quantification}
LOGS_ROOT=${WBBS_LOGS_ROOT:-$WORKSPACE/logs}

# The folder that holds the code repositories (this file lives in it).
REPOSITORIES=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
