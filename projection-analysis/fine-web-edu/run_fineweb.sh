#!/bin/bash
set -euo pipefail

SEQ_LEN=512
MICRO_BATCH=4
EVAL_BATCH=2
GRAD_ACCUM=8
OUTPUT_DIR="./fineweb_checkpoints"
TRAIN_FILE="./fineweb_data/fineweb_edu_train.bin"
VAL_FILE="./fineweb_data/fineweb_edu_val.bin"

mkdir -p "$OUTPUT_DIR"

# Contender definitions: (LAYERS USE_Q USE_K USE_V ACT_MODE IS_GQA NONLIN)
CONTENDERS=(
    # --- BASES ---
    "24 true  true  true  none false none"        # Base MHA
    "24 true  true  true  none true  none"        # Base GQA

    # --- PART 1: LINEAR / GELU CONTENDERS ---
    "24 true  true  true  all  false gelu"        # Part 1: All GELU MHA
    "24 true  true  true  all  true   gelu"        # Part 1: All GELU GQA
    "24 false true  true  kv   false gelu"        # Part 1: Drop Q, GELU KV
    "24 true  true  false qk   false gelu"        # Part 1: Drop V, GELU QK
    "24 true  false true  qv   false gelu"        # Part 1: Drop K, GELU QV
    "26 false true  true  kv   false gelu"        # Part 1: 26L Drop Q, GELU KV

    # --- PART 2: BOTTLENECK CONTENDERS ---
    "24 true  true  true  all  false bottleneck"  # Part 2: All Bottleneck MHA
    "24 true  true  false qk   false bottleneck"  # Part 2: Drop V, Bottleneck QK
    "26 true  true  false qk   false bottleneck"  # Part 2: 26L Drop V, Bottleneck QK
    "24 false true  true  kv   false bottleneck"  # Part 2: Drop Q, Bottleneck KV
    "24 false true  false k    false bottleneck"  # Part 2: Drop Q/V, Bottleneck K only
    "24 true  true  true  all  true  bottleneck"  # Part 2: All Bottleneck GQA
)

echo "================================================="
echo " STARTING STAGE 3 FINEWEB-EDU CONTENDER RUNS    "
echo "================================================="

for ITEM in "${CONTENDERS[@]}"; do
    read -r LAYERS USE_Q USE_K USE_V ACT_MODE IS_GQA NONLIN_TYPE <<< "$ITEM"

    Q_ACT="none"
    K_ACT="none"
    V_ACT="none"

    if [ "$NONLIN_TYPE" != "none" ]; then
        case "$ACT_MODE" in
            "all") Q_ACT="$NONLIN_TYPE"; K_ACT="$NONLIN_TYPE"; V_ACT="$NONLIN_TYPE" ;;
            "qk")  Q_ACT="$NONLIN_TYPE"; K_ACT="$NONLIN_TYPE" ;;
            "qv")  Q_ACT="$NONLIN_TYPE"; V_ACT="$NONLIN_TYPE" ;;
            "kv")  K_ACT="$NONLIN_TYPE"; V_ACT="$NONLIN_TYPE" ;;
            "q")   Q_ACT="$NONLIN_TYPE" ;;
            "k")   K_ACT="$NONLIN_TYPE" ;;
            "v")   V_ACT="$NONLIN_TYPE" ;;
        esac
    fi

    MODE_NAME="MHA"
    [ "$IS_GQA" = "true" ] && MODE_NAME="GQA"

    NAME="Exp_L${LAYERS}_Q${USE_Q}_K${USE_K}_V${USE_V}_ActMode${ACT_MODE}_${MODE_NAME}_${NONLIN_TYPE}"
    DONE_FILE="$OUTPUT_DIR/${NAME}_DONE.txt"

    if [ -f "$DONE_FILE" ]; then
        echo "⏭️  [SKIP] $NAME already completed."
        continue
    fi

    echo "--> Launching $NAME (L:$LAYERS, GQA:$IS_GQA, Q:$USE_Q, K:$USE_K, V:$USE_V, Act:$NONLIN_TYPE)"

    python train_fineweb.py \
        --exp_name "$NAME" \
        --num_layers "$LAYERS" \
        --is_gqa "$IS_GQA" \
        --use_q_proj "$USE_Q" \
        --use_k_proj "$USE_K" \
        --use_v_proj "$USE_V" \
        --q_act "$Q_ACT" \
        --k_act "$K_ACT" \
        --v_act "$V_ACT" \
        --seq_len "$SEQ_LEN" \
        --micro_batch_size "$MICRO_BATCH" \
        --eval_batch_size "$EVAL_BATCH" \
        --grad_accum_steps "$GRAD_ACCUM" \
        --train_data_file "$TRAIN_FILE" \
        --val_data_file "$VAL_FILE" \
        --output_dir "$OUTPUT_DIR"

    sleep 5
done

echo "Stage 3 pretraining completed."