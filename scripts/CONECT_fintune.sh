export CUDA_VISIBLE_DEVICES=0


# --- robust distributed setup (even for 1 proc) ---
set -euo pipefail

# master addr: use current node hostname (safe for single-node jobs)
MASTER_ADDR=$(hostname)

# pick a free-ish port (avoid collisions across runs)
# use SLURM_JOB_ID to make it stable per job, and add a random offset to reduce collision
BASE=$(( (${SLURM_JOB_ID:-0} % 20000) + 20000 ))
MASTER_PORT=$(( BASE + (RANDOM % 1000) ))

echo "[dist] MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT"

# cleanup leftover children on exit / ctrl-c
cleanup() {
  echo "[cleanup] killing torchrun children..."
  pkill -P $$ -f torchrun || true
  pkill -P $$ -f train_CONECT_parallel.py || true
}
trap cleanup EXIT INT TERM


seq_len=96
model=CONECT
electri_multiplier=1 # 3 times more data than the other small samples.
traffic_multiplier=1

for dataset in electricity
do
for percent in 100 
do
for pred_len in 192
do
for tmax in 20
do
for lr in 0.0001 
do
for gpt_layer in 6 
do
for delta in 1.0
do
for cf_weight in 1.0
do
for en_weight in 0.1
do
for equal in 1
do
for prompt in 1 
do

LOGDIR="logs/${model}/ReVIN_${prompt}_prompt_equal_${equal}/Monash_${model}_${gpt_layer}"
mkdir -p "$LOGDIR"
LOGFILE="${LOGDIR}/test_${seq_len}_${pred_len}_lr${lr}.log"
echo "$LOGFILE"

torchrun \
  --nnodes 1 \
  --nproc_per_node 1 \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  train_CONECT_parallel.py \
    --run_mode PreTrain \
    --context_mode 1 \
    --cov_mode OT \
    --num_workers 16 \
    --datasets $dataset \
    --eval_data $dataset \
    --target_data $dataset \
    --config_path ./configs/multiple_datasets.yml \
    --stl_weight 0.001 \
    --equal $equal \
    --checkpoint ./checkpoints/Monash'_'$prompt/ \
    --model_id Monash'_'$model'_'$gpt_layer'_'prompt_learn'_'$seq_len'_'$pred_len'_'$percent \
    --electri_multiplier $electri_multiplier \
    --traffic_multiplier $traffic_multiplier \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --prompt $prompt\
    --delta $delta\
    --batch_size 32 \
    --learning_rate $lr \
    --cf_weight $cf_weight\
    --en_weight $en_weight\
    --train_epochs 10 \
    --decay_fac 0.5 \
    --d_model 768 \
    --n_heads 4 \
    --d_ff 768 \
    --dropout 0.1 \
    --enc_in 7 \
    --c_out 1 \
    --patch_size 16 \
    --stride 8 \
    --gpt_layer $gpt_layer \
    --itr 1 \
    --model $model \
    --tmax $tmax \
    --cos 0 \
    --is_gpt 1 #>> logs/$model/ReVIN_$prompt'_'prompt'_'equal'_'$equal/Monash_$model'_'$gpt_layer/test'_'$seq_len'_'$pred_len'_lr'$lr.log


done
done
done
done
done
done
done
done
done
done
done
