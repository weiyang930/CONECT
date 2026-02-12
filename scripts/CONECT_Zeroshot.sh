export CUDA_VISIBLE_DEVICES=0,1

seq_len=36
model=CONECT
electri_multiplier=1
traffic_multiplier=1

for model in CONECT
do
for percent in 100 
do
for run_mode in ZeroPretrain
do
for pred_len in 36
do
for target_data in BitCoin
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
mkdir -p logs/$model
mkdir logs/$model/ReVIN_$prompt'_'prompt'_'equal'_'$equal/
mkdir logs/$model/ReVIN_$prompt'_'prompt'_'equal'_'$equal/Monash_$model'_'$gpt_layer
echo logs/$model/ReVIN_$prompt'_'prompt'_'equal'_'$equal/Monash_$model'_'$gpt_layer/test'_'$seq_len'_'$pred_len'_lr'$lr.log



torchrun --master_port=29501 --nproc_per_node=2 train_CONECT_parallel.py \
    --run_mode $run_mode \
    --context_mode 1 \
    --cov_mode OT \
    --num_workers 16 \
    --datasets BitCoin,ILI,BJAQ,weather,electricity  \
    --eval_data BitCoin,ILI,BJAQ,weather,electricity  \
    --target_data $target_data \
    --m5_eval_mode private \
    --m5_con_category FOODS_1 \
    --m5_con_state CA_1 \
    --config_path ./configs/multiple_datasets.yml \
    --stl_weight 0.001 \
    --equal $equal \
    --checkpoint ./checkpoints/zeroshot/$run_mode/$model/$seq_len'_'$pred_len/ \
    --model_id Monash'_'$model'_'$gpt_layer'_'prompt_learn'_'$seq_len'_'$pred_len'_'$percent \
    --electri_multiplier $electri_multiplier \
    --traffic_multiplier $traffic_multiplier \
    --seq_len $seq_len \
    --label_len 12 \
    --pred_len $pred_len \
    --prompt $prompt\
    --delta $delta\
    --batch_size 32 \
    --learning_rate $lr \
    --cf_weight $cf_weight\
    --en_weight $en_weight\
    --train_epochs 5 \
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
