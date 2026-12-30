
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Long_Term_Forecast" ]; then
    mkdir ./logs/Long_Term_Forecast
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
gpu=1

model_name=PatchTST
seq_len=96
data_name=traffic
features=M

for norm in TSNorm; do
des=${norm}
for pred_len in 96 192 336 720; do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/${data_name}/ \
    --data_path ${data_name}.csv \
    --model_id ${data_name}_${seq_len}_${pred_len} \
    --model ${model_name} \
    --data custom \
    --features ${features} \
    --seq_len ${seq_len} \
    --label_len 48 \
    --pred_len ${pred_len} \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 862 \
    --dec_in 862 \
    --c_out 862 \
    --d_model 512 \
    --d_ff 512 \
    --des ${des} \
    --batch_size 16 \
    --gpu ${gpu} \
    --use_norm ${norm} \
    --window_len 25 \
    --lr_norm 0.0005 \
    --n_layers 2 \
    --n_hidden 64 \
    --n_drop 0.3 \
    --itr 1 >logs/Long_Term_Forecast/${model_name}_${data_name}_${features}_${seq_len}_${pred_len}_${des}.log 2>&1
  done
done