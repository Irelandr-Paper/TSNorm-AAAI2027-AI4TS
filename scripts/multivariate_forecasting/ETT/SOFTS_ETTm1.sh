if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Long_Term_Forecast" ]; then
    mkdir ./logs/Long_Term_Forecast
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
gpu=0

model_name=SOFTS
seq_len=96
data_name=ETTm1
features=M

for norm in TSNorm; do
des=${norm}
for pred_len in 96 192 336 720; do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ${data_name}.csv \
    --model_id ${data_name}_${seq_len}_${pred_len} \
    --model ${model_name} \
    --data ${data_name} \
    --features ${features} \
    --seq_len ${seq_len} \
    --pred_len ${pred_len} \
    --e_layers 2 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --des ${des} \
    --d_model 128 \
    --d_core 64 \
    --d_ff 128 \
    --batch_size 16 \
    --learning_rate 0.0003 \
    --gpu ${gpu} \
    --use_norm ${norm} \
    --window_len 25 \
    --lr_norm 0.0001 \
    --n_layers 1 \
    --n_hidden 64 \
    --n_drop 0.3 \
    --itr 1 > logs/Long_Term_Forecast/${model_name}_${data_name}_${features}_${seq_len}_${pred_len}_${des}.log 2>&1
  done
done