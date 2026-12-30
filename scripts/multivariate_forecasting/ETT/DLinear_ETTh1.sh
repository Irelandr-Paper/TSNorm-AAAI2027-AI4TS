
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Long_Term_Forecast" ]; then
    mkdir ./logs/Long_Term_Forecast
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
gpu=2

seq_len=96
model_name=DLinear
data_name=ETTh1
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
    --enc_in 7 \
    --des ${des} \
    --batch_size 32 \
    --learning_rate 0.005 \
    --gpu ${gpu} \
    --use_norm ${norm} \
    --window_len 25 \
    --lr_norm 0.0005 \
    --n_layers 2 \
    --n_hidden 64 \
    --n_drop 0.3 \
    --itr 1 > logs/Long_Term_Forecast/${model_name}_${data_name}_${features}_${seq_len}_${pred_len}_${des}.log 2>&1
  done
done