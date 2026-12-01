#!/bin/bash



declare -A dataset_config
dataset_config["Agriculture"]="158 12 256"
dataset_config["Climate"]="264 24 256"
dataset_config["Economy"]="144 24 256"
dataset_config["Energy"]="1056 24  512"
dataset_config["Environment"]="528 48 512"
dataset_config["Health"]="1056 24 256"
dataset_config["Security"]="156 12 256"
dataset_config["SocialGood"]="216 24 256"
dataset_config["Traffic"]="96 12 256"   
dataset_config["Weather"]="1488 48 256"
dataset_config["EWJ"]="528 48 256"
dataset_config["KR"]="528 192 256"
dataset_config["MDT"]="528 48 256"

# 定义数据集列表
#datasets=("Environment")
datasets=("Agriculture" "Climate" "Energy" "Environment")
model_path="./horai"
root_path="./dataset"
gpu_id=3
# 遍历数据集
for dataset in "${datasets[@]}"; do
    if [ ! -d "logs" ]; then
    mkdir logs
    fi

    if [ ! -d "logs/Forecasting" ]; then
        mkdir logs/Forecasting
    fi
    if [ ! -d "logs/Forecasting/$dataset" ]; then
        mkdir logs/Forecasting/$dataset
    fi
    mkdir logs/Forecasting/$dataset/new
    # 获取当前数据集对应的seq_len、inference_patch_len、batch_size
    IFS=' ' read -r seq_len inference_token_len batch_size <<< "${dataset_config[$dataset]}"

    # 定义horizon列表
    if [ "$dataset" == "Energy" ] || [ "$dataset" == "Health" ]; then
        horizons=("12" "24" "36" "48")
#         horizons=("12")
    elif [ "$dataset" == "Environment" ] || [ "$dataset" == "Weather" ]; then
        horizons=("48" "96" "192" "336")
    else
        horizons=("6" "8" "10" "12")
    fi

    # 遍历horizon
    for horizon in "${horizons[@]}"; do
        python run_longExp.py \
            --features "S" \
            --seq_len ${seq_len} \
            --pred_len ${horizon} \
            --inference_token_len ${inference_token_len} \
            --data ${dataset} \
            --data_path "${dataset}.csv" \
            --batch_size ${batch_size} \
            --model_path "${model_path}" \
            --root_path "${root_path}" \
            --gpu ${gpu_id} \
            --is_training 0 \
            >logs/Forecasting/$dataset/new/'_seq_len'$seq_len'_inference_token_len'$inference_token_len'_pred_len'$horizon.log
    done
done
