#!/usr/bin/env bash
set -euo pipefail

# 1) 构建 C++ 引擎
cmake --build build --config Release

# 2) 纯 MCTS 自博弈产样本（100 局，预算 800）
./bin/Release/bot_experiment.exe --gen-data gen0.bin --games 100 --budget 800

# 3) 训练 v1（需要 pip install torch numpy）
python tools/train-nnue.py --data gen0.bin --out v1.nnue --mode rl --epochs 60 --compile

# 4) NNUE 对战验证
./bin/Release/bot_experiment.exe --mode duel --nnue v1.nnue

# 5) 用 v1 继续产数据并续炼
./bin/Release/bot_experiment.exe --gen-data gen1.bin --games 150 --budget 800 --nnue v1.nnue
python tools/train-nnue.py --data gen1.bin --resume v1.pt --out v2.nnue --mode rl --epochs 40 --lr 1e-3 --compile
