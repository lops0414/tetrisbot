# 1) 编译 C++ 引擎（带原生 SIMD 向量化）
g++ -O3 -march=native -std=c++20 -pthread main.cpp -o main

# 2) 用 8 线程纯 MCTS 产出第一批高质量自博弈蒸馏样本（例：100 局，预算 800）
./main --gen-data gen0.bin 100 800

# 3) 上 RTX 4060 开 BF16 + torch.compile 炼出 v1.nnue（同时保存 v1.pt 供下轮续炼）
python train_nnue.py --data gen0.bin --out v1.nnue --mode rl --epochs 60 --compile

# 4) 把 v1.nnue 扔回 C++ 擂台，直接打 NNUE-1600 vs 手工启发式-1600！
./main --vs --nnue v1.nnue

# 5) 后续 AlphaZero 多轮进化：用 v1 生成新数据 -> --resume v1.pt 续炼 v2.nnue！
./main --gen-data gen1.bin 150 800 --nnue v1.nnue
python train_nnue.py --data gen1.bin --resume v1.pt --out v2.nnue --mode rl --epochs 40 --lr 1e-3 --compile