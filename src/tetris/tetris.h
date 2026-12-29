// ============================================================================
//  Tetris —— 主模块接口单元
//
//  规则：这是模块 Tetris 的主接口单元（文件名保持 .h），
//  五个分区全部在此重导出，使用方只需 `import Tetris;`。
//    Tetris:Base —— 棋盘 / 方块 / 操作（tetrisBase.h + tetrisBase.cpp）
//    Tetris:NNUE —— AVX2 稀疏 NNUE 推理引擎（tetrisNNUE.h）
//    Tetris:Eval —— 棋盘特征 / T-Slot / PC / 专家评估（tetrisEval.h）
//    Tetris:Core —— 搜索 / 树 / 环境 / 调度（tetrisCore.h）
//    Tetris:Game —— 游戏状态机（tetrisGame.h + tetrisGame.cpp）
// ============================================================================
export module Tetris;

export import std;

export import :Base;
export import :NNUE;
export import :Eval;
export import :Core;
export import :Game;