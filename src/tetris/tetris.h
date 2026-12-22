// ============================================================================
//  Tetris —— 主模块接口单元
//
//  规则：这是模块 Tetris 的主接口单元（文件名保持 .h），
//  三个分区全部在此重导出，使用方只需 `import Tetris;`。
//    Tetris:Base —— 棋盘 / 方块 / 操作（tetrisBase.h + tetrisBase.cpp）
//    Tetris:Core —— 搜索 / 评估 / 树 / 调度（tetrisCore.h）
//    Tetris:Game —— 游戏状态机（tetrisGame.h + tetrisGame.cpp）
// ============================================================================
export module Tetris;

export import std;

export import :Base;
export import :Core;
export import :NNUE;
export import :Game;