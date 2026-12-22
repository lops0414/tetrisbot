# ============================================================================
#  TetrisBot —— 全模块化（C++23 modules / import std）
#
#  只保留一个可执行目标 bot_demo（外加 test/unit 下的单元测试）。
#  所有规则见 cmake/Rules.cmake（文件名、source_group_by_dir、编码、import std…）。
# ============================================================================
cmake_minimum_required(VERSION 4.0)

project(TetrisBot LANGUAGES CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Rules.cmake)

# ----------------------------------------------------------------------------
#  全局语言设置：C++23 + 模块扫描 + import std
# ----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)
set(CMAKE_CXX_MODULE_STD ON)          # 【RULE-4】一律 import std

# ----------------------------------------------------------------------------
#  产物目录：可执行文件直接落到项目根的 bin/（多配置生成器会自动加一层配置名，
#  即 bin/Release、bin/Debug），不再塞进 build/bin/。
# ----------------------------------------------------------------------------
set(TETRIS_RUNTIME_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/bin" CACHE PATH "可执行文件输出目录")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${TETRIS_RUNTIME_OUTPUT_DIR}")
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY VS_STARTUP_PROJECT bot_demo)

find_package(Threads REQUIRED)

# ============================================================================
#  1) deps/cluster-utils —— C++23 模块工具库（统一替代旧的 deps/utils）
#       utils.aver / utils.primitives / utils.property / utils.concurrency /
#       utils.console / utils.timer / utils.lazy
#     目标 utils_modules 由它自带的 src/utils.cmake 创建（CXX_MODULES 文件集 +
#     16 字节 CAS 的 PUBLIC 编译/链接选项）；这里只补本项目的自有模块，
#     以及 RULE-6 的 ANSI 过滤开关。
# ============================================================================
include(${CLUSTER_UTILS_DIR}/src/utils.cmake)

# 本项目的崩溃/断言钩子（RULE-7）：独立模块目标，避免和 cluster-utils 的
# CXX_MODULES 文件集（BASE_DIRS 固定在其 modules 目录）冲突。
set(utils_extra_module_units "${CLUSTER_UTILS_FATAL_TRAP}")
add_library(utils_fatal_trap)
add_module_units(utils_fatal_trap PUBLIC ${utils_extra_module_units})
target_compile_features(utils_fatal_trap PUBLIC cxx_std_23)
target_link_libraries(utils_fatal_trap PUBLIC utils_modules)
set_target_properties(utils_fatal_trap PROPERTIES
    LINKER_LANGUAGE CXX
    FOLDER "modules"
)
enable_project_warnings(utils_fatal_trap)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} utils_extra_module_units)

target_link_libraries(utils_modules PUBLIC Threads::Threads)
set_target_properties(utils_modules PROPERTIES
    LINKER_LANGUAGE CXX
    FOLDER "modules"
)
enable_project_warnings(utils_modules)

# cluster-utils 的接口单元也按目录树分组（RULE-5）。
set(cluster_utils_module_units
    "${CLUSTER_UTILS_DIR}/src/modules/aver.hpp"
    "${CLUSTER_UTILS_DIR}/src/modules/primitives.hpp"
    "${CLUSTER_UTILS_DIR}/src/modules/property.hpp"
    "${CLUSTER_UTILS_DIR}/src/modules/concurrency.hpp"
    "${CLUSTER_UTILS_DIR}/src/modules/console.hpp"
    "${CLUSTER_UTILS_DIR}/src/modules/timer.hpp"
    "${CLUSTER_UTILS_DIR}/src/modules/lazy.hpp"
)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} cluster_utils_module_units)

# 编译期可选项（RULE-6）：写进文件流的日志是否过滤 ANSI 转义码。
# 默认 ON：文件里不出现 \033[0K / \033[93m 之类噪音。
option(TETRIS_STRIP_ANSI_IN_FILE_LOGS
    "Strip ANSI escape codes from non-console (file) log output" ON)
if(TETRIS_STRIP_ANSI_IN_FILE_LOGS)
    target_compile_definitions(utils_modules PRIVATE UTILS_CONSOLE_STRIP_ANSI_FOR_FILE=1)
else()
    target_compile_definitions(utils_modules PRIVATE UTILS_CONSOLE_STRIP_ANSI_FOR_FILE=0)
endif()

# ============================================================================
#  2) 3rdparty —— 每个文件一个模块
#       traits.h     -> traits           （只放编译期 / 模板元编程）
#       tool/*.h     -> tool.containers / tool.sync / tool.stack / tool.coro
#       pdqsort.h    -> pdqsort
#       （thread_pool / timer 已由 deps/cluster-utils 的 utils.concurrency /
#         utils.timer 完全替代，不再作为本项目的 thirdparty 模块）
# ============================================================================
set(thirdparty_module_units
    "${THIRDPARTY_DIR}/traits.h"
    "${THIRDPARTY_DIR}/tool/bitwise.h"
    "${THIRDPARTY_DIR}/tool/containers.h"
    "${THIRDPARTY_DIR}/tool/sync.h"
    "${THIRDPARTY_DIR}/tool/stack.h"
    "${THIRDPARTY_DIR}/tool/coro.h"
    "${THIRDPARTY_DIR}/pdqsort.h"
)

add_library(thirdparty_modules)
add_module_units(thirdparty_modules PUBLIC ${thirdparty_module_units})
target_compile_features(thirdparty_modules PUBLIC cxx_std_23)
target_link_libraries(thirdparty_modules PUBLIC utils_modules utils_fatal_trap)
set_target_properties(thirdparty_modules PROPERTIES
    LINKER_LANGUAGE CXX
    FOLDER "modules"
)
enable_project_warnings(thirdparty_modules)
source_group_by_dir(${THIRDPARTY_DIR} thirdparty_module_units)

# ============================================================================
#  3) Tetris —— 主模块 + 三个分区
#       tetris.h        -> Tetris        （主接口：重导出三个分区）
#       tetrisBase.h    -> Tetris:Base
#       tetrisCore.h    -> Tetris:Core
#       tetrisGame.h    -> Tetris:Game
#       tetrisBase.cpp  -> module Tetris;（主模块实现单元）
#       tetrisGame.cpp  -> module Tetris;（主模块实现单元）
# ============================================================================
set(tetris_module_units
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetris.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisBase.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisCore.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisNNUE.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisGame.h"
)
set(tetris_impl_units
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisBase.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisGame.cpp"
)
set(tetris_all_sources ${tetris_module_units} ${tetris_impl_units})

add_library(tetris_modules)
add_module_units(tetris_modules PUBLIC ${tetris_module_units})
target_sources(tetris_modules PRIVATE ${tetris_impl_units})
target_compile_features(tetris_modules PUBLIC cxx_std_23)
target_link_libraries(tetris_modules PUBLIC thirdparty_modules)
set_target_properties(tetris_modules PROPERTIES
    LINKER_LANGUAGE CXX
    FOLDER "modules"
)
enable_project_warnings(tetris_modules)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} tetris_all_sources)

# ============================================================================
#  4) bot_demo —— 唯一的可执行目标
# ============================================================================
set(bot_demo_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/bot.cpp")

add_executable(bot_demo ${bot_demo_sources})
target_compile_features(bot_demo PRIVATE cxx_std_23)
target_link_libraries(bot_demo PRIVATE tetris_modules)
enable_project_warnings(bot_demo)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} bot_demo_sources)

# ============================================================================
#  6) test/exp —— 搜索收敛性实验台（诊断用；不是单元测试）
# ============================================================================
option(TETRIS_BUILD_EXPERIMENTS "Build diagnostic experiment harness under test/exp" ON)

if(TETRIS_BUILD_EXPERIMENTS)
    set(experiment_sources
        "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/bot_experiment.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/ref_stage6_api.cpp")

    add_executable(bot_experiment ${experiment_sources})
    target_compile_features(bot_experiment PRIVATE cxx_std_23)
    target_link_libraries(bot_experiment PRIVATE tetris_modules)
    enable_project_warnings(bot_experiment)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} experiment_sources)

    # 落点枚举对比：Search::search vs srs::enumerate（速度 + 落点集合）
    set(placement_bench_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/placement_bench.cpp")
    add_executable(placement_bench ${placement_bench_sources})
    target_compile_features(placement_bench PRIVATE cxx_std_23)
    target_link_libraries(placement_bench PRIVATE tetris_modules)
    enable_project_warnings(placement_bench)
    if(MSVC)
        target_link_options(placement_bench PRIVATE /DEBUG)
    endif()
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} placement_bench_sources)

    # 参考实现 oracle：直接编译 ref/pw-hbts-mcts.hpp，用于 Stage 6 逐项对比
    set(ref_bench_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/ref_bench.cpp")
    add_executable(ref_bench ${ref_bench_sources})
    target_compile_features(ref_bench PRIVATE cxx_std_23)
    enable_project_warnings(ref_bench)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} ref_bench_sources)
endif()

# ============================================================================
#  5) test/unit —— 单元测试（必须 import utils.fatal_trap）
# ============================================================================
option(TETRIS_BUILD_TESTS "Build unit tests under test/unit" ON)

if(TETRIS_BUILD_TESTS)
    set(unit_test_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_tetris.cpp")

    add_executable(unit_tests ${unit_test_sources})
    target_compile_features(unit_tests PRIVATE cxx_std_23)
    target_link_libraries(unit_tests PRIVATE tetris_modules)
    if(MSVC)
        target_link_options(unit_tests PRIVATE /DEBUG)
    endif()
    enable_project_warnings(unit_tests)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} unit_test_sources)

    enable_testing()
    add_test(NAME unit_tests COMMAND unit_tests)
    set_tests_properties(unit_tests PROPERTIES TIMEOUT 120)
endif()