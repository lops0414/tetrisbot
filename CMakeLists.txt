# ============================================================================
#  TetrisBot —— 全模块化（C++23 modules / import std / AVX2 Release）
# ============================================================================
cmake_minimum_required(VERSION 4.0)

project(TetrisBot LANGUAGES CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Rules.cmake)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)
set(CMAKE_CXX_MODULE_STD ON)

set(TETRIS_RUNTIME_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/bin" CACHE PATH "可执行文件输出目录")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${TETRIS_RUNTIME_OUTPUT_DIR}")
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY VS_STARTUP_PROJECT bot_demo)

find_package(Threads REQUIRED)

# Release 极致性能标志（AVX2 + 内联 + LTCG），仅作用于本项目目标
function(enable_perf_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            $<$<CONFIG:Release>:/O2 /Oi /Ot /arch:AVX2>
        )
    else()
        target_compile_options(${target} PRIVATE
            $<$<CONFIG:Release>:-O3 -march=native>
        )
    endif()
endfunction()

# 32 位 Win32 构建模式：构建 MisaMino 32 位桥接 DLL + 32 位无头对抗 Worker（托管 zzz_toj_v08.dll 等）
if(CMAKE_SIZEOF_VOID_P EQUAL 4)
    set(misamino_bridge_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/misamino_bridge_x86.cpp")
    add_library(tetris_ai_x86 SHARED ${misamino_bridge_sources})
    set_target_properties(tetris_ai_x86 PROPERTIES OUTPUT_NAME "tetris_ai")
    target_compile_features(tetris_ai_x86 PRIVATE cxx_std_23)
    enable_project_warnings(tetris_ai_x86)
    enable_perf_flags(tetris_ai_x86)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} misamino_bridge_sources)

    set(zzz_worker_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/zzz_worker_x86.cpp")
    add_executable(zzz_worker_x86 ${zzz_worker_sources})
    target_compile_features(zzz_worker_x86 PRIVATE cxx_std_23)
    enable_project_warnings(zzz_worker_x86)
    enable_perf_flags(zzz_worker_x86)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} zzz_worker_sources)
    return()
endif()

# 1) deps/cluster-utils（只读依赖，不改动）
include(${CLUSTER_UTILS_DIR}/src/utils.cmake)

set(utils_extra_module_units "${CLUSTER_UTILS_FATAL_TRAP}")
add_library(utils_fatal_trap)
add_module_units(utils_fatal_trap PUBLIC ${utils_extra_module_units})
target_compile_features(utils_fatal_trap PUBLIC cxx_std_23)
target_link_libraries(utils_fatal_trap PUBLIC utils_modules)
set_target_properties(utils_fatal_trap PROPERTIES LINKER_LANGUAGE CXX FOLDER "modules")
enable_project_warnings(utils_fatal_trap)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} utils_extra_module_units)

target_link_libraries(utils_modules PUBLIC Threads::Threads)
set_target_properties(utils_modules PROPERTIES LINKER_LANGUAGE CXX FOLDER "modules")
enable_project_warnings(utils_modules)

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

option(TETRIS_STRIP_ANSI_IN_FILE_LOGS "Strip ANSI escape codes from non-console (file) log output" ON)
if(TETRIS_STRIP_ANSI_IN_FILE_LOGS)
    target_compile_definitions(utils_modules PRIVATE UTILS_CONSOLE_STRIP_ANSI_FOR_FILE=1)
else()
    target_compile_definitions(utils_modules PRIVATE UTILS_CONSOLE_STRIP_ANSI_FOR_FILE=0)
endif()

# 2) 3rdparty —— 仅保留精简 traits 编译期模块
set(thirdparty_module_units "${THIRDPARTY_DIR}/traits.h")
add_library(thirdparty_modules)
add_module_units(thirdparty_modules PUBLIC ${thirdparty_module_units})
target_compile_features(thirdparty_modules PUBLIC cxx_std_23)
target_link_libraries(thirdparty_modules PUBLIC utils_modules utils_fatal_trap)
set_target_properties(thirdparty_modules PROPERTIES LINKER_LANGUAGE CXX FOLDER "modules")
enable_project_warnings(thirdparty_modules)
enable_perf_flags(thirdparty_modules)
source_group_by_dir(${THIRDPARTY_DIR} thirdparty_module_units)

# 3) Tetris —— 主模块 + 五个分区
set(tetris_module_units
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetris.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisBase.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisNNUE.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisEval.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tetris/tetrisCore.h"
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
set_target_properties(tetris_modules PROPERTIES LINKER_LANGUAGE CXX FOLDER "modules")
enable_project_warnings(tetris_modules)
enable_perf_flags(tetris_modules)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} tetris_all_sources)

# 4) bot_demo & MisaMino AI 插件（x64 直连 DLL + x64 常驻引擎服务）
set(bot_demo_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/bot.cpp")
add_executable(bot_demo ${bot_demo_sources})
target_compile_features(bot_demo PRIVATE cxx_std_23)
target_link_libraries(bot_demo PRIVATE tetris_modules)
enable_project_warnings(bot_demo)
enable_perf_flags(bot_demo)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} bot_demo_sources)

set(tetris_ai_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/dllmain.cpp")
add_library(tetris_ai SHARED ${tetris_ai_sources})
target_compile_features(tetris_ai PRIVATE cxx_std_23)
target_link_libraries(tetris_ai PRIVATE tetris_modules)
enable_project_warnings(tetris_ai)
enable_perf_flags(tetris_ai)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} tetris_ai_sources)

set(misamino_server_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/misamino_server.cpp")
add_executable(tetris_ai_server ${misamino_server_sources})
target_compile_features(tetris_ai_server PRIVATE cxx_std_23)
target_link_libraries(tetris_ai_server PRIVATE tetris_modules)
enable_project_warnings(tetris_ai_server)
enable_perf_flags(tetris_ai_server)
source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} misamino_server_sources)

# 5) test/exp
option(TETRIS_BUILD_EXPERIMENTS "Build diagnostic experiment harness under test/exp" ON)
if(TETRIS_BUILD_EXPERIMENTS)
    set(experiment_sources
        "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/bot_experiment.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/ref_stage6_api.cpp")
    add_executable(bot_experiment ${experiment_sources})
    target_compile_features(bot_experiment PRIVATE cxx_std_23)
    target_link_libraries(bot_experiment PRIVATE tetris_modules)
    enable_project_warnings(bot_experiment)
    enable_perf_flags(bot_experiment)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} experiment_sources)

    set(placement_bench_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/placement_bench.cpp")
    add_executable(placement_bench ${placement_bench_sources})
    target_compile_features(placement_bench PRIVATE cxx_std_23)
    target_link_libraries(placement_bench PRIVATE tetris_modules)
    enable_project_warnings(placement_bench)
    enable_perf_flags(placement_bench)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} placement_bench_sources)

    set(ref_bench_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/exp/ref_bench.cpp")
    add_executable(ref_bench ${ref_bench_sources})
    target_compile_features(ref_bench PRIVATE cxx_std_23)
    enable_project_warnings(ref_bench)
    enable_perf_flags(ref_bench)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} ref_bench_sources)
endif()

# 6) test/unit
option(TETRIS_BUILD_TESTS "Build unit tests under test/unit" ON)
if(TETRIS_BUILD_TESTS)
    set(unit_test_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_tetris.cpp")
    add_executable(unit_tests ${unit_test_sources})
    target_compile_features(unit_tests PRIVATE cxx_std_23)
    target_link_libraries(unit_tests PRIVATE tetris_modules)
    enable_project_warnings(unit_tests)
    enable_perf_flags(unit_tests)
    source_group_by_dir(${CMAKE_CURRENT_SOURCE_DIR} unit_test_sources)

    enable_testing()
    add_test(NAME unit_tests COMMAND unit_tests)
    set_tests_properties(unit_tests PROPERTIES TIMEOUT 120)
endif()
