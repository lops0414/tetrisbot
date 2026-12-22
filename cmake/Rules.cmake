# ============================================================================
#  Rules.cmake —— 本项目写进构建系统的硬性规则（Rule）
#
#  完整说明见仓库根目录 RULES.md；本文件是它的可执行实现。
#
#  RULE-1  文件名保持 .h / .hpp / .cpp，禁止引入 .cppm / .ixx。
#          模块接口单元用 target_sources(FILE_SET CXX_MODULES) 声明，
#          并通过本文件里的 add_module_units() 统一设置 LANGUAGE CXX
#          （否则 CMake 会把 .h 当纯头文件、拒绝编译）。
#
#  RULE-2  每个 target 都必须调用 source_group_by_dir() 做 VS 分组，
#          保证在 Visual Studio 解决方案里按真实目录树显示。
#
#  RULE-3  源码一律 UTF-8 **带 BOM**（.h/.hpp/.cpp）：BOM 保证 Visual Studio
#          按 UTF-8 打开，中文注释不显示成乱码；编译器侧由 /utf-8 兜底。
#          禁止用 PowerShell 的 Get-Content/Set-Content、或 Python 文本读写
#          去批量改写源码：它们会在 GBK/UTF-8 之间来回转码，破坏中文与换行
#          （本项目已踩过坑）。确需批量处理时只做**字节级**操作（不解码），
#          改完必须重新校验 UTF-8 与中文可读。
#
#  RULE-4  一律 `import std;`，禁止散落的 std 头文件（#include <vector> 等）。
#          旧系统头 / 宏依赖头放进 `module;` 全局模块片段（旧头文件原料区）。
#
#  RULE-5  3rdparty/traits.h 只放编译期 / 模板元编程（文件名不叫 tool.h，
#          避免与运行期组件目录 3rdparty/tool/ 重名）；
#          运行期组件放到 3rdparty/tool/{containers,sync,stack,coro,bitwise}.h 并各自成模块。
#
#  RULE-6  打印一律走 utils::console（异步 + 格式化）；非控制台流默认过滤
#          ANSI 转义码（编译期开关 utils::strip_ansi_for_file_stream）；
#          断言/测试一律走 aver::verify（编译期与运行期均生效，Release 不失效）。
#
#  RULE-7  测试统一放在 test/unit/ 下，且必须 import utils.fatal_trap 安装钩子。
# ============================================================================

# ----------------------------------------------------------------------------
#  3rdparty/...
# ----------------------------------------------------------------------------
set(THIRDPARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty" CACHE INTERNAL "")
# cluster-utils：C++23 模块工具库（utils.aver / primitives / property /
# concurrency / console / timer / lazy），整目录替代旧的 deps/utils。
set(CLUSTER_UTILS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps/cluster-utils" CACHE INTERNAL "")
# 本项目自有的崩溃/断言钩子模块（utils.fatal_trap）。
set(CLUSTER_UTILS_FATAL_TRAP "${CMAKE_CURRENT_SOURCE_DIR}/deps/fatal_trap.hpp" CACHE INTERNAL "")

# ----------------------------------------------------------------------------
#  add_module_units(<target> <visibility> <file>...)
#
#  把 .h/.hpp 模块接口单元加入 CXX_MODULES 文件集，并强制 LANGUAGE CXX。
#  【RULE-1】这样文件名就能保持 .h/.hpp/.cpp。
# ----------------------------------------------------------------------------
function(add_module_units target visibility)
    set(files ${ARGN})
    target_sources(${target} ${visibility} FILE_SET CXX_MODULES FILES ${files})
    set_source_files_properties(${files} PROPERTIES
        LANGUAGE CXX
        HEADER_FILE_ONLY FALSE
    )
endfunction()

# ----------------------------------------------------------------------------
#  source_group_by_dir(<base_dir> <source_list_variable>)
#
#  【RULE-2】按真实目录树生成 VS 分组（Sources\<相对目录>）。
#  base_dir 仅用于兼容旧调用形式，分组名以相对 CMAKE_CURRENT_SOURCE_DIR 的路径为准。
# ----------------------------------------------------------------------------
macro(source_group_by_dir base_dir source_files)
    if(MSVC)
        foreach(sgbd_file ${${source_files}})
            if(IS_ABSOLUTE "${sgbd_file}")
                file(RELATIVE_PATH sgbd_rel "${CMAKE_CURRENT_SOURCE_DIR}" "${sgbd_file}")
            else()
                set(sgbd_rel "${sgbd_file}")
            endif()
            get_filename_component(sgbd_dir "${sgbd_rel}" DIRECTORY)
            if(sgbd_dir STREQUAL "")
                set(sgbd_group "Sources")
            else()
                string(REPLACE "/" "\\" sgbd_sub "${sgbd_dir}")
                set(sgbd_group "Sources\\${sgbd_sub}")
            endif()
            source_group("${sgbd_group}" FILES "${CMAKE_CURRENT_SOURCE_DIR}/${sgbd_rel}")
        endforeach()
        unset(sgbd_rel)
        unset(sgbd_dir)
        unset(sgbd_group)
    endif()
endmacro()

# ----------------------------------------------------------------------------
#  enable_project_warnings(<target>)
#
#  /utf-8 是中文注释与中文输出正确性的前提（RULE-3）。
# ----------------------------------------------------------------------------
function(enable_project_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /utf-8          # 源码与执行字符集统一 UTF-8（中文注释必需）
            /EHsc
            /permissive-
        )
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endfunction()