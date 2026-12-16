# Copyright (c) 2026 Geosun. All rights reserved.

cmake_minimum_required(VERSION 3.30)

foreach(_gsplat_required_variable IN ITEMS
        GSPLAT_COMPILER_CACHE_PROGRAM
        GSPLAT_COMPILER_CACHE_SOURCE_ROOT
        GSPLAT_COMPILER_CACHE_BINARY_ROOT)
    if(NOT DEFINED ${_gsplat_required_variable} OR "${${_gsplat_required_variable}}" STREQUAL "")
        message(FATAL_ERROR "Compiler-cache launcher is missing ${_gsplat_required_variable}")
    endif()
endforeach()

set(_gsplat_first_compiler_argument -1)
math(EXPR _gsplat_last_argument "${CMAKE_ARGC} - 1")
foreach(_gsplat_argument_index RANGE 0 ${_gsplat_last_argument})
    if("${CMAKE_ARGV${_gsplat_argument_index}}" STREQUAL "--")
        math(EXPR _gsplat_first_compiler_argument "${_gsplat_argument_index} + 1")
        break()
    endif()
endforeach()

if(_gsplat_first_compiler_argument LESS 0 OR
   _gsplat_first_compiler_argument GREATER _gsplat_last_argument)
    message(FATAL_ERROR "Compiler-cache launcher did not receive a compiler command")
endif()

set(_gsplat_compiler_command "${GSPLAT_COMPILER_CACHE_PROGRAM}")
foreach(_gsplat_argument_index RANGE ${_gsplat_first_compiler_argument} ${_gsplat_last_argument})
    set(_gsplat_argument "${CMAKE_ARGV${_gsplat_argument_index}}")

    if(NOT _gsplat_argument MATCHES "^-D")
        string(REPLACE
            "${GSPLAT_COMPILER_CACHE_BINARY_ROOT}" "."
            _gsplat_argument "${_gsplat_argument}")
        string(REPLACE
            "${GSPLAT_COMPILER_CACHE_SOURCE_ROOT}" ".gsplat-cache-source"
            _gsplat_argument "${_gsplat_argument}")
    endif()

    string(REPLACE ";" "\\;" _gsplat_argument "${_gsplat_argument}")
    list(APPEND _gsplat_compiler_command "${_gsplat_argument}")
endforeach()

execute_process(
    COMMAND ${CMAKE_COMMAND} -E env SCCACHE_DIRECT=false ${_gsplat_compiler_command}
    WORKING_DIRECTORY "${GSPLAT_COMPILER_CACHE_BINARY_ROOT}"
    RESULT_VARIABLE _gsplat_compiler_result)

if(_gsplat_compiler_result MATCHES "^[0-9]+$")
    cmake_language(EXIT ${_gsplat_compiler_result})
endif()
message(FATAL_ERROR "Compiler-cache launcher failed: ${_gsplat_compiler_result}")
