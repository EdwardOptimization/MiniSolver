if(NOT DEFINED SOURCE_DIR OR NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "SOURCE_DIR and OUTPUT_FILE are required")
endif()

execute_process(
    COMMAND git -C "${SOURCE_DIR}" rev-parse HEAD
    RESULT_VARIABLE git_commit_result
    OUTPUT_VARIABLE git_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT git_commit_result EQUAL 0)
    set(git_commit "unknown")
endif()

execute_process(
    COMMAND git -C "${SOURCE_DIR}" status --porcelain --untracked-files=no
    RESULT_VARIABLE git_status_result
    OUTPUT_VARIABLE git_status
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(git_status_result EQUAL 0 AND git_status STREQUAL "")
    set(git_dirty "false")
else()
    set(git_dirty "true")
endif()

get_filename_component(output_dir "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${output_dir}")
set(temp_file "${OUTPUT_FILE}.tmp")
file(WRITE "${temp_file}"
    "#pragma once\n\n"
    "namespace minisolver::benchmark {\n"
    "inline constexpr const char* source_commit = \"${git_commit}\";\n"
    "inline constexpr bool source_dirty = ${git_dirty};\n"
    "}\n"
)
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${temp_file}" "${OUTPUT_FILE}")
file(REMOVE "${temp_file}")
