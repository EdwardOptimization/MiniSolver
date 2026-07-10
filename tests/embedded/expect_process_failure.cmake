if(NOT DEFINED PROGRAM OR NOT DEFINED CASE)
    message(FATAL_ERROR "PROGRAM and CASE are required")
endif()

execute_process(
    COMMAND "${PROGRAM}" "${CASE}"
    RESULT_VARIABLE result
    OUTPUT_QUIET
    ERROR_QUIET
)

if("${result}" STREQUAL "0")
    message(FATAL_ERROR "${CASE} constructor misuse returned success instead of failing fast")
endif()
