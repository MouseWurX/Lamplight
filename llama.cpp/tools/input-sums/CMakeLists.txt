# Lamplight 0626 input-sums: x x^T of the inputs of every matrix, for a rounding step that needs them (lab only)
set(TARGET llama-input-sums)
add_executable(${TARGET} input-sums.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
