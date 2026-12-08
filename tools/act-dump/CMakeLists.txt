# Lamplight 0315 act-dump: the hidden state after every layer, for a list of prompts (lab only)
set(TARGET llama-act-dump)
add_executable(${TARGET} act-dump.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
