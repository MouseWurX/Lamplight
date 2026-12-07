# Lamplight 0299 grow-load: the downloader that lets Lamplight load a brain while it arrives
set(TARGET llama-grow-get)
add_executable(${TARGET} grow-get.cpp)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
target_link_libraries(${TARGET} PRIVATE llama-common ggml cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
