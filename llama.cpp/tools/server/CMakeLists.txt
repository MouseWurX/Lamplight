include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# Lamplight 0272: FLYX's document readers (enwove/flyx, Apache-2.0; flyx/README.lamplight.md), built as C++20
add_library(flyx-document STATIC
    flyx/core/document/document.cpp
    flyx/core/document/inflate.cpp
    flyx/core/document/ooxml.cpp
    flyx/core/document/pdf.cpp
    flyx/core/document/pdf_glyphs.cpp
    flyx/core/document/xml.cpp
    flyx/core/document/zip.cpp
)
target_include_directories(flyx-document PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/flyx)
target_compile_features(flyx-document PRIVATE cxx_std_20)
target_link_libraries(flyx-document PRIVATE vendor::hash ${CMAKE_THREAD_LIBS_INIT})
if (BUILD_SHARED_LIBS)
    set_target_properties(flyx-document PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-documents.cpp
    server-guppi.cpp
    server-guppi.h
    server-documents.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash) # Lamplight 0268: session keys are SHA-256 digests
target_link_libraries(${TARGET} PRIVATE flyx-document) # Lamplight 0272

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
