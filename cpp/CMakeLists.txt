cmake_minimum_required(VERSION 3.20)
project(streamer_native CXX)

# Python 側の ctypes が読む共有ライブラリ。C ABI だけを公開し、Python の ABI には依存しない。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)

add_library(streamer_native SHARED
  src/transport.cpp
  src/multigrid.cpp
  src/engine.cpp
)
target_include_directories(streamer_native PRIVATE src)
target_link_libraries(streamer_native PRIVATE OpenMP::OpenMP_CXX)
if(MSVC)
  # /fp:precise で Python（IEEE 倍精度）と同じ演算順の結果を保つ。FMA の自動縮約もしない。
  target_compile_options(streamer_native PRIVATE /O2 /fp:precise /W4 /utf-8)
else()
  target_compile_options(streamer_native PRIVATE -O3 -ffp-contract=off -Wall -Wextra)
endif()

# ビルド結果をパッケージ内へ置く（Release/Debug の構成名サブフォルダを作らない）。
set(NATIVE_OUT ${CMAKE_CURRENT_SOURCE_DIR}/../streamer_drift_diffusion/_native)
set_target_properties(streamer_native PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${NATIVE_OUT}
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${NATIVE_OUT}
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${NATIVE_OUT}
  LIBRARY_OUTPUT_DIRECTORY ${NATIVE_OUT}
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${NATIVE_OUT}
  LIBRARY_OUTPUT_DIRECTORY_DEBUG ${NATIVE_OUT}
)
