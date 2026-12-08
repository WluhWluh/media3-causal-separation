cmake_minimum_required(VERSION 3.22.1)
project(causal_separation_cpu_runtime LANGUAGES C CXX ASM)

# Keep CMake object paths safe on Windows even when nested as a submodule under a host repo.
set(CMAKE_OBJECT_PATH_MAX 384)
set(BS_TFC_TDF_BUILD_CLI OFF CACHE BOOL "" FORCE)
# Bind native JNI exports directly to the library's own package and class namespace so host apps
# need zero CMake/NDK/ProGuard configuration.
set(
  BS_TFC_TDF_JNI_PREFIX
  "Java_io_github_wluhwluh_separation_core_runtime_BsTfcTdfNativeSessionJni"
  CACHE STRING "" FORCE
)

add_subdirectory(
  "${CMAKE_CURRENT_LIST_DIR}/../../../../native/bs-tfc-tdf-cpu-runtime"
  r
)
