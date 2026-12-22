# teachercap: teacher top-K probabilities. Builds against a llama.cpp source checkout at tag b12815, with
# patches/llama.cpp-engramloop.diff applied if the GGUF holds a table. Nothing is written into the checkout.
#   cmake -B build -DLLAMA_SRC=/path/to/llama.cpp && cmake --build build --target teachercap
cmake_minimum_required(VERSION 3.16)
project(teachercap CXX C)
set(LLAMA_SRC "" CACHE PATH "llama.cpp source checkout (tag b12815)")
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_SRC} llama_build EXCLUDE_FROM_ALL)
add_executable(teachercap teachercap.cpp)
target_link_libraries(teachercap PRIVATE llama ggml)
target_compile_features(teachercap PRIVATE cxx_std_17)
