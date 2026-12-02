cmake_minimum_required(VERSION 3.18)
project(pixel-sorter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS "-Wall -Wextra -Werror -Wpedantic -Wfatal-errors")
set(CMAKE_CXX_FLAGS_RELEASE "-g -DNDEBUG -Ofast -march=native")

# Profile-guided optimization: "generate" builds an instrumented binary that records a profile
# in PIXEL_SORTER_PGO_DIR when run, and "use" builds with that profile; see `make pgo`
set(PIXEL_SORTER_PGO "OFF" CACHE STRING "OFF, generate or use")
set(PIXEL_SORTER_PGO_DIR "${CMAKE_BINARY_DIR}/pgo" CACHE PATH "Where the PGO profile is stored")
if(PIXEL_SORTER_PGO STREQUAL "generate")
	add_compile_options(-fprofile-generate=${PIXEL_SORTER_PGO_DIR})
	add_link_options(-fprofile-generate=${PIXEL_SORTER_PGO_DIR})
elseif(PIXEL_SORTER_PGO STREQUAL "use")
	add_compile_options(-fprofile-use=${PIXEL_SORTER_PGO_DIR} -Wno-missing-profile)
endif()

# The binaries go directly into the build directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

find_package(ZLIB REQUIRED)

# Everything that all of the backends share
add_library(core STATIC
	src/args.cpp
	src/cnpy.cpp
	src/common.cpp
	src/run.cpp)
target_include_directories(core PUBLIC src)
target_link_libraries(core PUBLIC ZLIB::ZLIB)

# The CPU sorting kernels, which the judge reuses
add_library(cpu_kernels STATIC src/cpu/cpu_sort.cpp)
target_link_libraries(cpu_kernels PUBLIC core)

add_executable(pixel-sorter src/cpu/main.cpp src/cpu/cpu_sorter.cpp)
target_link_libraries(pixel-sorter PRIVATE cpu_kernels)

add_executable(judge src/judge/main.cpp)
target_link_libraries(judge PRIVATE cpu_kernels)

# The CUDA backend is only built when a CUDA compiler is installed
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
	if(NOT CMAKE_CUDA_ARCHITECTURES)
		# The GPU in this machine
		set(CMAKE_CUDA_ARCHITECTURES native)
	endif()
	enable_language(CUDA)
	set(CMAKE_CUDA_STANDARD 17)

	add_executable(pixel-sorter-cuda src/cuda/main.cpp src/cuda/cuda_sorter.cu)
	target_link_libraries(pixel-sorter-cuda PRIVATE core)
else()
	message(STATUS "No CUDA compiler found, so pixel-sorter-cuda won't be built")
endif()
