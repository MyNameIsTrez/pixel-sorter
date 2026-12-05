cmake_minimum_required(VERSION 3.18)
project(pixel-sorter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS "-Wall -Wextra -Werror -Wpedantic -Wfatal-errors")
set(CMAKE_CXX_FLAGS_RELEASE "-g -DNDEBUG -Ofast -march=native -fno-unsafe-math-optimizations") # Dividing by multiplying with a reciprocal made the output depend on how the code happened to compile

# Profile-guided optimization: "generate" builds an instrumented binary that records a profile
# in PIXEL_SORTER_PGO_DIR when run, and "use" builds with that profile; see tools/pgo.sh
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
add_library(cpu_kernels STATIC src/cpu/cpu_sort.cpp src/score.cpp)
find_package(OpenMP REQUIRED)
target_link_libraries(cpu_kernels PUBLIC core OpenMP::OpenMP_CXX)

add_library(cpu_sorter STATIC src/cpu/cpu_sorter.cpp)
target_link_libraries(cpu_sorter PUBLIC cpu_kernels)

add_executable(pixel-sorter src/cpu/main.cpp)
target_link_libraries(pixel-sorter PRIVATE cpu_sorter)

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
	# The last flag catches accidental double precision, which is very slow on the GPU
	set(CMAKE_CUDA_FLAGS "--Werror all-warnings -Xcompiler=-Wall,-Wextra --ptxas-options=-Werror,--warn-on-double-precision-use")

	add_library(cuda_sorter STATIC src/cuda/cuda_sorter.cu src/cuda/blur_sorter.cu)
	find_package(CUDAToolkit REQUIRED)
	target_link_libraries(cuda_sorter PUBLIC core CUDA::cufft)

	add_executable(pixel-sorter-cuda src/cuda/main.cpp)
	add_executable(pixel-grain src/cuda/grain.cu)
	target_link_libraries(pixel-grain PRIVATE core CUDA::cudart)
	target_link_libraries(pixel-sorter-cuda PRIVATE cuda_sorter)
else()
	message(STATUS "No CUDA compiler found, so pixel-sorter-cuda won't be built")
endif()

# The converter between PNG and the .npy format
find_package(PNG REQUIRED)
add_executable(pixel-convert src/convert/main.cpp)
target_include_directories(pixel-convert PRIVATE src)
target_link_libraries(pixel-convert PRIVATE core PNG::PNG)

# The live camera demo is only built when OpenCV, which it uses for the camera and the window, is installed
find_package(OpenCV QUIET COMPONENTS core imgproc videoio highgui)
if(OpenCV_FOUND)
	add_executable(pixel-sorter-demo src/demo/main.cpp)
	target_include_directories(pixel-sorter-demo PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(pixel-sorter-demo PRIVATE cpu_sorter ${OpenCV_LIBS})
	if(TARGET cuda_sorter)
		target_compile_definitions(pixel-sorter-demo PRIVATE PIXEL_SORTER_HAS_CUDA)
		target_link_libraries(pixel-sorter-demo PRIVATE cuda_sorter)
	endif()
else()
	message(STATUS "OpenCV not found, so pixel-sorter-demo won't be built")
endif()
