cmake_minimum_required(VERSION 3.21)

project(boresight
    VERSION 0.1.0
    DESCRIPTION "Camera intrinsics + camera-to-LiDAR extrinsic calibration toolkit"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type" FORCE)
endif()

option(BORESIGHT_BUILD_TESTS "Build boresight C++ unit tests" ON)
option(BORESIGHT_BUILD_PYTHON "Build the boresight._core pybind11 extension" ON)
set(BORESIGHT_SANITIZE "" CACHE STRING "Sanitizer to build with: thread|address")

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(cmake/CompilerWarnings.cmake)
include(cmake/Sanitizers.cmake)
boresight_enable_sanitizers()

# No version pin here: Ubuntu's libeigen3-dev (CI) ships 3.4.x, homebrew ships
# a newer major (5.x) with SameMajorVersion CMake compatibility, and the API
# surface this project uses (Matrix/Vector, JacobiSVD, geometry module) is
# stable across both.
find_package(Eigen3 REQUIRED NO_MODULE)

# ---------------------------------------------------------------------------
# boresight_core: the C++ math library (se3, homography, intrinsics/extrinsic
# solvers, metrics). No OpenCV dependency here on purpose -- classical corner
# detection / Canny / distance-transform stays in Python via OpenCV; this
# library is pure Eigen numerics so it stays easy to unit test in isolation.
#
# Sources are added incrementally as each module lands (matches the commit
# sequence); guarding with EXISTS keeps every commit buildable on its own.
# ---------------------------------------------------------------------------
set(BORESIGHT_CORE_SOURCES "")
foreach(src se3 homography intrinsics_solver extrinsic_solver metrics)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/${src}.cpp)
        list(APPEND BORESIGHT_CORE_SOURCES src/${src}.cpp)
    endif()
endforeach()

if(BORESIGHT_CORE_SOURCES)
    add_library(boresight_core ${BORESIGHT_CORE_SOURCES})
else()
    add_library(boresight_core INTERFACE)
endif()
add_library(boresight::core ALIAS boresight_core)

if(BORESIGHT_CORE_SOURCES)
    target_include_directories(boresight_core PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(boresight_core PUBLIC Eigen3::Eigen)
    boresight_set_warnings(boresight_core)
else()
    target_include_directories(boresight_core INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(boresight_core INTERFACE Eigen3::Eigen)
endif()

if(BORESIGHT_BUILD_TESTS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test/CMakeLists.txt)
    enable_testing()
    add_subdirectory(test)
endif()

if(BORESIGHT_BUILD_PYTHON AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/pybind_module.cpp)
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v2.13.6
    )
    FetchContent_MakeAvailable(pybind11)

    pybind11_add_module(_core src/bindings/pybind_module.cpp)
    target_link_libraries(_core PRIVATE boresight_core)
    target_compile_definitions(_core PRIVATE VERSION_INFO=${PROJECT_VERSION})
    install(TARGETS _core DESTINATION boresight)
endif()
