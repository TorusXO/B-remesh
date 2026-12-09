include(FetchContent)
FetchContent_Declare(qflow
    GIT_REPOSITORY https://github.com/hjwdzh/QuadriFlow.git
    GIT_TAG 810b7a0967c35b0dc85b4464e3835e26a756c967
    SOURCE_SUBDIR unused)
FetchContent_MakeAvailable(qflow)
find_path(BREMESH_EIGEN_INCLUDE Eigen/Dense PATH_SUFFIXES eigen3 REQUIRED)
find_path(BREMESH_BOOST_INCLUDE boost/graph/adjacency_list.hpp REQUIRED)
set(qsrc "${qflow_SOURCE_DIR}/src")
set(lemon "${qflow_SOURCE_DIR}/3rd/lemon-1.3.1")
set(LEMON_HAVE_LONG_LONG 1)
set(PROJECT_VERSION "1.3.1")
configure_file("${lemon}/lemon/config.h.in" "${CMAKE_CURRENT_BINARY_DIR}/qflow-include/lemon/config.h")
set(qfiles adjacent-matrix dedge hierarchy loader localsat merge-vertex optimizer
    parametrizer parametrizer-flip parametrizer-int parametrizer-mesh parametrizer-scale
    parametrizer-sing subdivide)
list(TRANSFORM qfiles PREPEND "${qsrc}/")
list(TRANSFORM qfiles APPEND ".cpp")
add_executable(BRemeshGuided guided.cpp ${qfiles} "${lemon}/lemon/base.cc")
target_include_directories(BRemeshGuided PRIVATE "${qsrc}" "${lemon}"
    "${qflow_SOURCE_DIR}/3rd/pcg32" "${qflow_SOURCE_DIR}/3rd/pss"
    "${CMAKE_CURRENT_BINARY_DIR}/qflow-include" "${BREMESH_EIGEN_INCLUDE}" "${BREMESH_BOOST_INCLUDE}")
target_compile_definitions(BRemeshGuided PRIVATE _USE_MATH_DEFINES EIGEN_MPL2_ONLY)
if(MINGW)
    target_link_options(BRemeshGuided PRIVATE -static)
endif()
add_custom_command(TARGET BRemeshGuided POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${qflow_SOURCE_DIR}/LICENSE.txt" "$<TARGET_FILE_DIR:BRemeshGuided>/QuadriFlow-LICENSE.txt")

if(MINGW)
    set_source_files_properties("${qsrc}/dedge.cpp" PROPERTIES COMPILE_OPTIONS "-include;intrin.h")
endif()
