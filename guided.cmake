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
if(OpenMP_CXX_FOUND)
    set(parallel_sources adjacent-matrix hierarchy parametrizer-mesh parametrizer-scale)
    foreach(source IN LISTS parallel_sources)
        set_source_files_properties("${qsrc}/${source}.cpp" PROPERTIES COMPILE_DEFINITIONS WITH_OMP)
    endforeach()

    # Keep shared constraint-map access serial. The other optimizer loops write
    # separate columns or process one independent graph color at a time.
    # Generate the adapted file in the build tree so the pinned checkout stays clean.
    set(optimizer "${qsrc}/optimizer.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${optimizer}")
    file(READ "${optimizer}" optimizer_code)
    string(REPLACE "\r\n" "\n" optimizer_code "${optimizer_code}")
    set(omp_loop "#ifdef WITH_OMP\n#pragma omp parallel for\n#endif\n")
    foreach(loop IN ITEMS "        for (int i = 0; i < O_compact.size(); ++i)"
                          "    for (int i = 0; i < num; ++i)")
        set(parallel_loop "${omp_loop}${loop}")
        string(FIND "${optimizer_code}" "${parallel_loop}" loop_index)
        if(loop_index EQUAL -1)
            message(FATAL_ERROR "Recheck QuadriFlow optimizer loops before enabling OpenMP")
        endif()
        string(REPLACE "${parallel_loop}" "${loop}" optimizer_code "${optimizer_code}")
    endforeach()
    string(REPLACE "#pragma omp parallel for\n#endif\n                for (int pi"
                   "#pragma omp parallel for if(p.size() >= 1024)\n#endif\n                for (int pi"
                   optimizer_code "${optimizer_code}")
    set(parallel_optimizer "${CMAKE_CURRENT_BINARY_DIR}/qflow-include/optimizer.cpp")
    file(CONFIGURE OUTPUT "${parallel_optimizer}" CONTENT "${optimizer_code}" @ONLY)
    list(REMOVE_ITEM qfiles "${optimizer}")
    list(APPEND qfiles "${parallel_optimizer}")
    set_source_files_properties("${parallel_optimizer}" PROPERTIES COMPILE_DEFINITIONS WITH_OMP)
endif()
add_executable(BRemeshGuided guided.cpp ${qfiles} "${lemon}/lemon/base.cc")
target_include_directories(BRemeshGuided PRIVATE "${qsrc}" "${lemon}"
    "${qflow_SOURCE_DIR}/3rd/pcg32" "${qflow_SOURCE_DIR}/3rd/pss"
    "${CMAKE_CURRENT_BINARY_DIR}/qflow-include" "${BREMESH_EIGEN_INCLUDE}" "${BREMESH_BOOST_INCLUDE}")
target_compile_definitions(BRemeshGuided PRIVATE _USE_MATH_DEFINES EIGEN_MPL2_ONLY)
if(OpenMP_CXX_FOUND)
    target_compile_definitions(BRemeshGuided PRIVATE EIGEN_DONT_PARALLELIZE)
    target_link_libraries(BRemeshGuided PRIVATE BRemeshOpenMP)
endif()
if(MINGW)
    target_link_options(BRemeshGuided PRIVATE -static)
endif()
add_custom_command(TARGET BRemeshGuided POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${qflow_SOURCE_DIR}/LICENSE.txt" "$<TARGET_FILE_DIR:BRemeshGuided>/QuadriFlow-LICENSE.txt")

if(MINGW)
    set_source_files_properties("${qsrc}/dedge.cpp" PROPERTIES COMPILE_OPTIONS "-include;intrin.h")
endif()
