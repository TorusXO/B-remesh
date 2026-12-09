cmake_minimum_required(VERSION 3.21)
project(FeatureRemesh LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Qt6 REQUIRED COMPONENTS Widgets)
add_library(BRemeshField SHARED
    source_walk.cpp direction_field.cpp direction_field.h
    surface_proxy.cpp third_party/meshoptimizer/simplifier.cpp)
set_target_properties(BRemeshField PROPERTIES PREFIX "")
target_compile_definitions(BRemeshField PRIVATE BREMESH_FIELD_BUILD)
if(MINGW)
    target_link_options(BRemeshField PRIVATE -static)
endif()
qt_add_executable(FeatureRemesh main.cpp mesh.cpp surface_directions.cpp refine.cpp recover.cpp mesh.h)
set_target_properties(FeatureRemesh PROPERTIES OUTPUT_NAME "B-remesh")
target_link_libraries(FeatureRemesh PRIVATE Qt6::Widgets BRemeshField)
add_custom_command(TARGET BRemeshField POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/meshoptimizer/LICENSE.md"
    "$<TARGET_FILE_DIR:BRemeshField>/meshoptimizer-LICENSE.txt")
add_custom_command(TARGET FeatureRemesh POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/beveled-housing.obj" "${CMAKE_CURRENT_SOURCE_DIR}/beveled-housing.mtl" "$<TARGET_FILE_DIR:FeatureRemesh>")
include(guided.cmake)
