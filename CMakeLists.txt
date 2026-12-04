cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

if (NOT WIN32)
    message(FATAL_ERROR "Osiris strictly targets Windows 64-bit (Win64).")
endif()

option(OSIRIS_AUTO_INSTALL "Automatically install built .geode into active Geode mods folder" OFF)

# Resolve target Geode SDK path (allows building 2.2081 on Geode v5 and 2.2091 on Geode v6)
if (NOT DEFINED OSIRIS_GEODE_SDK OR "${OSIRIS_GEODE_SDK}" STREQUAL "")
    if (DEFINED ENV{GEODE_SDK})
        file(TO_CMAKE_PATH "$ENV{GEODE_SDK}" OSIRIS_GEODE_SDK)
    else()
        message(FATAL_ERROR "Neither OSIRIS_GEODE_SDK nor ENV{GEODE_SDK} is set!")
    endif()
endif()

if (NOT EXISTS "${OSIRIS_GEODE_SDK}/VERSION")
    message(FATAL_ERROR "Invalid Geode SDK directory (missing VERSION): ${OSIRIS_GEODE_SDK}")
endif()

file(READ "${OSIRIS_GEODE_SDK}/VERSION" OSIRIS_GEODE_VERSION_RAW)
string(STRIP "${OSIRIS_GEODE_VERSION_RAW}" OSIRIS_GEODE_VERSION)

if (NOT DEFINED OSIRIS_GD_WIN_VERSION OR "${OSIRIS_GD_WIN_VERSION}" STREQUAL "")
    if ("${OSIRIS_GEODE_VERSION}" VERSION_LESS "6.0.0")
        set(OSIRIS_GD_WIN_VERSION "2.2081")
    else()
        if (DEFINED GEODE_GD_VERSION)
            set(OSIRIS_GD_WIN_VERSION "${GEODE_GD_VERSION}")
        else()
            set(OSIRIS_GD_WIN_VERSION "2.2091")
        endif()
    endif()
endif()

string(REPLACE "." "" OSIRIS_GD_COMP_NUM "${OSIRIS_GD_WIN_VERSION}")

# Set Geode's target GD version before add_subdirectory
set(GEODE_GD_VERSION "${OSIRIS_GD_WIN_VERSION}" CACHE INTERNAL "Geode GD Version" FORCE)
set(GEODE_COMP_GD_VERSION "${OSIRIS_GD_COMP_NUM}" CACHE INTERNAL "Geode Comparable GD Version" FORCE)

# Generate per-preset mod.json inside the build directory and mirror to source
# root prior to Geode SDK inspection; a dependency before ${PROJECT_NAME}_PACKAGE
# also refreshes root mod.json during standalone `cmake --build --preset ...`.
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/mod.json.in"
    "${CMAKE_CURRENT_BINARY_DIR}/mod.json"
    @ONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/mod.json.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/mod.json"
    @ONLY
)

project(Osiris VERSION 0.1.0 LANGUAGES CXX C)

set(OSIRIS_SOURCES
    src/main.cpp
    src/config/OsirisConfig.cpp
    src/gpu/AtlasStreamOptimizer.cpp
    src/gpu/GpuQuadCuller.cpp
    src/hooks/AtlasUploadHook.cpp
    src/hooks/BatchDrawHook.cpp
    src/hooks/DrawNodeHook.cpp
    src/hooks/ParticleHook.cpp
    src/hooks/PlayLayerHooks.cpp
    src/hooks/TriggerGroupHook.cpp
    src/hooks/VisibilityHook.cpp
)

add_library(${PROJECT_NAME} SHARED ${OSIRIS_SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
)

if (MSVC)
    string(REPLACE "/Ob1" "/Ob2" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
    string(REPLACE "/Ob1" "/Ob2" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
    target_compile_options(${PROJECT_NAME} PRIVATE
        /W4
        /wd4100
        /wd4201
        /wd4324
        /Zc:__cplusplus
        /EHsc
        $<$<CONFIG:Release,RelWithDebInfo>:/O2 /Ob2 /Oi /Ot>
    )
endif()

add_subdirectory("${OSIRIS_GEODE_SDK}" "${CMAKE_CURRENT_BINARY_DIR}/geode" EXCLUDE_FROM_ALL)

target_link_libraries(${PROJECT_NAME}
    opengl32
)

if (OSIRIS_AUTO_INSTALL)
    setup_geode_mod(${PROJECT_NAME})
else()
    setup_geode_mod(${PROJECT_NAME} DONT_INSTALL)
endif()

add_custom_target(${PROJECT_NAME}_SYNC_MOD_JSON
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_BINARY_DIR}/mod.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/mod.json"
    COMMENT "Syncing preset mod.json (${OSIRIS_GD_WIN_VERSION})"
)
add_dependencies(${PROJECT_NAME}_PACKAGE ${PROJECT_NAME}_SYNC_MOD_JSON)

# Copy versioned .geode package to dist/ so 2.2081 and 2.2091 artifacts coexist cleanly
set(OSIRIS_DIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/dist")
set(OSIRIS_VERSIONED_GEODE "${OSIRIS_DIST_DIR}/jk.osiris-gd${OSIRIS_GD_WIN_VERSION}.geode")

add_custom_target(${PROJECT_NAME}_DIST ALL
    DEPENDS ${PROJECT_NAME}_PACKAGE
    COMMAND ${CMAKE_COMMAND} -E make_directory "${OSIRIS_DIST_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_BINARY_DIR}/jk.osiris.geode"
        "${OSIRIS_VERSIONED_GEODE}"
    COMMENT "Copying artifact -> ${OSIRIS_VERSIONED_GEODE}"
)
