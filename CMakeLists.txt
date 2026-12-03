cmake_minimum_required(VERSION 3.21)
project(keel_hdf5 VERSION 1.2.1 LANGUAGES CXX)

option(KEEL_HDF5_WITH_HIGHWAY "Enable Google Highway SIMD acceleration in keel_hdf5" ON)
option(KEEL_HDF5_NO_EXCEPTIONS_RTTI "Compile keel_hdf5 without C++ exceptions and RTTI" OFF)
option(KEEL_HDF5_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in keel_hdf5" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_HDF5_BUILD_TESTS "Build keel_hdf5 unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_HDF5_BUILD_BENCHMARKS "Build keel_hdf5 streaming and throughput benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_HDF5_UNITY_BUILD "Compile keel_hdf5 with CMake UNITY_BUILD enabled" OFF)

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    endif()
    if(KEEL_HDF5_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        4083137de49183ec5ba9893490fcb6911f28702d
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::compress)
    find_package(keel_compress QUIET CONFIG)
    if(TARGET keel::keel_compress AND NOT TARGET keel::compress)
        add_library(keel::compress ALIAS keel::keel_compress)
    endif()
endif()
if(NOT TARGET keel::compress)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../compress/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_COMPRESS)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_COMPRESS "${CMAKE_CURRENT_SOURCE_DIR}/../compress" CACHE PATH "Local keel_compress checkout")
    endif()
    if(KEEL_HDF5_NO_EXCEPTIONS_RTTI)
        set(KEEL_COMPRESS_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel_compress
        GIT_REPOSITORY https://github.com/keelcpp/compress.git
        GIT_TAG        772036858eb3552b03eb44b9b25f69e269ad0c09
    )
    FetchContent_MakeAvailable(keel_compress)
endif()

if(KEEL_HDF5_WITH_HIGHWAY)
    if(NOT TARGET hwy)
        find_package(hwy QUIET CONFIG)
        if(TARGET hwy::hwy AND NOT TARGET hwy)
            add_library(hwy ALIAS hwy::hwy)
        endif()
    endif()
    if(NOT TARGET hwy)
        include(FetchContent)
        if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
            foreach(_hwy_cand
                "${CMAKE_CURRENT_SOURCE_DIR}/../compress/build/_deps/highway-src"
                "${CMAKE_CURRENT_SOURCE_DIR}/../image/build/_deps/highway-src"
                "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src"
                "${CMAKE_CURRENT_SOURCE_DIR}/../linalg/build/_deps/highway-src"
            )
                if(EXISTS "${_hwy_cand}/CMakeLists.txt")
                    set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${_hwy_cand}" CACHE PATH "Local Highway checkout")
                    break()
                endif()
            endforeach()
        endif()
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        set(_keel_hdf5_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
        set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        if(DEFINED _keel_hdf5_saved_warn_deprecated AND NOT "${_keel_hdf5_saved_warn_deprecated}" STREQUAL "")
            set(CMAKE_WARN_DEPRECATED "${_keel_hdf5_saved_warn_deprecated}" CACHE BOOL "" FORCE)
        endif()
    endif()
endif()

set(KEEL_HDF5_SOURCES
    src/checksum.cpp
    src/storage.cpp
    src/datatype.cpp
    src/dataspace.cpp
    src/property.cpp
    src/filter_pipeline.cpp
    src/superblock.cpp
    src/type_codec.cpp
    src/heaps.cpp
    src/btree_v1.cpp
    src/btree_v2.cpp
    src/object_header.cpp
    src/chunk_index.cpp
    src/selection_iter.cpp
    src/msg_encode.cpp
    src/index_writer.cpp
    src/ext_array_writer.cpp
    src/writer_core.cpp
    src/file.cpp
    src/group.cpp
    src/dataset.cpp
    src/stream_writer.cpp
    src/attribute.cpp
    src/reference.cpp
)
if(KEEL_HDF5_WITH_HIGHWAY)
    list(APPEND KEEL_HDF5_SOURCES src/hdf5_highway.cpp)
    set_source_files_properties(src/hdf5_highway.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
endif()

add_library(keel_hdf5 STATIC ${KEEL_HDF5_SOURCES})
add_library(keel::hdf5 ALIAS keel_hdf5)

target_link_libraries(keel_hdf5
    PUBLIC keel::keel
    PRIVATE keel::compress
)
if(KEEL_HDF5_WITH_HIGHWAY)
    target_link_libraries(keel_hdf5 PRIVATE hwy)
    target_compile_definitions(keel_hdf5 PRIVATE KEEL_HDF5_WITH_HIGHWAY=1)
    get_target_property(_keel_hdf5_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
    if(_keel_hdf5_hwy_inc)
        target_include_directories(keel_hdf5 SYSTEM PRIVATE ${_keel_hdf5_hwy_inc})
    endif()
endif()

target_compile_features(keel_hdf5 PUBLIC cxx_std_20)
set_target_properties(keel_hdf5 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
if(KEEL_HDF5_UNITY_BUILD)
    set_target_properties(keel_hdf5 PROPERTIES UNITY_BUILD ON)
endif()

target_include_directories(keel_hdf5
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    if(KEEL_HDF5_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(keel_hdf5 PUBLIC /EHs-c- /GR-)
        target_compile_definitions(keel_hdf5 PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(KEEL_HDF5_NO_EXCEPTIONS_RTTI)
        target_compile_options(keel_hdf5 PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(KEEL_HDF5_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(keel_hdf5
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    ALLOW_STDEXCEPT OFF
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ALLOWED_ANGLE_PREFIXES "hwy/"
    STANDALONE_HEADERS ${KEEL_HDF5_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${KEEL_HDF5_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS keel_hdf5 EXPORT keel_hdf5Targets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/keel DESTINATION include)
install(EXPORT keel_hdf5Targets
    FILE keel_hdf5Targets.cmake
    NAMESPACE keel::
    DESTINATION lib/cmake/keel_hdf5
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keel_hdf5Config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_hdf5Config.cmake"
    INSTALL_DESTINATION lib/cmake/keel_hdf5
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/keel_hdf5ConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/keel_hdf5Config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_hdf5ConfigVersion.cmake"
    DESTINATION lib/cmake/keel_hdf5
)

if(KEEL_HDF5_BUILD_TESTS)
    add_executable(test_hdf5_core tests/test_hdf5_core.cpp)
    target_include_directories(test_hdf5_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_hdf5_core PRIVATE keel::hdf5)
    keel_enforce_guidelines(test_hdf5_core
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_HDF5_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_hdf5_core COMMAND test_hdf5_core)

    add_executable(test_hdf5_read tests/test_hdf5_read.cpp)
    target_include_directories(test_hdf5_read PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_hdf5_read PRIVATE keel::hdf5)
    keel_enforce_guidelines(test_hdf5_read
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_HDF5_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_hdf5_read COMMAND test_hdf5_read)

    add_executable(test_hdf5_write tests/test_hdf5_write.cpp)
    target_include_directories(test_hdf5_write PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_hdf5_write PRIVATE keel::hdf5)
    keel_enforce_guidelines(test_hdf5_write
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_HDF5_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_hdf5_write COMMAND test_hdf5_write)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()

if(KEEL_HDF5_BUILD_BENCHMARKS)
    add_executable(bench_hdf5_stream benchmarks/bench_hdf5_stream.cpp)
    target_link_libraries(bench_hdf5_stream PRIVATE keel::hdf5)
    keel_enforce_guidelines(bench_hdf5_stream
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_HDF5_WARNINGS_AS_ERRORS}
    )
endif()
