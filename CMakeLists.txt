cmake_minimum_required(VERSION 3.21)
project(keel_hdf5 VERSION 1.0.0 LANGUAGES CXX)

option(KEEL_HDF5_NO_EXCEPTIONS_RTTI "Compile keel_hdf5 without C++ exceptions and RTTI" OFF)
option(KEEL_HDF5_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in keel_hdf5" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_HDF5_BUILD_TESTS "Build keel_hdf5 unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})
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
        GIT_TAG        1ab4765c8c79f29ee2e705061829ead5deb243df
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
        GIT_TAG        b80efc94df345f1cd076358e970b770e6074c06d
    )
    FetchContent_MakeAvailable(keel_compress)
endif()

add_library(keel_hdf5 STATIC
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
    src/writer_core.cpp
    src/file.cpp
    src/group.cpp
    src/dataset.cpp
    src/attribute.cpp
    src/reference.cpp
)
add_library(keel::hdf5 ALIAS keel_hdf5)

target_link_libraries(keel_hdf5
    PUBLIC keel::keel
    PRIVATE keel::compress
)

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
