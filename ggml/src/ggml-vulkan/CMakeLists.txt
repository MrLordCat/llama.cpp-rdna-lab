cmake_minimum_required(VERSION 3.19)
cmake_policy(SET CMP0114 NEW)
cmake_policy(SET CMP0116 NEW)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

find_package(Vulkan COMPONENTS glslc REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# FindVulkan does not expose spirv-as as a component (only glslc/glslangValidator),
# so locate it next to glslc in the Vulkan SDK.
if (NOT Vulkan_SPIRV_AS_EXECUTABLE)
    find_program(Vulkan_SPIRV_AS_EXECUTABLE NAMES spirv-as HINTS "${Vulkan_GLSLC_EXECUTABLE}/..")
endif()
if (NOT Vulkan_SPIRV_AS_EXECUTABLE)
    message(WARNING "spirv-as not found: fp8 FA kernel (fp8_fa_cm1.spvasm) will not be built")
endif()
find_program(Vulkan_SPIRV_DIS_EXECUTABLE NAMES spirv-dis HINTS "${Vulkan_GLSLC_EXECUTABLE}/..")
find_program(Vulkan_SPIRV_VAL_EXECUTABLE NAMES spirv-val HINTS "${Vulkan_GLSLC_EXECUTABLE}/..")
if (NOT Vulkan_SPIRV_AS_EXECUTABLE OR NOT Vulkan_SPIRV_DIS_EXECUTABLE OR NOT Vulkan_SPIRV_VAL_EXECUTABLE)
    message(FATAL_ERROR "D096 fp8 FA P2 requires spirv-as, spirv-dis and spirv-val")
endif()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Parallel build object files
    add_definitions(/MP)
endif()

function(detect_host_compiler)
    if (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        find_program(HOST_C_COMPILER NAMES cl gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES cl g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    else()
        find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    endif()
    set(HOST_C_COMPILER "${HOST_C_COMPILER}" PARENT_SCOPE)
    set(HOST_CXX_COMPILER "${HOST_CXX_COMPILER}" PARENT_SCOPE)
endfunction()

# Function to test shader extension support
# Parameters:
#  EXTENSION_NAME - Name of the extension to test (e.g., "GL_EXT_integer_dot_product")
#  TEST_SHADER_FILE - Path to the test shader file
#  RESULT_VARIABLE - Name of the variable to set (ON/OFF) based on test result
function(test_shader_extension_support EXTENSION_NAME TEST_SHADER_FILE RESULT_VARIABLE)
    execute_process(
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} -o - -fshader-stage=compute --target-env=vulkan1.3 "${TEST_SHADER_FILE}"
        OUTPUT_VARIABLE glslc_output
        ERROR_VARIABLE glslc_error
    )

    if (${glslc_error} MATCHES ".*extension not supported: ${EXTENSION_NAME}.*")
        message(STATUS "${EXTENSION_NAME} not supported by glslc")
        set(${RESULT_VARIABLE} OFF PARENT_SCOPE)
    else()
        message(STATUS "${EXTENSION_NAME} supported by glslc")
        set(${RESULT_VARIABLE} ON PARENT_SCOPE)
        add_compile_definitions(${RESULT_VARIABLE})

        # Ensure the extension support is forwarded to vulkan-shaders-gen
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -D${RESULT_VARIABLE}=ON)
        set(VULKAN_SHADER_GEN_CMAKE_ARGS "${VULKAN_SHADER_GEN_CMAKE_ARGS}" PARENT_SCOPE)
    endif()
endfunction()

if (Vulkan_FOUND)
    message(STATUS "Vulkan found")

    set(GGML_VULKAN_RUNTIME_MODULES
        runtime/vk_common.inc
        runtime/vk_pipeline.inc
        runtime/vk_shaders.inc
        runtime/vk_device.inc
        runtime/vk_transfer.inc
        runtime/vk_dispatch.inc
        runtime/vk_op_pipeline.inc
        runtime/vk_ops.inc
        runtime/vk_tests.inc
        runtime/vk_graph.inc
        runtime/vk_backend_buffers.inc
        runtime/vk_backend_execution.inc
        runtime/vk_backend_registry.inc
        runtime/vk_device_helpers.inc
        runtime/vk_checks.inc
    )
    set_source_files_properties(${GGML_VULKAN_RUNTIME_MODULES} PROPERTIES HEADER_FILE_ONLY TRUE)

    ggml_add_backend_library(ggml-vulkan
                             ggml-vulkan.cpp
                             ../../include/ggml-vulkan.h
                             ${GGML_VULKAN_RUNTIME_MODULES}
                            )

    # Local fork: ggml-vulkan.cpp includes every runtime module, so it is one translation unit and GCC
    # optimizes it on a single core (~50 s, ~90% of it in "opt and generate"). With LTO the compile step
    # only parses (~12 s) and the code generation runs at link time in parallel partitions on all cores.
    # Only this target is built with LTO; GGML_VULKAN_LTO=OFF restores the plain build.
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        option(GGML_VULKAN_LTO "ggml-vulkan: parallel code generation through LTO (GCC)" ON)
    else()
        option(GGML_VULKAN_LTO "ggml-vulkan: parallel code generation through LTO (GCC)" OFF)
    endif()
    if (GGML_VULKAN_LTO AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        cmake_host_system_information(RESULT _ggml_vk_lto_jobs QUERY NUMBER_OF_LOGICAL_CORES)
        target_compile_options(ggml-vulkan PRIVATE -flto=${_ggml_vk_lto_jobs} -fno-fat-lto-objects)
        target_link_options(ggml-vulkan PUBLIC -flto=${_ggml_vk_lto_jobs})
        # lto-wrapper runs the parallel LTRANS jobs through make (MAKE or "make" on PATH); without one it
        # falls back to serial code generation. MinGW toolchains ship mingw32-make.
        if (NOT DEFINED ENV{MAKE})
            get_filename_component(_ggml_vk_cxx_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
            find_program(GGML_VULKAN_LTO_MAKE NAMES make mingw32-make gmake HINTS "${_ggml_vk_cxx_dir}")
            if (GGML_VULKAN_LTO_MAKE)
                set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK "\"${CMAKE_COMMAND}\" -E env MAKE=${GGML_VULKAN_LTO_MAKE}")
            else()
                message(WARNING "ggml-vulkan: no make found, LTO code generation will run serially")
            endif()
        endif()
        # the archive index must list the LTO symbols: use the gcc-ar/gcc-ranlib wrappers (plugin) here
        if (CMAKE_CXX_COMPILER_AR AND CMAKE_CXX_COMPILER_RANLIB)
            set(CMAKE_CXX_ARCHIVE_CREATE "\"${CMAKE_CXX_COMPILER_AR}\" qc <TARGET> <LINK_FLAGS> <OBJECTS>")
            set(CMAKE_CXX_ARCHIVE_APPEND "\"${CMAKE_CXX_COMPILER_AR}\" q <TARGET> <LINK_FLAGS> <OBJECTS>")
            set(CMAKE_CXX_ARCHIVE_FINISH "\"${CMAKE_CXX_COMPILER_RANLIB}\" <TARGET>")
        endif()
        message(STATUS "ggml-vulkan: LTO with ${_ggml_vk_lto_jobs} parallel code generation jobs")
    endif()

    set(VULKAN_SHADER_GEN_CMAKE_ARGS "")

    # Test all shader extensions
    test_shader_extension_support(
        "GL_KHR_cooperative_matrix"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat.comp"
        "GGML_VULKAN_COOPMAT_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_cooperative_matrix_maintenance1"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat_maintenance1.comp"
        "GGML_VULKAN_COOPMAT_MAINTENANCE1_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_NV_cooperative_matrix2"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2.comp"
        "GGML_VULKAN_COOPMAT2_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_integer_dot_product"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/integer_dot.comp"
        "GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_bfloat16"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/bfloat16.comp"
        "GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT"
    )

    target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan)
    target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

    # Workaround to the "can't dereference invalidated vector iterator" bug in clang-cl debug build
    # Possibly relevant: https://stackoverflow.com/questions/74748276/visual-studio-no-displays-the-correct-length-of-stdvector
    if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_definitions(_ITERATOR_DEBUG_LEVEL=0)
    endif()

    if (GGML_VULKAN_CHECK_RESULTS)
        add_compile_definitions(GGML_VULKAN_CHECK_RESULTS)
    endif()

    if (GGML_VULKAN_DEBUG)
        add_compile_definitions(GGML_VULKAN_DEBUG)
    endif()

    if (GGML_VULKAN_MEMORY_DEBUG)
        add_compile_definitions(GGML_VULKAN_MEMORY_DEBUG)
    endif()

    if (GGML_VULKAN_SHADER_DEBUG_INFO)
        add_compile_definitions(GGML_VULKAN_SHADER_DEBUG_INFO)
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DGGML_VULKAN_SHADER_DEBUG_INFO=ON)
    endif()

    if (GGML_VULKAN_VALIDATE)
        add_compile_definitions(GGML_VULKAN_VALIDATE)
    endif()

    if (GGML_VULKAN_RUN_TESTS)
        add_compile_definitions(GGML_VULKAN_RUN_TESTS)
    endif()

    # Set up toolchain for host compilation whether cross-compiling or not
    if (CMAKE_CROSSCOMPILING)
        if (GGML_VULKAN_SHADERS_GEN_TOOLCHAIN)
            set(HOST_CMAKE_TOOLCHAIN_FILE ${GGML_VULKAN_SHADERS_GEN_TOOLCHAIN})
        else()
            detect_host_compiler()
            if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
                message(FATAL_ERROR "Host compiler not found")
            else()
                message(STATUS "Host compiler: ${HOST_C_COMPILER} ${HOST_CXX_COMPILER}")
            endif()
            configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/host-toolchain.cmake.in ${CMAKE_BINARY_DIR}/host-toolchain.cmake @ONLY)
            set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_BINARY_DIR}/host-toolchain.cmake)
        endif()
    else()
        # For non-cross-compiling, use empty toolchain (use host compiler)
        set(HOST_CMAKE_TOOLCHAIN_FILE "")
    endif()

    include(ExternalProject)

    if (CMAKE_CROSSCOMPILING)
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE})
        message(STATUS "vulkan-shaders-gen toolchain file: ${HOST_CMAKE_TOOLCHAIN_FILE}")
    endif()

    ExternalProject_Add(
        vulkan-shaders-gen
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders
        CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/$<CONFIG>
                   -DCMAKE_INSTALL_BINDIR=.
                   -DCMAKE_BUILD_TYPE=$<CONFIG>
                   ${VULKAN_SHADER_GEN_CMAKE_ARGS}

        BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
        BUILD_ALWAYS  TRUE

        # NOTE: When DESTDIR is set using Makefile generators and
        # "make install" triggers the build step, vulkan-shaders-gen
        # would be installed into the DESTDIR prefix, so it is unset
        # to ensure that does not happen.

        INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                        ${CMAKE_COMMAND} --install . --config $<CONFIG>
    )

    set (_ggml_vk_host_suffix $<IF:$<STREQUAL:${CMAKE_HOST_SYSTEM_NAME},Windows>,.exe,>)
    set (_ggml_vk_genshaders_dir "${CMAKE_BINARY_DIR}/$<CONFIG>")
    set (_ggml_vk_genshaders_cmd "${_ggml_vk_genshaders_dir}/vulkan-shaders-gen${_ggml_vk_host_suffix}")
    set (_ggml_vk_header     "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shaders.hpp")
    set (_ggml_vk_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders")
    set (_ggml_vk_output_dir "${CMAKE_CURRENT_BINARY_DIR}/vulkan-shaders.spv")

    file(GLOB _ggml_vk_shader_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.comp")

    # Because external projects do not provide source-level tracking,
    # the vulkan-shaders-gen sources need to be explicitly added to
    # ensure that changes will cascade into shader re-generation.

    file(GLOB _ggml_vk_shaders_gen_sources
              CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.cpp"
                                "${_ggml_vk_input_dir}/*.h"
                                "${_ggml_vk_input_dir}/*.glsl")

    add_custom_command(
        OUTPUT ${_ggml_vk_header}
        COMMAND ${_ggml_vk_genshaders_cmd}
            --python     ${Python3_EXECUTABLE}
            --spirv-as   ${Vulkan_SPIRV_AS_EXECUTABLE}
            --spirv-dis  ${Vulkan_SPIRV_DIS_EXECUTABLE}
            --spirv-val  ${Vulkan_SPIRV_VAL_EXECUTABLE}
            --output-dir ${_ggml_vk_output_dir}
            --target-hpp ${_ggml_vk_header}
        DEPENDS ${_ggml_vk_shaders_gen_sources}
                vulkan-shaders-gen
        COMMENT "Generate vulkan shaders header"
    )
    target_sources(ggml-vulkan PRIVATE ${_ggml_vk_header})

    foreach (file_full ${_ggml_vk_shader_files})
        get_filename_component(file ${file_full} NAME)
        set (_ggml_vk_target_cpp "${CMAKE_CURRENT_BINARY_DIR}/${file}.cpp")

        add_custom_command(
            OUTPUT  ${_ggml_vk_target_cpp}
            DEPFILE ${_ggml_vk_target_cpp}.d
            COMMAND ${_ggml_vk_genshaders_cmd}
                --glslc      ${Vulkan_GLSLC_EXECUTABLE}
                --python     ${Python3_EXECUTABLE}
                --spirv-as   ${Vulkan_SPIRV_AS_EXECUTABLE}
                --spirv-dis  ${Vulkan_SPIRV_DIS_EXECUTABLE}
                --spirv-val  ${Vulkan_SPIRV_VAL_EXECUTABLE}
                --fp8-fa-transform ${CMAKE_SOURCE_DIR}/scripts/research/d096_fp8_fa_spirv_transform.py
                --source     ${file_full}
                --output-dir ${_ggml_vk_output_dir}
                --target-hpp ${_ggml_vk_header}
                --target-cpp ${_ggml_vk_target_cpp}
            DEPENDS ${file_full}
                    ${_ggml_vk_shaders_gen_sources}
                    vulkan-shaders-gen
            COMMENT "Generate vulkan shaders for ${file}"
        )
        target_sources(ggml-vulkan PRIVATE ${_ggml_vk_target_cpp})
    endforeach()

    # Hand-written SPIR-V assembly shaders (fp8 FA kernel): assembled with spirv-as
    file(GLOB _ggml_vk_spvasm_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.spvasm")

    foreach (file_full ${_ggml_vk_spvasm_files})
        if (NOT Vulkan_SPIRV_AS_EXECUTABLE)
            break()
        endif()
        get_filename_component(file ${file_full} NAME)
        set (_ggml_vk_target_cpp "${CMAKE_CURRENT_BINARY_DIR}/${file}.cpp")

        add_custom_command(
            OUTPUT  ${_ggml_vk_target_cpp}
            COMMAND ${_ggml_vk_genshaders_cmd}
                --glslc      ${Vulkan_GLSLC_EXECUTABLE}
                --spirv-as   ${Vulkan_SPIRV_AS_EXECUTABLE}
                --python     ${Python3_EXECUTABLE}
                --spirv-dis  ${Vulkan_SPIRV_DIS_EXECUTABLE}
                --spirv-val  ${Vulkan_SPIRV_VAL_EXECUTABLE}
                --fp8-fa-transform ${CMAKE_SOURCE_DIR}/scripts/research/d096_fp8_fa_spirv_transform.py
                --source     ${file_full}
                --output-dir ${_ggml_vk_output_dir}
                --target-hpp ${_ggml_vk_header}
                --target-cpp ${_ggml_vk_target_cpp}
            DEPENDS ${file_full}
                    ${_ggml_vk_shaders_gen_sources}
                    vulkan-shaders-gen
            COMMENT "Generate vulkan shaders for ${file}"
        )
        target_sources(ggml-vulkan PRIVATE ${_ggml_vk_target_cpp})
    endforeach()

else()
    message(WARNING "Vulkan not found")
endif()
