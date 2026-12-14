cmake_minimum_required(VERSION 3.23)
project(chum C)

# Set C standard to C23 for modern features (bool, nullptr, etc.)
set(CMAKE_C_STANDARD 11)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_C_STANDARD_REQUIRED ON)
add_compile_options(-g -Wall -Wextra -pedantic -Werror -O3
   -Wno-unused-function -Wno-unused-parameter -Wno-newline-eof -Wno-strict-prototypes
   -Wno-error=unused-variable)



# --- Dependencies ---

# Find SDL3
find_package(SDL3 REQUIRED CONFIG)
find_package(SDL3_image REQUIRED CONFIG)

# Replace your current find_package(SDL3_shadercross...) with this if the above fails:
find_library(SHADERCROSS_LIB NAMES SDL3_shadercross REQUIRED)
find_path(SHADERCROSS_INCLUDE NAMES SDL3_shadercross/SDL_shadercross.h REQUIRED)


find_program(SHADERCROSS_BIN NAMES shadercross REQUIRED)
set(SHADERS 
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh.vert.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh.frag.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/shadow.vert.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/shadow.frag.hlsl"
)

set(SPV_OUTPUTS "")

foreach(SHADER_IN ${SHADERS})
    # Use NAME instead of NAME_WE to keep '.vert' or '.frag' in the output name
    get_filename_component(SHADER_NAME ${SHADER_IN} NAME)
    set(SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}.spv")
    
    add_custom_command(
        OUTPUT ${SHADER_OUT}
        COMMAND ${SHADERCROSS_BIN} ${SHADER_IN} -o ${SHADER_OUT}
        DEPENDS ${SHADER_IN}
        COMMENT "Compiling shader: ${SHADER_IN}"
    )
    list(APPEND SPV_OUTPUTS ${SHADER_OUT})
endforeach()

# --- Executable ---

add_executable(chum 
    src/main.c
    src/model.c
    src/cgltf_impl.c
    # src/renderer.c (Add your abstraction files here as you grow)
)

# Third-party implementation: don't let its warnings break -Werror
set_source_files_properties(src/cgltf_impl.c PROPERTIES COMPILE_OPTIONS "-w")

add_custom_target(chum_shaders ALL DEPENDS ${SPV_OUTPUTS})
add_dependencies(chum chum_shaders)

# Tell SDL3 we are using the callback system
target_compile_definitions(chum PRIVATE SDL_MAIN_USE_CALLBACKS
    # Vulkan/SDL_GPU clip-space depth is 0..1; must be the same in every file that includes cglm
    CGLM_FORCE_DEPTH_ZERO_TO_ONE)

target_link_libraries(chum PRIVATE SDL3::SDL3 SDL3_image::SDL3_image ${SHADERCROSS_LIB} "${CMAKE_CURRENT_SOURCE_DIR}/extern/cglm/lib/libcglm.a" m)
target_include_directories(chum PRIVATE ${SHADERCROSS_INCLUDE} "${CMAKE_CURRENT_SOURCE_DIR}/extern/cglm/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/extern/cgltf")

