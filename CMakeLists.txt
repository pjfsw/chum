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

# Replace your current find_package(SDL3_shadercross...) with this if the above fails:
find_library(SHADERCROSS_LIB NAMES SDL3_shadercross REQUIRED)
find_path(SHADERCROSS_INCLUDE NAMES SDL3_shadercross/SDL_shadercross.h REQUIRED)


# --- Executable ---

add_executable(chum 
    src/main.c
    # src/renderer.c (Add your abstraction files here as you grow)
)

# Tell SDL3 we are using the callback system
target_compile_definitions(chum PRIVATE SDL_MAIN_USE_CALLBACKS)

target_link_libraries(chum PRIVATE SDL3::SDL3 ${SHADERCROSS_LIB})
target_include_directories(chum PRIVATE ${SHADERCROSS_INCLUDE})

# --- Shader Automation ---

# In a future step, we can use find_program(SHADERCROSS_EXE sdl3-shadercross)
# to automate the HLSL -> SPIR-V conversion during the build.
