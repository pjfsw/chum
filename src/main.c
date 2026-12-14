#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

/* CGLM_FORCE_DEPTH_ZERO_TO_ONE is set for all files in CMakeLists.txt:
   Vulkan/SDL_GPU clip-space depth is 0..1 (cglm defaults to OpenGL -1..1) */
#include <cglm/cglm.h>

#if __has_include(<SDL3_shadercross/SDL_shadercross.h>)
    #include <SDL3_shadercross/SDL_shadercross.h>
#else
    #include <SDL3/SDL_shadercross.h>
#endif

#include "model.h"

/* Relative to the working directory, which is build/ when started via run.sh */
#define DEFAULT_MODEL_PATH "../objects/sakura.glb"

/* Must match ShaderMatrices in mesh.vert.hlsl */
typedef struct
{
    mat4 mvp;
    mat4 model;
} ShaderMatrices;

/* Must match MaterialParams in mesh.frag.hlsl */
typedef struct
{
    ModelMaterial material;
    float cameraPosition[3];
    float encodeSrgb;   /* 1 if the shader must gamma-encode itself (no sRGB swapchain) */
    float strandDirection[3];  /* world-space "up" of the model: long hair runs along it */
    float regionMask;          /* 1: occlusion channel is a hair (0) / skin (1) mask */
} MaterialParams;

/* Must match Light / LightParams in mesh.frag.hlsl (16-byte aligned rows) */
#define MAX_LIGHTS 4
typedef struct
{
    float direction[3];  /* towards the light, world space */
    float pad0;
    float radiance[3];   /* color * intensity */
    float pad1;
} ShaderLight;

typedef struct
{
    ShaderLight lights[MAX_LIGHTS];
    float ambientSky[3];
    float lightCount;
    float ambientGround[3];
    float exposure;
    mat4 shadowMatrix;         /* world -> key light clip space */
    float shadowLight;         /* index into lights[] that casts shadows, -1 = none */
    float shadowTexelSize;     /* 1 / shadow map size */
    float shadowNormalOffset;  /* world units to push lookups off the surface (against acne) */
    float pad;
} LightParams;

/* Must match ShadowMatrices in shadow.vert.hlsl */
typedef struct
{
    mat4 lightMvp;
} ShadowMatrices;

/* Shadow map for the key light. The light's view is an orthographic box around the model
   (which is always scaled to 1.5 units, so a fixed radius covers it). */
#define SHADOW_MAP_SIZE 2048
#define SHADOW_RADIUS 1.35f

/* A directional light, placed by angles around the model. yaw 0 = from the camera,
   positive yaw = from the right (+X), pitch > 0 = from above. The lights stay fixed relative
   to the camera while the model is rotated with the mouse. */
typedef struct
{
    const char* name;
    float yaw, pitch;   /* radians */
    float color[3];
    float intensity;
    bool enabled;
} SceneLight;

typedef struct {
    SDL_Window* window;
    SDL_GPUDevice* device;
    SDL_GPUGraphicsPipeline* pipeline;
    SDL_GPUSampler* sampler;
    bool srgbSwapchain;  /* swapchain converts linear shader output to sRGB for us */
    SDL_GPUTextureFormat depthFormat;
    SDL_GPUTexture* depthTexture;
    Uint32 depthWidth, depthHeight;
    Model model;

    /* Mouse-controlled view. The model sits at the origin with the lights fixed around it
       (a "studio"); the camera orbits a target point, and the model can also be turned. */
    versor modelRotation;  /* model orientation (right drag) */
    float cameraYaw;       /* orbit angle around the vertical axis (left drag), 0 = in front */
    float cameraPitch;     /* orbit angle above (+) / below (-) the target */
    vec3 target;           /* point the camera orbits and looks at (middle drag pans it) */
    float distance;        /* camera distance from the target */
    bool autoSpin;         /* slow turntable until the user grabs the model */
    Uint64 lastTicks;

    SceneLight lights[MAX_LIGHTS];
    int lightCount;
    float exposure;
    bool useOcclusion;     /* O toggles: some generated models store a mask, not real AO */
    bool useRegionMask;    /* G toggles hair/skin shading on models that have the mask */

    SDL_GPUGraphicsPipeline* shadowPipeline;
    SDL_GPUTexture* shadowMap;
    SDL_GPUSampler* shadowSampler;
    SDL_GPUTextureFormat shadowFormat;
    bool shadows;          /* S toggles */
} AppState;

/* Classic three-point portrait lighting */
static void resetLights(AppState* state) {
    /* Key: main light, from the upper right front. Placed off to the side so
       the face gets shape instead of being lit flat from the camera. */
    state->lights[0] = (SceneLight){"key", glm_rad(45.0f), glm_rad(30.0f), {1.0f, 1.0f, 1.0f}, 1.3f, true};
    /* Fill: much weaker, from the other side, softens the key's shadows */
    state->lights[1] = (SceneLight){"fill", glm_rad(-60.0f), glm_rad(5.0f), {1.0f, 1.0f, 1.0f}, 0.35f, true};
    /* Rim: strong, from behind and above opposite the key, outlines hair and shoulders */
    state->lights[2] = (SceneLight){"rim", glm_rad(-135.0f), glm_rad(25.0f), {1.0f, 1.0f, 1.0f}, 1.0f, true};
    state->lightCount = 3;
    state->exposure = 1.0f;
}

/* Direction towards a scene light, in world space */
static void lightDirection(const SceneLight* l, vec3 out) {
    out[0] = SDL_sinf(l->yaw) * SDL_cosf(l->pitch);
    out[1] = SDL_sinf(l->pitch);
    out[2] = SDL_cosf(l->yaw) * SDL_cosf(l->pitch);
}

/* Orthographic view-projection of the key light (lights[0]), centered on the model */
static void computeShadowMatrix(const AppState* state, mat4 out) {
    vec3 dir, center = {0.0f, 0.0f, 0.0f}, eye, up = {0.0f, 1.0f, 0.0f};
    lightDirection(&state->lights[0], dir);
    if (SDL_fabsf(dir[1]) > 0.99f) {
        glm_vec3_copy((vec3){0.0f, 0.0f, 1.0f}, up);  /* light straight above/below */
    }
    glm_vec3_scale(dir, 4.0f, eye);
    glm_vec3_add(eye, center, eye);

    mat4 view, proj;
    glm_lookat(eye, center, up, view);
    glm_ortho(-SHADOW_RADIUS, SHADOW_RADIUS, -SHADOW_RADIUS, SHADOW_RADIUS, 4.0f - 2.0f * SHADOW_RADIUS,
              4.0f + 2.0f * SHADOW_RADIUS, proj);
    glm_mat4_mul(proj, view, out);
}

static void fillLightParams(const AppState* state, LightParams* out) {
    SDL_zerop(out);
    out->shadowLight = -1.0f;
    int n = 0;
    for (int i = 0; i < state->lightCount; i++) {
        const SceneLight* l = &state->lights[i];
        if (!l->enabled) {
            continue;
        }
        if (i == 0 && state->shadows) {
            out->shadowLight = (float)n;  /* the key light casts the shadows */
        }
        ShaderLight* sl = &out->lights[n++];
        lightDirection(l, sl->direction);
        for (int c = 0; c < 3; c++) {
            sl->radiance[c] = l->color[c] * l->intensity;
        }
    }
    out->lightCount = (float)n;

    /* Dim sky/ground bounce light, now that the fill light does most of the softening */
    glm_vec3_copy((vec3){0.12f, 0.13f, 0.16f}, out->ambientSky);
    glm_vec3_copy((vec3){0.05f, 0.04f, 0.035f}, out->ambientGround);
    out->exposure = state->exposure;

    computeShadowMatrix(state, out->shadowMatrix);
    out->shadowTexelSize = 1.0f / SHADOW_MAP_SIZE;
    /* ~1.5 shadow map texels in world units */
    out->shadowNormalOffset = 1.5f * (2.0f * SHADOW_RADIUS / SHADOW_MAP_SIZE);
}

#define DEFAULT_DISTANCE 3.0f

static void resetView(AppState* state) {
    glm_quat_identity(state->modelRotation);
    state->cameraYaw = 0.0f;
    state->cameraPitch = 0.0f;
    glm_vec3_zero(state->target);
    state->distance = DEFAULT_DISTANCE;
}

/* Camera position on its orbit around the target */
static void cameraEye(const AppState* state, vec3 eye) {
    float cp = SDL_cosf(state->cameraPitch);
    vec3 offset = {SDL_sinf(state->cameraYaw) * cp, SDL_sinf(state->cameraPitch), SDL_cosf(state->cameraYaw) * cp};
    glm_vec3_scale(offset, state->distance, offset);
    glm_vec3_add((float*)state->target, offset, eye);
}

/* Camera's screen-right and screen-up directions in world space */
static void cameraBasis(const AppState* state, vec3 right, vec3 up) {
    vec3 eye, forward;
    cameraEye(state, eye);
    glm_vec3_sub((float*)state->target, eye, forward);
    glm_vec3_normalize(forward);
    glm_vec3_cross(forward, (vec3){0.0f, 1.0f, 0.0f}, right);
    glm_vec3_normalize(right);
    glm_vec3_cross(right, forward, up);
}

/* Turn the model by 'angle' around a world-space axis */
static void rotateModel(AppState* state, float angle, vec3 axis) {
    versor q;
    glm_quatv(q, angle, axis);
    glm_quat_mul(q, state->modelRotation, state->modelRotation);
    glm_quat_normalize(state->modelRotation);
}

static SDL_GPUShader* loadShader(SDL_GPUDevice* device, const char* path, SDL_GPUShaderStage stage,
                                 Uint32 numUniformBuffers, Uint32 numSamplers) {
    size_t size;
    void* code = SDL_LoadFile(path, &size);
    if (code == NULL) {
        SDL_Log("Failed to load shader '%s' from disk: %s", path, SDL_GetError());
        return NULL;
    }

    SDL_GPUShaderCreateInfo info = {.code = code,
        .code_size = size,
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .stage = stage,
        .num_uniform_buffers = numUniformBuffers,
        .num_samplers = numSamplers};

    SDL_GPUShader* shader = SDL_CreateGPUShader(device, &info);
    if (shader == NULL) {
        SDL_Log("Failed to create shader '%s': %s", path, SDL_GetError());
    }
    SDL_free(code);
    return shader;
}

static bool createPipeline(AppState *state) {
    SDL_GPUShader* vertShader = loadShader(state->device, "mesh.vert.hlsl.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1, 0);
    SDL_GPUShader* fragShader = loadShader(state->device, "mesh.frag.hlsl.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 2, MODEL_TEXTURE_COUNT + 1);
    if (vertShader == NULL || fragShader == NULL) {
        return false;
    }

    /* Prefer a 32-bit float depth buffer, fall back to 24-bit */
    state->depthFormat = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    if (!SDL_GPUTextureSupportsFormat(state->device, state->depthFormat, SDL_GPU_TEXTURETYPE_2D,
                                      SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
        state->depthFormat = SDL_GPU_TEXTUREFORMAT_D24_UNORM;
    }

    SDL_GPUGraphicsPipelineCreateInfo pipInfo = {
        .target_info = {
            .num_color_targets = 1,
            .color_target_descriptions = (SDL_GPUColorTargetDescription[]){
                {.format = SDL_GetGPUSwapchainTextureFormat(state->device, state->window)}},
            .has_depth_stencil_target = true,
            .depth_stencil_format = state->depthFormat,
        },
        /* One interleaved vertex buffer: position (location 0), normal (1), uv (2) */
        .vertex_input_state = {
            .num_vertex_buffers = 1,
            .vertex_buffer_descriptions = (SDL_GPUVertexBufferDescription[]){
                {.slot = 0, .pitch = sizeof(ModelVertex), .input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX}},
            .num_vertex_attributes = 3,
            .vertex_attributes = (SDL_GPUVertexAttribute[]){
                {.location = 0, .buffer_slot = 0, .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3,
                 .offset = offsetof(ModelVertex, position)},
                {.location = 1, .buffer_slot = 0, .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3,
                 .offset = offsetof(ModelVertex, normal)},
                {.location = 2, .buffer_slot = 0, .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2,
                 .offset = offsetof(ModelVertex, uv)}},
        },
        .vertex_shader = vertShader,
        .fragment_shader = fragShader,
        .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
        /* glTF triangles are counter-clockwise */
        .rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK,
        .rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE,
        .rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL,
        .depth_stencil_state = {
            .enable_depth_test = true,
            .enable_depth_write = true,
            .compare_op = SDL_GPU_COMPAREOP_LESS,
        },
    };

    state->pipeline = SDL_CreateGPUGraphicsPipeline(state->device, &pipInfo);

    /* Clean up temporary resources */
    SDL_ReleaseGPUShader(state->device, vertShader);
    SDL_ReleaseGPUShader(state->device, fragShader);

    if (state->pipeline == NULL) {
        SDL_Log("Failed to create pipeline: %s", SDL_GetError());
        return false;
    }
    return true;
}

/* Depth texture + pipeline for rendering the scene from the key light */
static bool createShadowResources(AppState* state) {
    const SDL_GPUTextureUsageFlags usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    state->shadowFormat = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    if (!SDL_GPUTextureSupportsFormat(state->device, state->shadowFormat, SDL_GPU_TEXTURETYPE_2D, usage)) {
        state->shadowFormat = SDL_GPU_TEXTUREFORMAT_D16_UNORM;
    }
    state->shadowMap = SDL_CreateGPUTexture(state->device, &(SDL_GPUTextureCreateInfo){
        .type = SDL_GPU_TEXTURETYPE_2D,
        .format = state->shadowFormat,
        .usage = usage,
        .width = SHADOW_MAP_SIZE,
        .height = SHADOW_MAP_SIZE,
        .layer_count_or_depth = 1,
        .num_levels = 1});
    if (state->shadowMap == NULL) {
        SDL_Log("Failed to create shadow map: %s", SDL_GetError());
        return false;
    }

    /* Comparison sampler: the hardware compares depths and blends 2x2 results (soft edges) */
    state->shadowSampler = SDL_CreateGPUSampler(state->device, &(SDL_GPUSamplerCreateInfo){
        .min_filter = SDL_GPU_FILTER_LINEAR,
        .mag_filter = SDL_GPU_FILTER_LINEAR,
        .mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST,
        .address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        .address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        .address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        .enable_compare = true,
        .compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL});
    if (state->shadowSampler == NULL) {
        SDL_Log("Failed to create shadow sampler: %s", SDL_GetError());
        return false;
    }

    SDL_GPUShader* vertShader = loadShader(state->device, "shadow.vert.hlsl.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1, 0);
    SDL_GPUShader* fragShader = loadShader(state->device, "shadow.frag.hlsl.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 0, 0);
    if (vertShader == NULL || fragShader == NULL) {
        return false;
    }

    state->shadowPipeline = SDL_CreateGPUGraphicsPipeline(state->device, &(SDL_GPUGraphicsPipelineCreateInfo){
        .target_info = {
            .num_color_targets = 0,
            .has_depth_stencil_target = true,
            .depth_stencil_format = state->shadowFormat,
        },
        /* Same vertex buffer as the main pass, reading only the position */
        .vertex_input_state = {
            .num_vertex_buffers = 1,
            .vertex_buffer_descriptions = (SDL_GPUVertexBufferDescription[]){
                {.slot = 0, .pitch = sizeof(ModelVertex), .input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX}},
            .num_vertex_attributes = 1,
            .vertex_attributes = (SDL_GPUVertexAttribute[]){
                {.location = 0, .buffer_slot = 0, .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3,
                 .offset = offsetof(ModelVertex, position)}},
        },
        .vertex_shader = vertShader,
        .fragment_shader = fragShader,
        .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
        /* No culling: the hair is thin, double-sided geometry. The slope-scaled depth bias
           keeps surfaces from shadowing themselves ("shadow acne"). */
        .rasterizer_state = {
            .cull_mode = SDL_GPU_CULLMODE_NONE,
            .fill_mode = SDL_GPU_FILLMODE_FILL,
            .enable_depth_bias = true,
            .depth_bias_constant_factor = 1.0f,
            .depth_bias_slope_factor = 2.0f,
        },
        .depth_stencil_state = {
            .enable_depth_test = true,
            .enable_depth_write = true,
            .compare_op = SDL_GPU_COMPAREOP_LESS,
        },
    });
    SDL_ReleaseGPUShader(state->device, vertShader);
    SDL_ReleaseGPUShader(state->device, fragShader);
    if (state->shadowPipeline == NULL) {
        SDL_Log("Failed to create shadow pipeline: %s", SDL_GetError());
        return false;
    }
    return true;
}

/* (Re)create the depth buffer whenever the swapchain size changes */
static bool ensureDepthTexture(AppState* state, Uint32 width, Uint32 height) {
    if (state->depthTexture != NULL && state->depthWidth == width && state->depthHeight == height) {
        return true;
    }
    if (state->depthTexture != NULL) {
        SDL_ReleaseGPUTexture(state->device, state->depthTexture);
    }

    state->depthTexture = SDL_CreateGPUTexture(state->device, &(SDL_GPUTextureCreateInfo){
        .type = SDL_GPU_TEXTURETYPE_2D,
        .format = state->depthFormat,
        .usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET,
        .width = width,
        .height = height,
        .layer_count_or_depth = 1,
        .num_levels = 1});
    if (state->depthTexture == NULL) {
        SDL_Log("Failed to create depth texture: %s", SDL_GetError());
        return false;
    }
    state->depthWidth = width;
    state->depthHeight = height;
    return true;
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        return SDL_APP_FAILURE;
    }

    AppState* state = SDL_calloc(1, sizeof(AppState));
    *appstate = state;

    state->window = SDL_CreateWindow("Chum - Crappy Human Simulation", 1280, 720, SDL_WINDOW_RESIZABLE);
    if (NULL == (state->device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, true, NULL))) {
        SDL_Log("Failed to find a GPU: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    SDL_ClaimWindowForGPUDevice(state->device, state->window);

    /* Lighting is computed in linear space. An sRGB swapchain encodes it for the screen;
       must be set before the pipeline is created, since it changes the swapchain format. */
    if (SDL_WindowSupportsGPUSwapchainComposition(state->device, state->window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR_LINEAR)
        && SDL_SetGPUSwapchainParameters(state->device, state->window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR_LINEAR,
                                         SDL_GPU_PRESENTMODE_VSYNC)) {
        state->srgbSwapchain = true;
    } else {
        SDL_Log("No sRGB swapchain, gamma-encoding in the shader instead");
    }

    if (!createPipeline(state) || !createShadowResources(state)) {
        return SDL_APP_FAILURE;
    }

    /* Trilinear filtering, using the mipmaps built in model.c */
    state->sampler = SDL_CreateGPUSampler(state->device, &(SDL_GPUSamplerCreateInfo){
        .min_filter = SDL_GPU_FILTER_LINEAR,
        .mag_filter = SDL_GPU_FILTER_LINEAR,
        .mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR,
        .address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_REPEAT,
        .address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_REPEAT,
        .address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_REPEAT,
        .max_lod = 1000.0f});
    if (state->sampler == NULL) {
        SDL_Log("Failed to create sampler: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    const char* modelPath = argc > 1 ? argv[1] : DEFAULT_MODEL_PATH;
    if (!loadModel(state->device, modelPath, &state->model)) {
        return SDL_APP_FAILURE;
    }

    resetView(state);
    resetLights(state);
    state->useOcclusion = true;
    state->shadows = SDL_getenv("CHUM_NO_SHADOWS") == NULL;
    state->useRegionMask = SDL_getenv("CHUM_NO_MASK") == NULL;
    state->autoSpin = true;
    state->lastTicks = SDL_GetTicks();

    SDL_Log("Initialization complete.");
    SDL_Log("  Left drag: orbit camera   Right drag: turn model   Middle drag: pan   Wheel: zoom");
    SDL_Log("  R: reset view   Space: toggle spin");
    SDL_Log("  Shift + left drag: move key light   1/2/3: toggle key/fill/rim   +/-: exposure   L: reset lights");
    SDL_Log("  G: toggle hair/skin shading   O: toggle occlusion map   S: toggle shadows");
    SDL_Log("  Esc: quit");
    return SDL_APP_CONTINUE;
}

/* Model: center the mesh on the origin, scale its largest side to 1.5 units, then rotate.
   Applied right-to-left: center first, then scale, then rotate. */
static void computeModelMatrix(const AppState* state, mat4 out) {
    const Model* m = &state->model;
    vec3 center, extent;
    glm_vec3_center((float*)m->boundsMin, (float*)m->boundsMax, center);
    glm_vec3_sub((float*)m->boundsMax, (float*)m->boundsMin, extent);
    float scale = 1.5f / glm_vec3_max(extent);

    glm_quat_mat4((float*)state->modelRotation, out);
    glm_scale_uni(out, scale);
    glm_translate(out, (vec3){-center[0], -center[1], -center[2]});
}

/* Render the model's depth as seen from the key light into the shadow map */
static void shadowPass(AppState* state, SDL_GPUCommandBuffer* cmd) {
    SDL_GPUDepthStencilTargetInfo depth_info = {.texture = state->shadowMap,
        .clear_depth = 1.0f,
        .load_op = SDL_GPU_LOADOP_CLEAR,
        .store_op = SDL_GPU_STOREOP_STORE,  /* sampled by the main pass */
        .stencil_load_op = SDL_GPU_LOADOP_DONT_CARE,
        .stencil_store_op = SDL_GPU_STOREOP_DONT_CARE};
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, NULL, 0, &depth_info);
    if (pass == NULL) {
        return;
    }

    ShadowMatrices data;
    mat4 model, lightViewProj;
    computeModelMatrix(state, model);
    computeShadowMatrix(state, lightViewProj);
    glm_mat4_mul(lightViewProj, model, data.lightMvp);

    const Model* m = &state->model;
    SDL_BindGPUGraphicsPipeline(pass, state->shadowPipeline);
    SDL_PushGPUVertexUniformData(cmd, 0, &data, sizeof(ShadowMatrices));
    SDL_BindGPUVertexBuffers(pass, 0, &(SDL_GPUBufferBinding){.buffer = m->vertexBuffer, .offset = 0}, 1);
    SDL_BindGPUIndexBuffer(pass, &(SDL_GPUBufferBinding){.buffer = m->indexBuffer, .offset = 0},
                           SDL_GPU_INDEXELEMENTSIZE_32BIT);
    SDL_DrawGPUIndexedPrimitives(pass, m->indexCount, 1, 0, 0, 0);
    SDL_EndGPURenderPass(pass);
}

static void renderPass(AppState *state, SDL_GPURenderPass *pass, SDL_GPUCommandBuffer *cmd, Uint32 w, Uint32 h) {
    ShaderMatrices data;
    Model* m = &state->model;

    mat4 view, proj;

    /* Projection: Vulkan/SDL_GPU clip-space depth is 0..1, see CGLM_FORCE_DEPTH_ZERO_TO_ONE.
       No Y flip needed: SDL_GPU already presents a Y-up NDC on every backend. */
    glm_perspective(glm_rad(45.0f), (float)w / (float)(h > 0 ? h : 1), 0.1f, 100.0f, proj);

    /* View */
    vec3 eye;
    cameraEye(state, eye);
    glm_lookat(eye, state->target, (vec3){0.0f, 1.0f, 0.0f}, view);

    computeModelMatrix(state, data.model);

    /* mvp = proj * view * model */
    glm_mat4_mul(proj, view, data.mvp);
    glm_mat4_mul(data.mvp, data.model, data.mvp);

    SDL_BindGPUGraphicsPipeline(pass, state->pipeline);

    /* Push the matrices to the Vertex Shader stage, slot 0 */
    SDL_PushGPUVertexUniformData(cmd, 0, &data, sizeof(ShaderMatrices));

    /* Lighting happens in world space, where the camera sits at 'eye' */
    MaterialParams material = {.material = m->material, .encodeSrgb = state->srgbSwapchain ? 0.0f : 1.0f};
    if (!state->useOcclusion) {
        material.material.occlusionStrength = 0.0f;
    }
    material.regionMask = (m->regionMask && state->useRegionMask) ? 1.0f : 0.0f;
    /* Model-space up, rotated with the model. Hair falls roughly along it. */
    vec3 strand;
    glm_mat4_mulv3(data.model, (vec3){0.0f, 1.0f, 0.0f}, 0.0f, strand);
    glm_vec3_normalize_to(strand, material.strandDirection);
    glm_vec3_copy(eye, material.cameraPosition);
    SDL_PushGPUFragmentUniformData(cmd, 0, &material, sizeof(MaterialParams));

    LightParams lights;
    fillLightParams(state, &lights);
    SDL_PushGPUFragmentUniformData(cmd, 1, &lights, sizeof(LightParams));

    /* Material textures in slots 0..3, the shadow map in slot 4 */
    SDL_GPUTextureSamplerBinding bindings[MODEL_TEXTURE_COUNT + 1];
    for (int i = 0; i < MODEL_TEXTURE_COUNT; i++) {
        bindings[i] = (SDL_GPUTextureSamplerBinding){.texture = m->textures[i], .sampler = state->sampler};
    }
    bindings[MODEL_TEXTURE_COUNT] = (SDL_GPUTextureSamplerBinding){.texture = state->shadowMap,
                                                                   .sampler = state->shadowSampler};
    SDL_BindGPUFragmentSamplers(pass, 0, bindings, MODEL_TEXTURE_COUNT + 1);

    SDL_BindGPUVertexBuffers(pass, 0, &(SDL_GPUBufferBinding){.buffer = m->vertexBuffer, .offset = 0}, 1);
    SDL_BindGPUIndexBuffer(pass, &(SDL_GPUBufferBinding){.buffer = m->indexBuffer, .offset = 0},
                           SDL_GPU_INDEXELEMENTSIZE_32BIT);
    SDL_DrawGPUIndexedPrimitives(pass, m->indexCount, 1, 0, 0, 0);
}

SDL_AppResult SDL_AppIterate(void* appstate) {
    AppState* state = (AppState*)appstate;

    Uint64 now = SDL_GetTicks();
    float dt = (float)(now - state->lastTicks) / 1000.0f;
    state->lastTicks = now;
    if (state->autoSpin) {
        rotateModel(state, dt * 0.6f, (vec3){0.0f, 1.0f, 0.0f});  /* radians per second */
    }

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(state->device);
    if (cmd != NULL) {
        SDL_GPUTexture* swapchain;
        Uint32 w, h;
        if (SDL_WaitAndAcquireGPUSwapchainTexture(cmd, state->window, &swapchain, &w, &h) && swapchain != NULL
            && ensureDepthTexture(state, w, h)) {
            /* The shadow map is always rendered (cheap); S only decides whether it is used */
            shadowPass(state, cmd);

            SDL_GPUColorTargetInfo color_info = {.texture = swapchain,
                /* Same dark gray either way: 0.0273 linear == 0.18 sRGB */
                .clear_color = state->srgbSwapchain ? (SDL_FColor){0.0273f, 0.0273f, 0.0273f, 1.0f}
                                                    : (SDL_FColor){0.18f, 0.18f, 0.18f, 1.0f},
                .load_op = SDL_GPU_LOADOP_CLEAR,
                .store_op = SDL_GPU_STOREOP_STORE};
            SDL_GPUDepthStencilTargetInfo depth_info = {.texture = state->depthTexture,
                .clear_depth = 1.0f,
                .load_op = SDL_GPU_LOADOP_CLEAR,
                .store_op = SDL_GPU_STOREOP_DONT_CARE,
                .stencil_load_op = SDL_GPU_LOADOP_DONT_CARE,
                .stencil_store_op = SDL_GPU_STOREOP_DONT_CARE};
            SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &color_info, 1, &depth_info);
            if (pass != NULL) {
                renderPass(state, pass, cmd, w, h);
                SDL_EndGPURenderPass(pass);
            }
        }
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event) {
    AppState* state = (AppState*)appstate;

    switch (event->type) {
    case SDL_EVENT_QUIT:
        return SDL_APP_SUCCESS;

    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if ((event->button.button == SDL_BUTTON_LEFT || event->button.button == SDL_BUTTON_RIGHT)
            && !(SDL_GetModState() & SDL_KMOD_SHIFT)) {
            state->autoSpin = false;  /* the user takes over */
        }
        break;

    case SDL_EVENT_MOUSE_MOTION:
        if ((event->motion.state & SDL_BUTTON_LMASK) && (SDL_GetModState() & SDL_KMOD_SHIFT)) {
            /* Move the key light around the model */
            SceneLight* key = &state->lights[0];
            key->yaw += event->motion.xrel * 0.01f;
            key->pitch = SDL_clamp(key->pitch - event->motion.yrel * 0.01f, -1.5f, 1.5f);
        } else if (event->motion.state & SDL_BUTTON_LMASK) {
            /* Orbit the camera: drag right -> camera swings left (scene turns right),
               drag down -> camera rises. Stops short of straight above/below. */
            state->cameraYaw -= event->motion.xrel * 0.008f;
            state->cameraPitch = SDL_clamp(state->cameraPitch + event->motion.yrel * 0.008f, -1.5f, 1.5f);
        } else if (event->motion.state & SDL_BUTTON_RMASK) {
            /* Turn the model relative to the current view: horizontal drag around the vertical
               axis, vertical drag around the camera's right axis (tilts it towards/away from you) */
            vec3 right, up;
            cameraBasis(state, right, up);
            rotateModel(state, event->motion.xrel * 0.008f, (vec3){0.0f, 1.0f, 0.0f});
            rotateModel(state, event->motion.yrel * 0.008f, right);
        } else if (event->motion.state & SDL_BUTTON_MMASK) {
            /* Pan the camera target in the screen plane, roughly 1:1 with the cursor */
            int h = 720;
            SDL_GetWindowSize(state->window, NULL, &h);
            float unitsPerPixel = 2.0f * state->distance * SDL_tanf(glm_rad(45.0f) * 0.5f) / (float)(h > 0 ? h : 1);
            vec3 right, up;
            cameraBasis(state, right, up);
            glm_vec3_muladds(right, -event->motion.xrel * unitsPerPixel, state->target);
            glm_vec3_muladds(up, event->motion.yrel * unitsPerPixel, state->target);
        }
        break;

    case SDL_EVENT_MOUSE_WHEEL:
        /* Zoom: each notch moves 10% closer/further, clamped so we stay outside the near plane */
    {
        float notches = event->wheel.y;
        if (event->wheel.direction == SDL_MOUSEWHEEL_FLIPPED) {
            notches = -notches;  /* "natural scrolling" */
        }
        state->distance = SDL_clamp(state->distance * SDL_powf(0.9f, notches), 0.4f, 20.0f);
        break;
    }

    case SDL_EVENT_KEY_DOWN:
        if (event->key.key == SDLK_R) {
            resetView(state);
        } else if (event->key.key == SDLK_SPACE) {
            state->autoSpin = !state->autoSpin;
        } else if (event->key.key >= SDLK_1 && event->key.key < SDLK_1 + (SDL_Keycode)state->lightCount) {
            SceneLight* l = &state->lights[event->key.key - SDLK_1];
            l->enabled = !l->enabled;
            SDL_Log("%s light %s", l->name, l->enabled ? "on" : "off");
        } else if (event->key.key == SDLK_EQUALS || event->key.key == SDLK_PLUS || event->key.key == SDLK_KP_PLUS) {
            state->exposure = SDL_min(state->exposure * 1.15f, 8.0f);
            SDL_Log("exposure %.2f", state->exposure);
        } else if (event->key.key == SDLK_MINUS || event->key.key == SDLK_KP_MINUS) {
            state->exposure = SDL_max(state->exposure / 1.15f, 0.1f);
            SDL_Log("exposure %.2f", state->exposure);
        } else if (event->key.key == SDLK_S) {
            state->shadows = !state->shadows;
            SDL_Log("shadows %s", state->shadows ? "on" : "off");
        } else if (event->key.key == SDLK_O) {
            state->useOcclusion = !state->useOcclusion;
            SDL_Log("occlusion map %s", state->useOcclusion ? "on" : "off");
        } else if (event->key.key == SDLK_G) {
            state->useRegionMask = !state->useRegionMask;
            SDL_Log("hair/skin shading %s%s", state->useRegionMask ? "on" : "off",
                    state->model.regionMask ? "" : " (this model has no hair/skin mask)");
        } else if (event->key.key == SDLK_L) {
            resetLights(state);
        } else if (event->key.key == SDLK_ESCAPE) {
            return SDL_APP_SUCCESS;
        }
        break;

    default:
        break;
    }
    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    AppState* state = (AppState*)appstate;
    if (state != NULL) {
        if (state->device != NULL) {
            releaseModel(state->device, &state->model);
            if (state->depthTexture != NULL) {
                SDL_ReleaseGPUTexture(state->device, state->depthTexture);
            }
            if (state->sampler != NULL) {
                SDL_ReleaseGPUSampler(state->device, state->sampler);
            }
            if (state->pipeline != NULL) {
                SDL_ReleaseGPUGraphicsPipeline(state->device, state->pipeline);
            }
            if (state->shadowPipeline != NULL) {
                SDL_ReleaseGPUGraphicsPipeline(state->device, state->shadowPipeline);
            }
            if (state->shadowMap != NULL) {
                SDL_ReleaseGPUTexture(state->device, state->shadowMap);
            }
            if (state->shadowSampler != NULL) {
                SDL_ReleaseGPUSampler(state->device, state->shadowSampler);
            }
            SDL_ReleaseWindowFromGPUDevice(state->device, state->window);
            SDL_DestroyGPUDevice(state->device);
        }
        SDL_DestroyWindow(state->window);
        SDL_free(state);
    }
    SDL_Quit();
}
