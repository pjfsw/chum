#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#if __has_include(<SDL3_shadercross/SDL_shadercross.h>)
    #include <SDL3_shadercross/SDL_shadercross.h>
#else
    #include <SDL3/SDL_shadercross.h>
#endif

typedef struct {
    SDL_Window* window;
    SDL_GPUDevice* device;
    SDL_GPUGraphicsPipeline* pipeline;    
} AppState;

static bool createPipeline(AppState *state) {
    size_t vertSize;
    void* vertCode = SDL_LoadFile("triangle.vert.hlsl.spv", &vertSize);    
    if (vertCode == NULL) {
        SDL_Log("Failed to load vertex shader from disk: %s", SDL_GetError());
        return false;
    }
    size_t fragSize;
    void* fragCode = SDL_LoadFile("triangle.frag.hlsl.spv", &fragSize);

    if (fragCode == NULL) {
        SDL_Log("Failed to load fragment shader from disk: %s", SDL_GetError());
        return false;
    }

    SDL_GPUShaderCreateInfo vertInfo = {.code = vertCode,
        .code_size = vertSize,
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .stage = SDL_GPU_SHADERSTAGE_VERTEX};

    SDL_GPUShaderCreateInfo fragInfo = {.code = fragCode,
        .code_size = fragSize,
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .stage = SDL_GPU_SHADERSTAGE_FRAGMENT};

    SDL_GPUShader* vertShader = SDL_CreateGPUShader(state->device, &vertInfo);
    SDL_GPUShader* fragShader = SDL_CreateGPUShader(state->device, &fragInfo);

    SDL_GPUGraphicsPipelineCreateInfo pipInfo = {.target_info.num_color_targets = 1,
        .target_info.color_target_descriptions =
            (SDL_GPUColorTargetDescription[]){
                {.format = SDL_GetGPUSwapchainTextureFormat(state->device, state->window)}},
        .vertex_shader = vertShader,
        .fragment_shader = fragShader,
        .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST};

    state->pipeline = SDL_CreateGPUGraphicsPipeline(state->device, &pipInfo);

    /* Clean up temporary resources */
    SDL_ReleaseGPUShader(state->device, vertShader);
    SDL_ReleaseGPUShader(state->device, fragShader);
    SDL_free(vertCode);
    SDL_free(fragCode);

    return true;
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        return SDL_APP_FAILURE;
    }

    AppState* state = SDL_calloc(1, sizeof(AppState));
    *appstate = state;

    state->window = SDL_CreateWindow("Chum - Crappy Human Simulation", 1280, 720, 0);
    if (NULL == (state->device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, true, NULL))) {
        SDL_Log("Failed to find a GPU: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    SDL_ClaimWindowForGPUDevice(state->device, state->window);
    SDL_Log("Initialization complete");

    if (!createPipeline(state)) {
        return SDL_APP_FAILURE;
    }

    return SDL_APP_CONTINUE;
}

static void renderPass(AppState *state, SDL_GPURenderPass *pass) {
    SDL_BindGPUGraphicsPipeline(pass, state->pipeline);
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

SDL_AppResult SDL_AppIterate(void* appstate) {
    AppState* state = (AppState*)appstate;
    
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(state->device);
    if (cmd != NULL) {
        SDL_GPUTexture* swapchain;
        if (SDL_WaitAndAcquireGPUSwapchainTexture(cmd, state->window, &swapchain, NULL, NULL)) {
            SDL_GPUColorTargetInfo color_info = {.texture = swapchain,
                .clear_color = {0.18f, 0.18f, 0.18f, 1.0f},
                .load_op = SDL_GPU_LOADOP_CLEAR,
                .store_op = SDL_GPU_STOREOP_STORE};
            SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &color_info, 1, NULL);
            if (pass != NULL) {
                renderPass(state, pass);
            }
            SDL_EndGPURenderPass(pass);
        }
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event) {
    if (event->type == SDL_EVENT_QUIT) {
        return SDL_APP_SUCCESS;
    }
    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    AppState* state = (AppState*)appstate;
    if (state != NULL) {
        SDL_DestroyGPUDevice(state->device);
        SDL_DestroyWindow(state->window);
        SDL_free(state);
    }
    SDL_Quit();
}
