#pragma once

#include <SDL3/SDL.h>
#include <cglm/cglm.h>

/* Interleaved vertex layout, must match the vertex shader inputs and
   the vertex_input_state in the pipeline. */
typedef struct {
    float position[3];
    float normal[3];
    float uv[2];
} ModelVertex;

/* Texture slots, in the order they are bound to the fragment shader (t0..t3) */
typedef enum {
    MODEL_TEXTURE_BASE_COLOR,   /* sRGB color, alpha */
    MODEL_TEXTURE_NORMAL,       /* tangent-space normal map */
    MODEL_TEXTURE_METAL_ROUGH,  /* G = roughness, B = metallic */
    MODEL_TEXTURE_OCCLUSION,    /* R = ambient occlusion */
    MODEL_TEXTURE_GLOSS,        /* R = extra gloss (eyes, lips), from an optional <model>_gloss.png */
    MODEL_TEXTURE_COUNT
} ModelTextureSlot;

/* glTF material factors, must match MaterialParams in mesh.frag.hlsl (minus the trailing
   per-frame fields that main.c fills in) */
typedef struct {
    vec4 baseColorFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
} ModelMaterial;

typedef struct {
    SDL_GPUBuffer* vertexBuffer;
    SDL_GPUBuffer* indexBuffer;  /* 32-bit indices */
    Uint32 indexCount;
    vec3 boundsMin;
    vec3 boundsMax;

    /* Textures of the first material. Missing ones are replaced by 1x1 neutral textures,
       so the shader can always sample all slots. Two slots may share one texture
       (occlusion is often packed into the metal/rough image). */
    SDL_GPUTexture* textures[MODEL_TEXTURE_COUNT];
    ModelMaterial material;

    /* True for models (e.g. TRELLIS/Pixal3D output) whose roughness is one constant value and
       whose "occlusion" channel is really a hard hair (0) / skin (1) mask. The shader then
       uses that mask to pick hair or skin shading instead of treating it as occlusion. */
    bool regionMask;
} Model;

/* Loads every triangle mesh in a .glb/.gltf file into one vertex + index buffer.
   Node transforms are baked into the vertices. Returns false on failure. */
bool loadModel(SDL_GPUDevice* device, const char* path, Model* out);
void releaseModel(SDL_GPUDevice* device, Model* model);
