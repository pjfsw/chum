#pragma once

#include <SDL3/SDL.h>
#include <cglm/cglm.h>

/* Interleaved vertex layout, must match the vertex shader inputs and
   the vertex_input_state in the pipeline. */
typedef struct {
    float position[3];
    float normal[3];
    float uv[2];
    float joints[4];   /* indices into the joint palette (stored as floats) */
    float weights[4];  /* skin weights; all 0 for rigid geometry, which the shader leaves alone */
} ModelVertex;

/* Most joints one model can have (all skins together). Must match MAX_JOINTS in the
   vertex shaders, which receive the palette as a uniform buffer. */
#define MODEL_MAX_JOINTS 128

/* --- Animation ---------------------------------------------------------------------------
   A node is one element of the glTF scene hierarchy (bones are nodes too). Animation clips
   change nodes' translation/rotation/scale over time; skinned vertices then follow a weighted
   mix of their joints' world matrices. */
typedef struct {
    int parent;          /* -1 for roots */
    vec3 translation;
    versor rotation;     /* x, y, z, w, like glTF */
    vec3 scale;
    bool hasMatrix;      /* node given as a fixed matrix (glTF does not animate those) */
    mat4 matrix;
} ModelNode;

typedef enum {
    MODEL_PATH_TRANSLATION,
    MODEL_PATH_ROTATION,
    MODEL_PATH_SCALE
} ModelChannelPath;

/* Keyframes for one property of one node */
typedef struct {
    Uint32 node;
    ModelChannelPath path;
    bool step;           /* STEP interpolation: hold each key; otherwise linear (slerp for rotations) */
    Uint32 keyCount;
    float* times;        /* seconds, ascending */
    float* values;       /* 3 floats per key (4 for rotations) */
} ModelChannel;

typedef struct {
    char name[64];
    float duration;
    ModelChannel* channels;
    Uint32 channelCount;
} ModelClip;

/* Texture slots, in the order they are bound to the fragment shader (t0..t4) */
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

/* One material: factors plus a texture for every slot. Missing textures are 1x1 neutral
   stand-ins, so the shader can always sample all slots. Textures may be shared between
   slots and materials; the Model owns them all. */
typedef struct {
    ModelMaterial factors;
    SDL_GPUTexture* textures[MODEL_TEXTURE_COUNT];

    /* True for materials (e.g. TRELLIS/Pixal3D output) whose roughness is one constant value and
       whose "occlusion" channel is a hard dark/light pattern: used as a hair (0) / skin (1) hint
       instead of as occlusion. */
    bool regionMask;
} ModelMaterialData;

/* A range of the index buffer drawn with one material */
typedef struct {
    Uint32 firstIndex;
    Uint32 indexCount;
    Uint32 material;    /* index into Model.materials */
} ModelSubmesh;

typedef struct {
    SDL_GPUBuffer* vertexBuffer;
    SDL_GPUBuffer* indexBuffer;  /* 32-bit indices */
    Uint32 indexCount;
    vec3 boundsMin;
    vec3 boundsMax;

    ModelMaterialData* materials;  /* the file's materials, plus a default one at the end */
    Uint32 materialCount;
    ModelSubmesh* submeshes;
    Uint32 submeshCount;
    bool regionMask;               /* any material uses the hair/skin hint */

    SDL_GPUTexture** textures;     /* every texture the model created, released once each */
    Uint32 textureCount;

    /* Skeleton and animation (empty for static models) */
    ModelNode* nodes;
    Uint32 nodeCount;
    Uint32* nodeOrder;             /* parents before children */
    Uint32 jointCount;             /* size of the joint palette, all skins together */
    Uint32* jointNodes;            /* palette entry -> node */
    mat4* inverseBind;             /* palette entry -> inverse bind matrix */
    ModelClip* clips;
    Uint32 clipCount;
    mat4* worldScratch;            /* per-node world matrices while posing */
} Model;

/* Loads every triangle mesh in a .glb/.gltf file into one vertex + index buffer, split into
   submeshes by material. Node transforms are baked into the vertices. Returns false on failure. */
bool loadModel(SDL_GPUDevice* device, const char* path, Model* out);
void releaseModel(SDL_GPUDevice* device, Model* model);

/* Joint palette for a clip at a time (seconds, looping). clip < 0 gives the rest pose.
   'out' needs room for model->jointCount matrices. */
void modelComputeJoints(Model* model, int clip, float time, mat4* out);

/* Index of the first clip whose name contains 'text' (case-insensitive), or -1 */
int modelFindClip(const Model* model, const char* text);
