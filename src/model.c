#include "model.h"

#include <float.h>

#include <SDL3_image/SDL_image.h>
#include <cgltf.h>

static const cgltf_accessor* findAttribute(const cgltf_primitive* prim, cgltf_attribute_type type) {
    for (cgltf_size i = 0; i < prim->attributes_count; i++) {
        if (prim->attributes[i].type == type && prim->attributes[i].index == 0) {
            return prim->attributes[i].data;
        }
    }
    return NULL;
}

/* First pass: count how much space all triangle primitives need. */
static void countGeometry(const cgltf_data* data, size_t* vertexCount, size_t* indexCount, size_t* primitiveCount) {
    *vertexCount = 0;
    *indexCount = 0;
    *primitiveCount = 0;
    for (cgltf_size n = 0; n < data->nodes_count; n++) {
        const cgltf_mesh* mesh = data->nodes[n].mesh;
        if (mesh == NULL) {
            continue;
        }
        for (cgltf_size p = 0; p < mesh->primitives_count; p++) {
            const cgltf_primitive* prim = &mesh->primitives[p];
            const cgltf_accessor* pos = findAttribute(prim, cgltf_attribute_type_position);
            if (prim->type != cgltf_primitive_type_triangles || pos == NULL) {
                continue;
            }
            *vertexCount += pos->count;
            *indexCount += prim->indices ? prim->indices->count : pos->count;
            (*primitiveCount)++;
        }
    }
}

#define NO_JOINT 0xFFFFFFFFu

/* Copies the node hierarchy and builds the joint palette: every skin's joints in one list,
   plus (for animated models) one entry per rigid mesh node, so rigid parts can move too.
   skinOffset[s] = palette index of skin s's first joint, or NO_JOINT if skinning is off.
   nodeJoint[n] = palette entry of rigid mesh node n, or NO_JOINT (then it is baked). */
static void buildSkeleton(const cgltf_data* data, Model* out, Uint32* skinOffset, Uint32* nodeJoint) {
    out->nodeCount = (Uint32)data->nodes_count;
    out->nodes = SDL_calloc(SDL_max(out->nodeCount, 1), sizeof(ModelNode));
    out->nodeOrder = SDL_calloc(SDL_max(out->nodeCount, 1), sizeof(Uint32));
    out->worldScratch = SDL_calloc(SDL_max(out->nodeCount, 1), sizeof(mat4));
    for (Uint32 n = 0; n < out->nodeCount; n++) {
        const cgltf_node* src = &data->nodes[n];
        ModelNode* node = &out->nodes[n];
        node->parent = src->parent ? (int)(src->parent - data->nodes) : -1;
        glm_vec3_zero(node->translation);
        glm_quat_identity(node->rotation);
        glm_vec3_one(node->scale);
        if (src->has_matrix) {
            node->hasMatrix = true;
            SDL_memcpy(node->matrix, src->matrix, sizeof(mat4));
        }
        if (src->has_translation) {
            glm_vec3_copy((float*)src->translation, node->translation);
        }
        if (src->has_rotation) {
            glm_vec4_ucopy((float*)src->rotation, node->rotation);
        }
        if (src->has_scale) {
            glm_vec3_copy((float*)src->scale, node->scale);
        }
        nodeJoint[n] = NO_JOINT;
    }

    /* Parents before children: depth-first from every root */
    Uint32 count = 0;
    Uint32* stack = SDL_malloc(SDL_max(out->nodeCount, 1) * sizeof(Uint32));
    for (Uint32 root = 0; root < out->nodeCount; root++) {
        if (out->nodes[root].parent >= 0) {
            continue;
        }
        Uint32 top = 0;
        stack[top++] = root;
        while (top > 0) {
            Uint32 n = stack[--top];
            out->nodeOrder[count++] = n;
            const cgltf_node* src = &data->nodes[n];
            for (cgltf_size c = 0; c < src->children_count && top < out->nodeCount; c++) {
                stack[top++] = (Uint32)(src->children[c] - data->nodes);
            }
        }
    }
    SDL_free(stack);

    /* Joint palette */
    Uint32 total = 0;
    for (cgltf_size s = 0; s < data->skins_count; s++) {
        total += (Uint32)data->skins[s].joints_count;
    }
    bool skinning = total > 0 && total <= MODEL_MAX_JOINTS;
    if (total > MODEL_MAX_JOINTS) {
        SDL_Log("Model has %u joints (max %d): showing it unanimated in its bind pose", total, MODEL_MAX_JOINTS);
    }
    out->jointNodes = SDL_calloc(MODEL_MAX_JOINTS, sizeof(Uint32));
    out->inverseBind = SDL_calloc(MODEL_MAX_JOINTS, sizeof(mat4));
    for (cgltf_size s = 0; s < data->skins_count; s++) {
        const cgltf_skin* skin = &data->skins[s];
        skinOffset[s] = skinning ? out->jointCount : NO_JOINT;
        if (!skinning) {
            continue;
        }
        for (cgltf_size j = 0; j < skin->joints_count; j++) {
            Uint32 entry = out->jointCount++;
            out->jointNodes[entry] = (Uint32)(skin->joints[j] - data->nodes);
            if (skin->inverse_bind_matrices != NULL) {
                cgltf_accessor_read_float(skin->inverse_bind_matrices, j, (float*)out->inverseBind[entry], 16);
            } else {
                glm_mat4_identity(out->inverseBind[entry]);
            }
        }
    }
    if (data->animations_count > 0) {
        for (Uint32 n = 0; n < out->nodeCount; n++) {
            if (data->nodes[n].mesh != NULL && data->nodes[n].skin == NULL && out->jointCount < MODEL_MAX_JOINTS) {
                Uint32 entry = out->jointCount++;
                out->jointNodes[entry] = n;
                glm_mat4_identity(out->inverseBind[entry]);
                nodeJoint[n] = entry;
            }
        }
    }
}

/* Second pass: read the vertices and indices, and record which index range uses which material.
   Primitives without a material get the default material, which comes after the file's own
   (index materials_count). Skinned meshes and animated rigid meshes keep their own coordinates
   and get joints/weights (the skeleton places them); other meshes get their node's transform
   baked in and weight 0. */
static void readGeometry(const cgltf_data* data, const Uint32* skinOffset, const Uint32* nodeJoint,
                         ModelVertex* vertices, Uint32* indices, ModelSubmesh* submeshes, Uint32* submeshCount) {
    size_t vbase = 0, ibase = 0;
    *submeshCount = 0;

    for (cgltf_size n = 0; n < data->nodes_count; n++) {
        const cgltf_node* node = &data->nodes[n];
        if (node->mesh == NULL) {
            continue;
        }
        Uint32 offset = node->skin ? skinOffset[node->skin - data->skins] : NO_JOINT;
        Uint32 rigidJoint = nodeJoint[n];

        /* cgltf matrices are column-major, same as cglm */
        mat4 world;
        if (offset != NO_JOINT || rigidJoint != NO_JOINT) {
            glm_mat4_identity(world);  /* the joint palette supplies the transform */
        } else {
            cgltf_node_transform_world(node, (float*)world);
        }
        mat3 normalMat;
        glm_mat4_pick3(world, normalMat);
        glm_mat3_inv(normalMat, normalMat);
        glm_mat3_transpose(normalMat);

        for (cgltf_size p = 0; p < node->mesh->primitives_count; p++) {
            const cgltf_primitive* prim = &node->mesh->primitives[p];
            const cgltf_accessor* pos = findAttribute(prim, cgltf_attribute_type_position);
            const cgltf_accessor* nrm = findAttribute(prim, cgltf_attribute_type_normal);
            const cgltf_accessor* uv = findAttribute(prim, cgltf_attribute_type_texcoord);
            const cgltf_accessor* joints = findAttribute(prim, cgltf_attribute_type_joints);
            const cgltf_accessor* weights = findAttribute(prim, cgltf_attribute_type_weights);
            if (prim->type != cgltf_primitive_type_triangles || pos == NULL) {
                continue;
            }
            bool skinned = offset != NO_JOINT && joints != NULL && weights != NULL;

            for (cgltf_size i = 0; i < pos->count; i++) {
                ModelVertex* v = &vertices[vbase + i];
                vec3 p3, n3 = {0.0f, 1.0f, 0.0f};
                cgltf_accessor_read_float(pos, i, p3, 3);
                if (nrm != NULL) {
                    cgltf_accessor_read_float(nrm, i, n3, 3);
                }
                v->uv[0] = v->uv[1] = 0.0f;
                if (uv != NULL) {
                    cgltf_accessor_read_float(uv, i, v->uv, 2);
                }
                glm_mat4_mulv3(world, p3, 1.0f, v->position);
                glm_mat3_mulv(normalMat, n3, v->normal);
                glm_vec3_normalize(v->normal);

                SDL_zeroa(v->joints);
                SDL_zeroa(v->weights);
                if (skinned) {
                    float j4[4], w4[4];
                    cgltf_accessor_read_float(joints, i, j4, 4);
                    cgltf_accessor_read_float(weights, i, w4, 4);
                    float sum = w4[0] + w4[1] + w4[2] + w4[3];
                    for (int k = 0; k < 4; k++) {
                        v->joints[k] = (float)offset + j4[k];
                        v->weights[k] = sum > 0.0f ? w4[k] / sum : 0.0f;
                    }
                } else if (rigidJoint != NO_JOINT) {
                    v->joints[0] = (float)rigidJoint;
                    v->weights[0] = 1.0f;
                }
            }

            size_t icount = prim->indices ? prim->indices->count : pos->count;
            for (size_t i = 0; i < icount; i++) {
                size_t idx = prim->indices ? cgltf_accessor_read_index(prim->indices, i) : i;
                indices[ibase + i] = (Uint32)(vbase + idx);
            }

            /* Extend the previous submesh if it continues with the same material */
            Uint32 material = prim->material ? (Uint32)(prim->material - data->materials) : (Uint32)data->materials_count;
            ModelSubmesh* last = *submeshCount ? &submeshes[*submeshCount - 1] : NULL;
            if (last != NULL && last->material == material && last->firstIndex + last->indexCount == ibase) {
                last->indexCount += (Uint32)icount;
            } else {
                submeshes[(*submeshCount)++] = (ModelSubmesh){(Uint32)ibase, (Uint32)icount, material};
            }

            vbase += pos->count;
            ibase += icount;
        }
    }
}

static bool uploadBuffers(SDL_GPUDevice* device, Model* out,
                          const ModelVertex* vertices, Uint32 vbytes,
                          const Uint32* indices, Uint32 ibytes) {
    out->vertexBuffer = SDL_CreateGPUBuffer(device, &(SDL_GPUBufferCreateInfo){
        .usage = SDL_GPU_BUFFERUSAGE_VERTEX, .size = vbytes});
    out->indexBuffer = SDL_CreateGPUBuffer(device, &(SDL_GPUBufferCreateInfo){
        .usage = SDL_GPU_BUFFERUSAGE_INDEX, .size = ibytes});
    if (out->vertexBuffer == NULL || out->indexBuffer == NULL) {
        SDL_Log("Failed to create model buffers: %s", SDL_GetError());
        return false;
    }

    /* One staging buffer holding vertices followed by indices */
    SDL_GPUTransferBuffer* transfer = SDL_CreateGPUTransferBuffer(device, &(SDL_GPUTransferBufferCreateInfo){
        .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, .size = vbytes + ibytes});
    if (transfer == NULL) {
        SDL_Log("Failed to create transfer buffer: %s", SDL_GetError());
        return false;
    }
    Uint8* mapped = SDL_MapGPUTransferBuffer(device, transfer, false);
    SDL_memcpy(mapped, vertices, vbytes);
    SDL_memcpy(mapped + vbytes, indices, ibytes);
    SDL_UnmapGPUTransferBuffer(device, transfer);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
    SDL_UploadToGPUBuffer(copy,
        &(SDL_GPUTransferBufferLocation){.transfer_buffer = transfer, .offset = 0},
        &(SDL_GPUBufferRegion){.buffer = out->vertexBuffer, .offset = 0, .size = vbytes}, false);
    SDL_UploadToGPUBuffer(copy,
        &(SDL_GPUTransferBufferLocation){.transfer_buffer = transfer, .offset = vbytes},
        &(SDL_GPUBufferRegion){.buffer = out->indexBuffer, .offset = 0, .size = ibytes}, false);
    SDL_EndGPUCopyPass(copy);
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, transfer);
    return true;
}

/* Uploads RGBA8 pixels into a new texture and builds its full mip chain on the GPU,
   so a 4k texture doesn't shimmer when drawn small. */
static SDL_GPUTexture* uploadTexture(SDL_GPUDevice* device, const void* pixels, Uint32 width, Uint32 height,
                                     SDL_GPUTextureFormat format) {
    Uint32 levels = 1;
    for (Uint32 size = SDL_max(width, height); size > 1; size >>= 1) {
        levels++;
    }

    SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &(SDL_GPUTextureCreateInfo){
        .type = SDL_GPU_TEXTURETYPE_2D,
        .format = format,
        /* COLOR_TARGET is required by SDL_GenerateMipmapsForGPUTexture */
        .usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET,
        .width = width,
        .height = height,
        .layer_count_or_depth = 1,
        .num_levels = levels});
    if (texture == NULL) {
        SDL_Log("Failed to create texture: %s", SDL_GetError());
        return NULL;
    }

    Uint32 bytes = width * height * 4;
    SDL_GPUTransferBuffer* transfer = SDL_CreateGPUTransferBuffer(device, &(SDL_GPUTransferBufferCreateInfo){
        .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, .size = bytes});
    if (transfer == NULL) {
        SDL_Log("Failed to create texture transfer buffer: %s", SDL_GetError());
        SDL_ReleaseGPUTexture(device, texture);
        return NULL;
    }
    void* mapped = SDL_MapGPUTransferBuffer(device, transfer, false);
    SDL_memcpy(mapped, pixels, bytes);
    SDL_UnmapGPUTransferBuffer(device, transfer);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
    SDL_UploadToGPUTexture(copy,
        &(SDL_GPUTextureTransferInfo){.transfer_buffer = transfer, .offset = 0},
        &(SDL_GPUTextureRegion){.texture = texture, .w = width, .h = height, .d = 1}, false);
    SDL_EndGPUCopyPass(copy);
    if (levels > 1) {
        SDL_GenerateMipmapsForGPUTexture(cmd, texture);
    }
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, transfer);
    return texture;
}

/* Cheap statistics over a decoded RGBA8 image, used to spot mask-style "occlusion" data */
typedef struct {
    float greenMin, greenMax;   /* roughness range for a metal/rough texture */
    float redBlackFraction;     /* share of red values that are ~0 */
    float redWhiteFraction;     /* share of red values that are ~1 */
} TextureStats;

static void computeStats(const SDL_Surface* rgba, TextureStats* stats) {
    const Uint8* px = rgba->pixels;
    size_t count = (size_t)rgba->w * (size_t)rgba->h;
    size_t step = count > 65536 ? count / 65536 : 1;  /* ~64k samples is plenty */
    Uint8 gmin = 255, gmax = 0;
    size_t black = 0, white = 0, samples = 0;
    for (size_t i = 0; i < count; i += step, samples++) {
        Uint8 r = px[i * 4 + 0], g = px[i * 4 + 1];
        gmin = SDL_min(gmin, g);
        gmax = SDL_max(gmax, g);
        black += (r < 13);
        white += (r > 242);
    }
    stats->greenMin = gmin / 255.0f;
    stats->greenMax = gmax / 255.0f;
    stats->redBlackFraction = samples ? (float)black / (float)samples : 0.0f;
    stats->redWhiteFraction = samples ? (float)white / (float)samples : 0.0f;
}

/* Decodes an image (PNG/JPEG, detected from the bytes) into a GPU texture. Closes io. */
static SDL_GPUTexture* textureFromIO(SDL_GPUDevice* device, SDL_IOStream* io, const char* what,
                                     SDL_GPUTextureFormat format, TextureStats* stats) {
    SDL_Surface* decoded = IMG_Load_IO(io, true);
    if (decoded == NULL) {
        SDL_Log("Failed to decode %s image: %s", what, SDL_GetError());
        return NULL;
    }

    /* ABGR8888 is R,G,B,A in memory order on little-endian, matching R8G8B8A8 */
    SDL_Surface* rgba = SDL_ConvertSurface(decoded, SDL_PIXELFORMAT_ABGR8888);
    SDL_DestroySurface(decoded);
    if (rgba == NULL) {
        SDL_Log("Failed to convert %s image: %s", what, SDL_GetError());
        return NULL;
    }

    /* The GPU upload expects tightly packed rows */
    SDL_GPUTexture* texture = NULL;
    if (rgba->pitch == rgba->w * 4) {
        if (stats != NULL) {
            computeStats(rgba, stats);
        }
        texture = uploadTexture(device, rgba->pixels, (Uint32)rgba->w, (Uint32)rgba->h, format);
        if (texture != NULL) {
            SDL_Log("%s texture: %dx%d", what, rgba->w, rgba->h);
        }
    } else {
        SDL_Log("Unexpected row pitch in %s image, skipping", what);
    }
    SDL_DestroySurface(rgba);
    return texture;
}

/* Decodes one glTF texture into a GPU texture. Only images embedded in the file
   (all .glb exports) are supported. Returns NULL if there is no usable image. */
static SDL_GPUTexture* loadTexture(SDL_GPUDevice* device, const cgltf_texture* tex, const char* what,
                                   SDL_GPUTextureFormat format, TextureStats* stats) {
    if (tex == NULL || tex->image == NULL) {
        return NULL;
    }
    const cgltf_buffer_view* view = tex->image->buffer_view;
    if (view == NULL || view->buffer->data == NULL) {
        SDL_Log("%s image is not embedded (uri '%s'), skipping", what, tex->image->uri ? tex->image->uri : "?");
        return NULL;
    }
    const Uint8* bytes = (const Uint8*)view->buffer->data + view->offset;
    return textureFromIO(device, SDL_IOFromConstMem(bytes, view->size), what, format, stats);
}

/* Optional gloss mask next to the model: "objects/head.glb" -> "objects/head_gloss.png".
   A grayscale image in the model's UV layout, white where the surface should look wet. */
static SDL_GPUTexture* loadGlossMask(SDL_GPUDevice* device, const char* modelPath) {
    size_t len = SDL_strlen(modelPath);
    const char* dot = SDL_strrchr(modelPath, '.');
    size_t stem = dot ? (size_t)(dot - modelPath) : len;
    char* glossPath = SDL_malloc(stem + sizeof("_gloss.png"));
    SDL_memcpy(glossPath, modelPath, stem);
    SDL_memcpy(glossPath + stem, "_gloss.png", sizeof("_gloss.png"));

    SDL_GPUTexture* texture = NULL;
    if (SDL_GetPathInfo(glossPath, NULL)) {
        SDL_IOStream* io = SDL_IOFromFile(glossPath, "rb");
        if (io != NULL) {
            texture = textureFromIO(device, io, "Gloss mask", SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, NULL);
        }
    } else {
        SDL_Log("No gloss mask (%s)", glossPath);
    }
    SDL_free(glossPath);
    return texture;
}

static SDL_GPUTexture* solidTexture(SDL_GPUDevice* device, Uint8 r, Uint8 g, Uint8 b, SDL_GPUTextureFormat format) {
    const Uint8 pixel[4] = {r, g, b, 255};
    return uploadTexture(device, pixel, 1, 1, format);
}

/* State while loading materials: a cache so an image used by several materials (or slots) is
   decoded once, and the neutral stand-ins shared by all materials. */
typedef struct {
    const cgltf_image* image;
    SDL_GPUTextureFormat format;
    SDL_GPUTexture* texture;
    TextureStats stats;
} CachedTexture;

typedef struct {
    SDL_GPUDevice* device;
    Model* model;
    CachedTexture* cache;
    size_t cacheCount;
    SDL_GPUTexture* neutral[MODEL_TEXTURE_COUNT];  /* stand-in per slot */
} MaterialLoader;

static void ownTexture(Model* model, SDL_GPUTexture* texture) {
    model->textures = SDL_realloc(model->textures, (model->textureCount + 1) * sizeof(SDL_GPUTexture*));
    model->textures[model->textureCount++] = texture;
}

/* Texture for a glTF texture reference, decoded once per (image, format). NULL if absent. */
static SDL_GPUTexture* cachedTexture(MaterialLoader* loader, const cgltf_texture* tex, const char* what,
                                     SDL_GPUTextureFormat format, TextureStats* stats) {
    if (tex == NULL || tex->image == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < loader->cacheCount; i++) {
        CachedTexture* c = &loader->cache[i];
        if (c->image == tex->image && c->format == format) {
            if (stats != NULL) {
                *stats = c->stats;
            }
            return c->texture;
        }
    }
    TextureStats local = {0};
    SDL_GPUTexture* texture = loadTexture(loader->device, tex, what, format, &local);
    if (texture == NULL) {
        return NULL;
    }
    ownTexture(loader->model, texture);
    loader->cache = SDL_realloc(loader->cache, (loader->cacheCount + 1) * sizeof(CachedTexture));
    loader->cache[loader->cacheCount++] = (CachedTexture){tex->image, format, texture, local};
    if (stats != NULL) {
        *stats = local;
    }
    return texture;
}

/* Factors and textures of one glTF material. Color data (base color) is sRGB-encoded;
   normals, roughness etc. are plain data. */
static void loadMaterial(MaterialLoader* loader, const cgltf_material* mat, ModelMaterialData* out) {
    const SDL_GPUTextureFormat srgb = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB;
    const SDL_GPUTextureFormat linear = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    ModelMaterial* m = &out->factors;
    glm_vec4_one(m->baseColorFactor);
    m->metallicFactor = 0.0f;
    m->roughnessFactor = 1.0f;
    m->normalScale = 1.0f;
    m->occlusionStrength = 1.0f;

    if (mat != NULL) {
        const char* name = mat->name ? mat->name : "?";
        const cgltf_pbr_metallic_roughness* pbr = &mat->pbr_metallic_roughness;
        if (mat->has_pbr_metallic_roughness) {
            glm_vec4_ucopy((float*)pbr->base_color_factor, m->baseColorFactor);
            m->metallicFactor = pbr->metallic_factor;
            m->roughnessFactor = pbr->roughness_factor;
        }
        if (mat->normal_texture.texture != NULL) {
            m->normalScale = mat->normal_texture.scale;
        }
        if (mat->occlusion_texture.texture != NULL) {
            m->occlusionStrength = mat->occlusion_texture.scale;  /* cgltf stores strength in .scale */
        }

        out->textures[MODEL_TEXTURE_BASE_COLOR] =
            cachedTexture(loader, pbr->base_color_texture.texture, "Base color", srgb, NULL);
        out->textures[MODEL_TEXTURE_NORMAL] =
            cachedTexture(loader, mat->normal_texture.texture, "Normal", linear, NULL);
        TextureStats mrStats = {0};
        out->textures[MODEL_TEXTURE_METAL_ROUGH] =
            cachedTexture(loader, pbr->metallic_roughness_texture.texture, "Metal/rough", linear, &mrStats);
        out->textures[MODEL_TEXTURE_OCCLUSION] =
            cachedTexture(loader, mat->occlusion_texture.texture, "Occlusion", linear, NULL);

        /* Occlusion packed into the metal/rough image, with constant roughness and a red channel
           that is mostly hard black AND hard white: use it as a hair/skin hint */
        const cgltf_texture* occ = mat->occlusion_texture.texture;
        const cgltf_texture* mr = pbr->metallic_roughness_texture.texture;
        if (occ != NULL && mr != NULL && occ->image == mr->image && out->textures[MODEL_TEXTURE_METAL_ROUGH]) {
            float blackWhite = mrStats.redBlackFraction + mrStats.redWhiteFraction;
            out->regionMask = (mrStats.greenMax - mrStats.greenMin) < 0.02f && blackWhite > 0.7f
                              && mrStats.redBlackFraction > 0.1f && mrStats.redWhiteFraction > 0.1f;
            SDL_Log("Material '%s': roughness %.2f..%.2f, occlusion %.0f%% black + %.0f%% white -> %s", name,
                    mrStats.greenMin, mrStats.greenMax,
                    mrStats.redBlackFraction * 100.0f, mrStats.redWhiteFraction * 100.0f,
                    out->regionMask ? "treating occlusion as hair/skin mask" : "real occlusion");
        }
    }

    for (int i = 0; i < MODEL_TEXTURE_COUNT; i++) {
        if (out->textures[i] == NULL) {
            out->textures[i] = loader->neutral[i];
        }
    }
}

/* All materials of the file plus a default one (for primitives without a material).
   The optional gloss mask next to the model is used by every material. */
static bool loadMaterials(SDL_GPUDevice* device, const cgltf_data* data, const char* path, Model* out) {
    const SDL_GPUTextureFormat srgb = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB;
    const SDL_GPUTextureFormat linear = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    MaterialLoader loader = {.device = device, .model = out};

    SDL_GPUTexture* gloss = loadGlossMask(device, path);
    loader.neutral[MODEL_TEXTURE_BASE_COLOR] = solidTexture(device, 255, 255, 255, srgb);  /* x factor */
    loader.neutral[MODEL_TEXTURE_NORMAL] = solidTexture(device, 128, 128, 255, linear);    /* flat */
    loader.neutral[MODEL_TEXTURE_METAL_ROUGH] = solidTexture(device, 255, 255, 255, linear); /* x factors */
    loader.neutral[MODEL_TEXTURE_OCCLUSION] = solidTexture(device, 255, 255, 255, linear);  /* no occlusion */
    loader.neutral[MODEL_TEXTURE_GLOSS] = gloss ? gloss : solidTexture(device, 0, 0, 0, linear); /* no gloss */
    for (int i = 0; i < MODEL_TEXTURE_COUNT; i++) {
        if (loader.neutral[i] == NULL) {
            return false;
        }
        ownTexture(out, loader.neutral[i]);
    }

    out->materialCount = (Uint32)data->materials_count + 1;
    out->materials = SDL_calloc(out->materialCount, sizeof(ModelMaterialData));
    for (Uint32 i = 0; i < out->materialCount; i++) {
        const cgltf_material* mat = i < data->materials_count ? &data->materials[i] : NULL;
        loadMaterial(&loader, mat, &out->materials[i]);
        /* The gloss mask is model-wide, not part of glTF */
        out->materials[i].textures[MODEL_TEXTURE_GLOSS] = loader.neutral[MODEL_TEXTURE_GLOSS];
        out->regionMask |= out->materials[i].regionMask;
    }
    SDL_free(loader.cache);
    return true;
}

/* Animation clips: keyframes per node property. Morph target weights are not supported. */
static void loadClips(const cgltf_data* data, Model* out) {
    out->clipCount = (Uint32)data->animations_count;
    out->clips = SDL_calloc(SDL_max(out->clipCount, 1), sizeof(ModelClip));
    for (Uint32 a = 0; a < out->clipCount; a++) {
        const cgltf_animation* anim = &data->animations[a];
        ModelClip* clip = &out->clips[a];

        /* Exporters often prefix names ("Armature|Armature|Walk"): keep the part after the last '|' */
        const char* name = anim->name ? anim->name : "clip";
        const char* bar = SDL_strrchr(name, '|');
        SDL_strlcpy(clip->name, bar ? bar + 1 : name, sizeof(clip->name));

        clip->channels = SDL_calloc(SDL_max(anim->channels_count, 1), sizeof(ModelChannel));
        for (cgltf_size c = 0; c < anim->channels_count; c++) {
            const cgltf_animation_channel* src = &anim->channels[c];
            const cgltf_animation_sampler* sampler = src->sampler;
            if (src->target_node == NULL || sampler == NULL) {
                continue;
            }
            ModelChannelPath path;
            int n;
            switch (src->target_path) {
            case cgltf_animation_path_type_translation: path = MODEL_PATH_TRANSLATION; n = 3; break;
            case cgltf_animation_path_type_rotation:    path = MODEL_PATH_ROTATION;    n = 4; break;
            case cgltf_animation_path_type_scale:       path = MODEL_PATH_SCALE;       n = 3; break;
            default: continue;  /* morph target weights */
            }

            Uint32 keys = (Uint32)sampler->input->count;
            if (keys == 0) {
                continue;
            }
            ModelChannel* ch = &clip->channels[clip->channelCount++];
            ch->node = (Uint32)(src->target_node - data->nodes);
            ch->path = path;
            ch->step = sampler->interpolation == cgltf_interpolation_type_step;
            ch->keyCount = keys;
            ch->times = SDL_malloc(keys * sizeof(float));
            cgltf_accessor_unpack_floats(sampler->input, ch->times, keys);

            /* Cubic splines store (in-tangent, value, out-tangent) per key: keep just the values
               and interpolate linearly, which is close enough for most clips */
            bool cubic = sampler->interpolation == cgltf_interpolation_type_cubic_spline;
            size_t outFloats = sampler->output->count * (size_t)n;
            float* raw = SDL_malloc(outFloats * sizeof(float));
            cgltf_accessor_unpack_floats(sampler->output, raw, outFloats);
            ch->values = SDL_malloc((size_t)keys * n * sizeof(float));
            for (Uint32 k = 0; k < keys; k++) {
                const float* srcValue = raw + ((cubic ? 3 * k + 1 : k) * (size_t)n);
                if ((cubic ? 3 * k + 1 : k) < sampler->output->count) {
                    SDL_memcpy(ch->values + k * n, srcValue, n * sizeof(float));
                }
            }
            SDL_free(raw);
            clip->duration = SDL_max(clip->duration, ch->times[keys - 1]);
        }
    }
}

/* Bounds of the model in its rest pose (skinned vertices placed by the skeleton) */
static void computeBounds(Model* model, const ModelVertex* vertices, size_t count) {
    mat4* palette = SDL_malloc(MODEL_MAX_JOINTS * sizeof(mat4));
    modelComputeJoints(model, -1, 0.0f, palette);
    glm_vec3_fill(model->boundsMin, FLT_MAX);
    glm_vec3_fill(model->boundsMax, -FLT_MAX);
    for (size_t i = 0; i < count; i++) {
        const ModelVertex* v = &vertices[i];
        vec3 p;
        float wsum = v->weights[0] + v->weights[1] + v->weights[2] + v->weights[3];
        if (wsum > 0.0f) {
            glm_vec3_zero(p);
            for (int k = 0; k < 4; k++) {
                if (v->weights[k] > 0.0f) {
                    vec3 q;
                    glm_mat4_mulv3(palette[(int)v->joints[k]], (float*)v->position, 1.0f, q);
                    glm_vec3_muladds(q, v->weights[k], p);
                }
            }
        } else {
            glm_vec3_copy((float*)v->position, p);
        }
        glm_vec3_minv(model->boundsMin, p, model->boundsMin);
        glm_vec3_maxv(model->boundsMax, p, model->boundsMax);
    }
    SDL_free(palette);
}

bool loadModel(SDL_GPUDevice* device, const char* path, Model* out) {
    SDL_zerop(out);

    cgltf_options options = {0};
    cgltf_data* data = NULL;
    if (cgltf_parse_file(&options, path, &data) != cgltf_result_success) {
        SDL_Log("Failed to parse model '%s'", path);
        return false;
    }
    if (cgltf_load_buffers(&options, data, path) != cgltf_result_success) {
        SDL_Log("Failed to load buffers for model '%s'", path);
        cgltf_free(data);
        return false;
    }

    size_t vertexCount, indexCount, primitiveCount;
    countGeometry(data, &vertexCount, &indexCount, &primitiveCount);
    if (vertexCount == 0 || indexCount == 0) {
        SDL_Log("Model '%s' contains no triangle meshes", path);
        cgltf_free(data);
        return false;
    }

    Uint32* skinOffset = SDL_calloc(SDL_max(data->skins_count, 1), sizeof(Uint32));
    Uint32* nodeJoint = SDL_calloc(SDL_max(data->nodes_count, 1), sizeof(Uint32));
    buildSkeleton(data, out, skinOffset, nodeJoint);
    loadClips(data, out);

    ModelVertex* vertices = SDL_malloc(vertexCount * sizeof(ModelVertex));
    Uint32* indices = SDL_malloc(indexCount * sizeof(Uint32));
    out->submeshes = SDL_malloc(primitiveCount * sizeof(ModelSubmesh));
    readGeometry(data, skinOffset, nodeJoint, vertices, indices, out->submeshes, &out->submeshCount);
    SDL_free(skinOffset);
    SDL_free(nodeJoint);
    computeBounds(out, vertices, vertexCount);

    bool materialOk = loadMaterials(device, data, path, out);
    cgltf_free(data);

    bool ok = uploadBuffers(device, out,
                            vertices, (Uint32)(vertexCount * sizeof(ModelVertex)),
                            indices, (Uint32)(indexCount * sizeof(Uint32)));
    SDL_free(vertices);
    SDL_free(indices);
    if (!ok || !materialOk) {
        releaseModel(device, out);
        return false;
    }

    out->indexCount = (Uint32)indexCount;
    SDL_Log("Loaded '%s': %zu vertices, %zu triangles, %u materials, %u draw ranges", path, vertexCount,
            indexCount / 3, out->materialCount - 1, out->submeshCount);
    if (out->clipCount > 0) {
        SDL_Log("  %u joints, %u animation clips:", out->jointCount, out->clipCount);
        for (Uint32 c = 0; c < out->clipCount; c++) {
            SDL_Log("    %u: %s (%.2f s)", c + 1, out->clips[c].name, out->clips[c].duration);
        }
    }
    return true;
}

void releaseModel(SDL_GPUDevice* device, Model* model) {
    if (model->vertexBuffer) {
        SDL_ReleaseGPUBuffer(device, model->vertexBuffer);
    }
    if (model->indexBuffer) {
        SDL_ReleaseGPUBuffer(device, model->indexBuffer);
    }
    for (Uint32 i = 0; i < model->textureCount; i++) {
        SDL_ReleaseGPUTexture(device, model->textures[i]);
    }
    SDL_free(model->textures);
    SDL_free(model->materials);
    SDL_free(model->submeshes);
    for (Uint32 c = 0; c < model->clipCount; c++) {
        for (Uint32 ch = 0; ch < model->clips[c].channelCount; ch++) {
            SDL_free(model->clips[c].channels[ch].times);
            SDL_free(model->clips[c].channels[ch].values);
        }
        SDL_free(model->clips[c].channels);
    }
    SDL_free(model->clips);
    SDL_free(model->nodes);
    SDL_free(model->nodeOrder);
    SDL_free(model->jointNodes);
    SDL_free(model->inverseBind);
    SDL_free(model->worldScratch);
    SDL_zerop(model);
}

/* --- Animation ------------------------------------------------------------------------- */

/* Value of a channel at time t: between the two surrounding keys, linear (slerp for rotations) */
static void sampleChannel(const ModelChannel* ch, float t, float* out) {
    int n = ch->path == MODEL_PATH_ROTATION ? 4 : 3;
    Uint32 last = ch->keyCount - 1;
    if (ch->keyCount == 1 || t <= ch->times[0]) {
        SDL_memcpy(out, ch->values, n * sizeof(float));
        return;
    }
    if (t >= ch->times[last]) {
        SDL_memcpy(out, ch->values + last * n, n * sizeof(float));
        return;
    }
    Uint32 lo = 0, hi = last;  /* binary search: times[lo] <= t < times[hi] */
    while (hi - lo > 1) {
        Uint32 mid = (lo + hi) / 2;
        if (ch->times[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float* a = ch->values + lo * n;
    const float* b = ch->values + hi * n;
    float f = ch->step ? 0.0f : (t - ch->times[lo]) / (ch->times[hi] - ch->times[lo]);
    if (ch->path == MODEL_PATH_ROTATION) {
        versor qa, qb;
        glm_vec4_ucopy((float*)a, qa);
        glm_vec4_ucopy((float*)b, qb);
        glm_quat_slerp(qa, qb, f, qa);
        glm_quat_normalize(qa);
        SDL_memcpy(out, qa, 4 * sizeof(float));
    } else {
        for (int k = 0; k < n; k++) {
            out[k] = a[k] + (b[k] - a[k]) * f;
        }
    }
}

void modelComputeJoints(Model* model, int clip, float time, mat4* out) {
    if (model->jointCount == 0) {
        return;
    }
    const ModelClip* c = (clip >= 0 && (Uint32)clip < model->clipCount) ? &model->clips[clip] : NULL;
    float t = 0.0f;
    if (c != NULL && c->duration > 0.0f) {
        t = SDL_fmodf(time, c->duration);
    }

    /* World matrix of every node, parents first; animated properties override the rest pose */
    for (Uint32 i = 0; i < model->nodeCount; i++) {
        Uint32 n = model->nodeOrder[i];
        const ModelNode* node = &model->nodes[n];
        mat4 local;
        if (node->hasMatrix) {
            glm_mat4_copy((vec4*)node->matrix, local);
        } else {
            vec3 translation, scale;
            versor rotation;
            glm_vec3_copy((float*)node->translation, translation);
            glm_vec4_copy((float*)node->rotation, rotation);
            glm_vec3_copy((float*)node->scale, scale);
            if (c != NULL) {
                for (Uint32 k = 0; k < c->channelCount; k++) {
                    const ModelChannel* ch = &c->channels[k];
                    if (ch->node != n) {
                        continue;
                    }
                    float* target = ch->path == MODEL_PATH_TRANSLATION ? translation
                                  : ch->path == MODEL_PATH_ROTATION ? rotation : scale;
                    sampleChannel(ch, t, target);
                }
            }
            /* local = T * R * S */
            glm_translate_make(local, translation);
            glm_quat_rotate(local, rotation, local);
            glm_scale(local, scale);
        }
        if (node->parent >= 0) {
            glm_mat4_mul(model->worldScratch[node->parent], local, model->worldScratch[n]);
        } else {
            glm_mat4_copy(local, model->worldScratch[n]);
        }
    }

    for (Uint32 j = 0; j < model->jointCount; j++) {
        glm_mat4_mul(model->worldScratch[model->jointNodes[j]], model->inverseBind[j], out[j]);
    }
}

int modelFindClip(const Model* model, const char* text) {
    for (Uint32 c = 0; c < model->clipCount; c++) {
        if (SDL_strcasestr(model->clips[c].name, text) != NULL) {
            return (int)c;
        }
    }
    return -1;
}
