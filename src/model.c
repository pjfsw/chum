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
static void countGeometry(const cgltf_data* data, size_t* vertexCount, size_t* indexCount) {
    *vertexCount = 0;
    *indexCount = 0;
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
        }
    }
}

/* Second pass: read the vertices (with node transform applied) and indices. */
static void readGeometry(const cgltf_data* data, ModelVertex* vertices, Uint32* indices, vec3 bmin, vec3 bmax) {
    size_t vbase = 0, ibase = 0;
    glm_vec3_fill(bmin, FLT_MAX);
    glm_vec3_fill(bmax, -FLT_MAX);

    for (cgltf_size n = 0; n < data->nodes_count; n++) {
        const cgltf_node* node = &data->nodes[n];
        if (node->mesh == NULL) {
            continue;
        }

        /* cgltf matrices are column-major, same as cglm */
        mat4 world;
        cgltf_node_transform_world(node, (float*)world);
        mat3 normalMat;
        glm_mat4_pick3(world, normalMat);
        glm_mat3_inv(normalMat, normalMat);
        glm_mat3_transpose(normalMat);

        for (cgltf_size p = 0; p < node->mesh->primitives_count; p++) {
            const cgltf_primitive* prim = &node->mesh->primitives[p];
            const cgltf_accessor* pos = findAttribute(prim, cgltf_attribute_type_position);
            const cgltf_accessor* nrm = findAttribute(prim, cgltf_attribute_type_normal);
            const cgltf_accessor* uv = findAttribute(prim, cgltf_attribute_type_texcoord);
            if (prim->type != cgltf_primitive_type_triangles || pos == NULL) {
                continue;
            }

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
                glm_vec3_minv(bmin, v->position, bmin);
                glm_vec3_maxv(bmax, v->position, bmax);
            }

            size_t icount = prim->indices ? prim->indices->count : pos->count;
            for (size_t i = 0; i < icount; i++) {
                size_t idx = prim->indices ? cgltf_accessor_read_index(prim->indices, i) : i;
                indices[ibase + i] = (Uint32)(vbase + idx);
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

/* Decodes one glTF texture into a GPU texture. Only images embedded in the file
   (all .glb exports) are supported. Returns NULL if there is no usable image. */
static SDL_GPUTexture* loadTexture(SDL_GPUDevice* device, const cgltf_texture* tex, const char* what,
                                   SDL_GPUTextureFormat format) {
    if (tex == NULL || tex->image == NULL) {
        return NULL;
    }
    const cgltf_buffer_view* view = tex->image->buffer_view;
    if (view == NULL || view->buffer->data == NULL) {
        SDL_Log("%s image is not embedded (uri '%s'), skipping", what, tex->image->uri ? tex->image->uri : "?");
        return NULL;
    }

    /* SDL_image detects PNG/JPEG from the bytes */
    const Uint8* bytes = (const Uint8*)view->buffer->data + view->offset;
    SDL_Surface* decoded = IMG_Load_IO(SDL_IOFromConstMem(bytes, view->size), true);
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

static SDL_GPUTexture* solidTexture(SDL_GPUDevice* device, Uint8 r, Uint8 g, Uint8 b, SDL_GPUTextureFormat format) {
    const Uint8 pixel[4] = {r, g, b, 255};
    return uploadTexture(device, pixel, 1, 1, format);
}

/* Loads the textures and factors of the first PBR material.
   Color data (base color) is sRGB-encoded; normals, roughness etc. are plain data. */
static bool loadMaterial(SDL_GPUDevice* device, const cgltf_data* data, Model* out) {
    const SDL_GPUTextureFormat srgb = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB;
    const SDL_GPUTextureFormat linear = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    ModelMaterial* m = &out->material;
    glm_vec4_one(m->baseColorFactor);
    m->metallicFactor = 0.0f;
    m->roughnessFactor = 1.0f;
    m->normalScale = 1.0f;
    m->occlusionStrength = 1.0f;

    const cgltf_material* mat = NULL;
    for (cgltf_size i = 0; i < data->materials_count && mat == NULL; i++) {
        if (data->materials[i].has_pbr_metallic_roughness) {
            mat = &data->materials[i];
        }
    }

    if (mat != NULL) {
        const cgltf_pbr_metallic_roughness* pbr = &mat->pbr_metallic_roughness;
        glm_vec4_ucopy((float*)pbr->base_color_factor, m->baseColorFactor);
        m->metallicFactor = pbr->metallic_factor;
        m->roughnessFactor = pbr->roughness_factor;
        if (mat->normal_texture.texture != NULL) {
            m->normalScale = mat->normal_texture.scale;
        }
        if (mat->occlusion_texture.texture != NULL) {
            m->occlusionStrength = mat->occlusion_texture.scale;  /* cgltf stores strength in .scale */
        }

        out->textures[MODEL_TEXTURE_BASE_COLOR] =
            loadTexture(device, pbr->base_color_texture.texture, "Base color", srgb);
        out->textures[MODEL_TEXTURE_NORMAL] =
            loadTexture(device, mat->normal_texture.texture, "Normal", linear);
        out->textures[MODEL_TEXTURE_METAL_ROUGH] =
            loadTexture(device, pbr->metallic_roughness_texture.texture, "Metal/rough", linear);

        /* Occlusion is usually packed into the same image as metal/rough: share it */
        const cgltf_texture* occ = mat->occlusion_texture.texture;
        const cgltf_texture* mr = pbr->metallic_roughness_texture.texture;
        if (occ != NULL && mr != NULL && occ->image == mr->image && out->textures[MODEL_TEXTURE_METAL_ROUGH]) {
            out->textures[MODEL_TEXTURE_OCCLUSION] = out->textures[MODEL_TEXTURE_METAL_ROUGH];
        } else {
            out->textures[MODEL_TEXTURE_OCCLUSION] = loadTexture(device, occ, "Occlusion", linear);
        }
    }

    /* Neutral stand-ins for anything missing */
    if (out->textures[MODEL_TEXTURE_BASE_COLOR] == NULL) {
        out->textures[MODEL_TEXTURE_BASE_COLOR] = solidTexture(device, 255, 255, 255, srgb);
    }
    if (out->textures[MODEL_TEXTURE_NORMAL] == NULL) {
        out->textures[MODEL_TEXTURE_NORMAL] = solidTexture(device, 128, 128, 255, linear);  /* flat */
    }
    if (out->textures[MODEL_TEXTURE_METAL_ROUGH] == NULL) {
        out->textures[MODEL_TEXTURE_METAL_ROUGH] = solidTexture(device, 255, 255, 255, linear);  /* x factors */
    }
    if (out->textures[MODEL_TEXTURE_OCCLUSION] == NULL) {
        out->textures[MODEL_TEXTURE_OCCLUSION] = solidTexture(device, 255, 255, 255, linear);  /* no occlusion */
    }

    for (int i = 0; i < MODEL_TEXTURE_COUNT; i++) {
        if (out->textures[i] == NULL) {
            return false;
        }
    }
    return true;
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

    size_t vertexCount, indexCount;
    countGeometry(data, &vertexCount, &indexCount);
    if (vertexCount == 0 || indexCount == 0) {
        SDL_Log("Model '%s' contains no triangle meshes", path);
        cgltf_free(data);
        return false;
    }

    ModelVertex* vertices = SDL_malloc(vertexCount * sizeof(ModelVertex));
    Uint32* indices = SDL_malloc(indexCount * sizeof(Uint32));
    readGeometry(data, vertices, indices, out->boundsMin, out->boundsMax);

    bool materialOk = loadMaterial(device, data, out);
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
    SDL_Log("Loaded '%s': %zu vertices, %zu triangles", path, vertexCount, indexCount / 3);
    return true;
}

void releaseModel(SDL_GPUDevice* device, Model* model) {
    if (model->vertexBuffer) {
        SDL_ReleaseGPUBuffer(device, model->vertexBuffer);
    }
    if (model->indexBuffer) {
        SDL_ReleaseGPUBuffer(device, model->indexBuffer);
    }
    for (int i = 0; i < MODEL_TEXTURE_COUNT; i++) {
        if (model->textures[i] == NULL) {
            continue;
        }
        /* Slots can share a texture: release each one once */
        SDL_GPUTexture* tex = model->textures[i];
        for (int j = i; j < MODEL_TEXTURE_COUNT; j++) {
            if (model->textures[j] == tex) {
                model->textures[j] = NULL;
            }
        }
        SDL_ReleaseGPUTexture(device, tex);
    }
    SDL_zerop(model);
}
