struct ShaderMatrices
{
    float4x4 mvp;
    float4x4 model;
};

/* SDL_GPU (SPIR-V) convention: vertex-stage uniform buffers live in
   descriptor set 1 -> space1. Slot b0 == SDL_PushGPUVertexUniformData(cmd, 0, ...) */
ConstantBuffer<ShaderMatrices> ubo : register(b0, space1);

/* Joint palette for skinned models (slot 1). Must match MODEL_MAX_JOINTS in model.h. */
#define MAX_JOINTS 128
struct JointParams
{
    float4x4 joints[MAX_JOINTS];
};
ConstantBuffer<JointParams> skin : register(b1, space1);

/* SDL_shadercross maps TEXCOORDn to vertex attribute location n,
   matching the vertex_attributes in createPipeline() */
struct VertexInput
{
    float3 position : TEXCOORD0;
    float3 normal   : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float4 joints   : TEXCOORD3;
    float4 weights  : TEXCOORD4;
};

struct VertexOutput
{
    float4 position : SV_POSITION;
    float3 normal   : TEXCOORD0;
    float2 uv       : TEXCOORD1;
    float3 worldPos : TEXCOORD2;
};

/* Weighted mix of up to four joint matrices ("linear blend skinning") */
float4x4 skinMatrix(float4 joints, float4 weights)
{
    return skin.joints[(uint)joints.x] * weights.x
         + skin.joints[(uint)joints.y] * weights.y
         + skin.joints[(uint)joints.z] * weights.z
         + skin.joints[(uint)joints.w] * weights.w;
}

VertexOutput main(VertexInput input)
{
    VertexOutput output;

    /* Skinned vertices follow their joints; rigid geometry has all weights 0 and is left as is */
    float3 position = input.position;
    float3 normal = input.normal;
    if (dot(input.weights, float4(1.0, 1.0, 1.0, 1.0)) > 0.0)
    {
        float4x4 m = skinMatrix(input.joints, input.weights);
        position = mul(m, float4(position, 1.0)).xyz;
        normal = mul((float3x3)m, normal);
    }

    /* cglm matrices are column-major, so it's matrix * vector */
    output.position = mul(ubo.mvp, float4(position, 1.0));

    /* The model matrix is rotation + uniform scale, so it can transform normals directly */
    output.normal = mul((float3x3)ubo.model, normal);

    output.uv = input.uv;
    output.worldPos = mul(ubo.model, float4(position, 1.0)).xyz;

    return output;
}
