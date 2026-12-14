struct ShaderMatrices
{
    float4x4 mvp;
    float4x4 model;
};

/* SDL_GPU (SPIR-V) convention: vertex-stage uniform buffers live in
   descriptor set 1 -> space1. Slot b0 == SDL_PushGPUVertexUniformData(cmd, 0, ...) */
ConstantBuffer<ShaderMatrices> ubo : register(b0, space1);

/* SDL_shadercross maps TEXCOORDn to vertex attribute location n,
   matching the vertex_attributes in createPipeline() */
struct VertexInput
{
    float3 position : TEXCOORD0;
    float3 normal   : TEXCOORD1;
    float2 uv       : TEXCOORD2;
};

struct VertexOutput
{
    float4 position : SV_POSITION;
    float3 normal   : TEXCOORD0;
    float2 uv       : TEXCOORD1;
    float3 worldPos : TEXCOORD2;
};

VertexOutput main(VertexInput input)
{
    VertexOutput output;

    /* cglm matrices are column-major, so it's matrix * vector */
    output.position = mul(ubo.mvp, float4(input.position, 1.0));

    /* The model matrix is rotation + uniform scale, so it can transform normals directly */
    output.normal = mul((float3x3)ubo.model, input.normal);

    output.uv = input.uv;
    output.worldPos = mul(ubo.model, float4(input.position, 1.0)).xyz;

    return output;
}
