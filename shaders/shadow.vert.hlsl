/* Depth-only pass from the key light's point of view, filling the shadow map */
struct ShadowMatrices
{
    float4x4 lightMvp;   /* light projection * light view * model */
};
ConstantBuffer<ShadowMatrices> ubo : register(b0, space1);

/* Same vertex buffer as the main pass, only the position (location 0) is used */
struct VertexInput
{
    float3 position : TEXCOORD0;
};

float4 main(VertexInput input) : SV_Position
{
    return mul(ubo.lightMvp, float4(input.position, 1.0));
}
