/* Depth-only pass from the key light's point of view, filling the shadow map */
struct ShadowMatrices
{
    float4x4 lightMvp;   /* light projection * light view * model */
};
ConstantBuffer<ShadowMatrices> ubo : register(b0, space1);

/* Same joint palette as mesh.vert.hlsl, so shadows follow the animation */
#define MAX_JOINTS 128
struct JointParams
{
    float4x4 joints[MAX_JOINTS];
};
ConstantBuffer<JointParams> skin : register(b1, space1);

/* Same vertex buffer as the main pass: position (location 0), joints and weights (1, 2) */
struct VertexInput
{
    float3 position : TEXCOORD0;
    float4 joints   : TEXCOORD1;
    float4 weights  : TEXCOORD2;
};

float4 main(VertexInput input) : SV_Position
{
    float3 position = input.position;
    if (dot(input.weights, float4(1.0, 1.0, 1.0, 1.0)) > 0.0)
    {
        float4x4 m = skin.joints[(uint)input.joints.x] * input.weights.x
                   + skin.joints[(uint)input.joints.y] * input.weights.y
                   + skin.joints[(uint)input.joints.z] * input.weights.z
                   + skin.joints[(uint)input.joints.w] * input.weights.w;
        position = mul(m, float4(position, 1.0)).xyz;
    }
    return mul(ubo.lightMvp, float4(position, 1.0));
}
