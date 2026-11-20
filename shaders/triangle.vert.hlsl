struct ShaderMatrices 
{
    float4x4 mvp;
};

/* SDL_GPU (SPIR-V) convention: vertex-stage uniform buffers live in
   descriptor set 1 -> space1. Slot b0 == SDL_PushGPUVertexUniformData(cmd, 0, ...) */
ConstantBuffer<ShaderMatrices> ubo : register(b0, space1);

struct VertexOutput 
{
    float4 position : SV_POSITION;
    float4 color : COLOR;
};

VertexOutput main(uint v_id : SV_VertexID) 
{
    VertexOutput output;
    
    /* 3D positions for the triangle */
    float3 positions[3] = 
    {
        float3( 0.0,  0.5, 0),
        float3( 0.5, -0.5, 0),
        float3(-0.5, -0.5,0)
    };

    float4 colors[3] = 
    {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0)
    };


    // DEBUG line if broken:
    // output.position = float4(positions[v_id], 1.0);

    /* cglm matrices are column-major, so it's matrix * vector */
    output.position = mul(ubo.mvp, float4(positions[v_id], 1.0));
    output.color = colors[v_id];

    return output;
}