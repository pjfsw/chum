struct VertexOutput {
    float4 position : SV_POSITION;
    float4 color : COLOR;
};

VertexOutput main(uint v_id : SV_VertexID) {
    VertexOutput output;
    float2 positions[3] = { float2(0.0, 0.5), float2(0.5, -0.5), float2(-0.5, -0.5) };
    float4 colors[3] = { float4(1,0,0,1), float4(0,1,0,1), float4(0,0,1,1) };

    output.position = float4(positions[v_id], 0.0, 1.0);
    output.color = colors[v_id];
    return output;
}
