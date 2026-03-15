struct VertexOutput {
    float4 position : SV_POSITION;
    float4 color : COLOR;
};

/* The fragment shader takes the output of the vertex shader as its input */
float4 main(VertexOutput input) : SV_Target0
{
    /* SV_Target0 tells the GPU to write this color to the first color attachment 
       (which is our swapchain texture/screen) */
    return input.color;
}
