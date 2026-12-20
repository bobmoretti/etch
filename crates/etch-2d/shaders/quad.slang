// Draws a textured screen-space rectangle clipped to the viewport.

import etch_gpu;

struct Quad {
    float4 ndc; // top-left xy, bottom-right zw
    float4 uv;
    uint texture;
    float opacity;
};

[[vk::push_constant]] ConstantBuffer<Quad> quad;

struct VertexOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOut vertexMain(uint id: SV_VulkanVertexID) {
    float2 corner = float2(id & 1, id >> 1);
    VertexOut out;
    out.position = float4(lerp(quad.ndc.xy, quad.ndc.zw, corner), 0.0, 1.0);
    out.uv = lerp(quad.uv.xy, quad.uv.zw, corner);
    return out;
}

[shader("fragment")]
float4 fragmentMain(VertexOut in) : SV_Target {
    float4 color = textures[quad.texture].Sample(linearSampler, in.uv);
    color.a *= quad.opacity;
    return color;
}
