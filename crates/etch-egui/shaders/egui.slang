// Renders egui clipped triangle meshes via etch-gpu bindless textures and Buffer Device Address.

import etch_gpu;

struct EguiVertex {
    float2 pos;
    float2 uv;
    uint color; // RGBA8 premultiplied sRGB
    uint padding;
};

struct EguiDraw {
    GpuSlice<EguiVertex> vertices;
    GpuSlice<uint> indices;
    float2 screenSize; // logical points (extent / pixels_per_point)
    uint textureSlot;
    uint srgbOutput;   // 1 if target attachment is sRGB, 0 if UNORM
};

[[vk::push_constant]] ConstantBuffer<EguiDraw> draw;

struct VertexOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

float4 unpackRgba(uint c) {
    return float4(
        float(c & 0xffu),
        float((c >> 8u) & 0xffu),
        float((c >> 16u) & 0xffu),
        float((c >> 24u) & 0xffu)
    ) / 255.0;
}

float3 linearFromSrgb(float3 srgb) {
    float3 low = srgb / 12.92;
    float3 high = pow(max((srgb + 0.055) / 1.055, 0.0), 2.4);
    return select(srgb <= 0.04045, low, high);
}

[shader("vertex")]
VertexOut vertexMain(uint vid: SV_VulkanVertexID) {
    VertexOut out;
    if (vid >= draw.indices.count) {
        out.position = float4(0.0, 0.0, 0.0, 0.0);
        out.uv = float2(0.0, 0.0);
        out.color = float4(0.0, 0.0, 0.0, 0.0);
        return out;
    }
    uint idx = draw.indices.data[vid];
    if (idx >= draw.vertices.count) {
        out.position = float4(0.0, 0.0, 0.0, 0.0);
        out.uv = float2(0.0, 0.0);
        out.color = float4(0.0, 0.0, 0.0, 0.0);
        return out;
    }
    EguiVertex v = draw.vertices.data[idx];
    float2 ndc = float2(
        2.0 * v.pos.x / draw.screenSize.x - 1.0,
        2.0 * v.pos.y / draw.screenSize.y - 1.0
    );
    out.position = float4(ndc, 0.0, 1.0);
    out.uv = v.uv;
    out.color = unpackRgba(v.color);
    return out;
}

[shader("fragment")]
float4 fragmentMain(VertexOut in) : SV_Target {
    float4 tex = textures[draw.textureSlot].Sample(linearSampler, in.uv);
    float4 color = in.color * tex;
    if (draw.srgbOutput != 0u) {
        color.rgb = linearFromSrgb(color.rgb);
    }
    return color;
}
