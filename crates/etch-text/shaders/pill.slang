// Draws the rounded boxes behind strings.

import etch_gpu;

struct Pill {
    float4 rect; // left, top, right, bottom; pixels from the top-left of the frame
    uint color;  // sRGB with straight alpha, red in the low byte
    float radius;
    float2 padding;
};

struct Pills {
    GpuSlice<Pill> pills;
    float2 toNdc; // pixels to NDC
    float2 padding;
};

[[vk::push_constant]] ConstantBuffer<Pills> pills;

struct VertexOut {
    float4 position : SV_Position;
    float2 fromCenter : TEXCOORD0; // pixels
    nointerpolation float2 halfSize : TEXCOORD1;
    nointerpolation float radius : TEXCOORD2;
    float4 color : COLOR0; // linear, premultiplied
};

float3 srgbToLinear(float3 srgb) {
    return lerp(srgb / 12.92, pow((srgb + 0.055) / 1.055, 2.4), step(0.04045, srgb));
}

float4 unpackColor(uint packed) {
    float4 color = float4(packed & 0xff, (packed >> 8) & 0xff, (packed >> 16) & 0xff, packed >> 24) / 255.0;
    return float4(srgbToLinear(color.rgb) * color.a, color.a);
}

[shader("vertex")]
VertexOut vertexMain(uint id: SV_VulkanVertexID, uint index: SV_VulkanInstanceID) {
    Pill pill = pills.pills.data[index];
    float2 center = (pill.rect.xy + pill.rect.zw) / 2.0;
    float2 halfSize = (pill.rect.zw - pill.rect.xy) / 2.0;
    // The quad is a pixel larger all round so the antialiased edge is not cut off.
    float2 fromCenter = (float2(id & 1, id >> 1) * 2.0 - 1.0) * (halfSize + 1.0);

    VertexOut out;
    out.position = float4((center + fromCenter) * pills.toNdc - 1.0, 0.0, 1.0);
    out.fromCenter = fromCenter;
    out.halfSize = halfSize;
    out.radius = min(pill.radius, min(halfSize.x, halfSize.y));
    out.color = unpackColor(pill.color);
    return out;
}

[shader("fragment")]
float4 fragmentMain(VertexOut in) : SV_Target {
    // Signed distance to a rounded box: negative inside, in pixels.
    float2 outside = abs(in.fromCenter) - in.halfSize + in.radius;
    float distance = length(max(outside, 0.0)) + min(max(outside.x, outside.y), 0.0) - in.radius;
    return in.color * saturate(0.5 - distance);
}
