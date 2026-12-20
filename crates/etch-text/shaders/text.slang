// Draws glyphs from atlas pages: one quad per instance, tinted by its color.

import etch_gpu;

// One rasterized glyph. Pairs of 16-bit values share a uint: x or width in the low half, y or
// height in the high half.
struct Glyph {
    uint origin;  // top-left corner in the page, texels
    uint size;
    uint offset;  // signed; from the pen position to the top-left corner, texels
    uint texture; // bindless slot of the page
};

struct Instance {
    float2 pen; // pen position on the baseline, pixels from the top-left of the frame
    uint glyph; // index into the glyph table
    uint color; // sRGB with straight alpha, red in the low byte
};

struct Text {
    GpuSlice<Instance> instances;
    GpuSlice<Glyph> glyphs;
    float2 toNdc; // pixels to NDC
    float scale;  // displayed size over the size the glyphs were rasterized at
    float padding;
};

[[vk::push_constant]] ConstantBuffer<Text> text;

struct VertexOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0; // linear, premultiplied
    nointerpolation uint texture : TEXCOORD1;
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
    Instance instance = text.instances.data[index];
    Glyph glyph = text.glyphs.data[instance.glyph];
    float2 origin = float2(glyph.origin & 0xffff, glyph.origin >> 16);
    float2 size = float2(glyph.size & 0xffff, glyph.size >> 16);
    // Shifting up and back down as a signed value restores the sign of each half.
    float2 offset = float2(int(glyph.offset << 16) >> 16, int(glyph.offset) >> 16);

    float2 corner = float2(id & 1, id >> 1);
    float2 pixel = instance.pen + (offset + corner * size) * text.scale;
    uint width, height;
    textures[NonUniformResourceIndex(glyph.texture)].GetDimensions(width, height);

    VertexOut out;
    out.position = float4(pixel * text.toNdc - 1.0, 0.0, 1.0);
    out.uv = (origin + corner * size) / float2(width, height);
    out.color = unpackColor(instance.color);
    out.texture = glyph.texture;
    return out;
}

[shader("fragment")]
float4 fragmentMain(VertexOut in) : SV_Target {
    float coverage = textures[NonUniformResourceIndex(in.texture)].Sample(linearSampler, in.uv).r;
    return in.color * coverage;
}
