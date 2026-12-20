// Draws anti-aliased SDF line segments with configurable line thickness and contrast border
// stroke width, supporting world-to-world segments, screen-offset vectors, and lock pulses.

import etch_gpu;

struct LineInstance {
    float4 color;       // linear RGBA (straight alpha)
    float2 a;           // world meters
    float2 b;           // world meters, or screen-pixel offset (+x east, +y north) if FLAG_SCREEN_OFFSET
    float widthPx;      // inner line thickness in physical pixels
    uint flags;
    float strokePx;     // outer contrast border thickness in physical pixels (0 = none)
    float strokeAlpha;  // opacity of the contrast border
};

struct Lines {
    GpuSlice<LineInstance> instances;
    float2 origin;     // world point at top-left of viewport, meters
    float2 worldToPx;  // meters to physical pixels (y negated so north is up)
    float2 pxToNdc;    // physical pixels to NDC
    float time;        // elapsed seconds for pulse animation
    float padding;
};

[[vk::push_constant]] ConstantBuffer<Lines> lines;

static const uint FLAG_SCREEN_OFFSET = 1u << 0u;
static const uint FLAG_PULSE         = 1u << 1u;

struct VertexOut {
    float4 position : SV_Position;
    float2 local : TEXCOORD0; // (along segment px, across segment px)
    nointerpolation float4 color : COLOR0;
    nointerpolation float segLen : TEXCOORD1;
    nointerpolation float halfWidth : TEXCOORD2;
    nointerpolation float strokePx : TEXCOORD3;
    nointerpolation float strokeAlpha : TEXCOORD4;
    nointerpolation uint flags : TEXCOORD5;
};

[shader("vertex")]
VertexOut vertexMain(uint id: SV_VulkanVertexID, uint index: SV_VulkanInstanceID) {
    LineInstance inst = lines.instances.data[index];
    float2 pa = (inst.a - lines.origin) * lines.worldToPx;
    float2 pb = ((inst.flags & FLAG_SCREEN_OFFSET) != 0u)
        ? (pa + float2(inst.b.x, -inst.b.y))
        : ((inst.b - lines.origin) * lines.worldToPx);

    float2 dir = pb - pa;
    float segLen = length(dir);

    VertexOut out;
    out.color = inst.color;
    out.segLen = segLen;
    out.halfWidth = inst.widthPx * 0.5;
    out.strokePx = inst.strokePx;
    out.strokeAlpha = inst.strokeAlpha;
    out.flags = inst.flags;

    if (segLen < 0.25) {
        out.position = float4(2.0, 2.0, 0.0, 1.0);
        out.local = float2(0.0);
        return out;
    }

    float2 tangent = dir / segLen;
    float2 normal = float2(-tangent.y, tangent.x);
    float border = (inst.strokeAlpha > 0.0) ? inst.strokePx : 0.0;
    float pad = out.halfWidth + border + 1.5;

    float along = ((id & 1u) == 0u) ? -pad : (segLen + pad);
    float across = ((id >> 1u) == 0u) ? -pad : pad;
    float2 screenPos = pa + tangent * along + normal * across;

    out.position = float4(screenPos * lines.pxToNdc - 1.0, 0.0, 1.0);
    out.local = float2(along, across);
    return out;
}

float4 over(float4 src, float4 dst) {
    return src + dst * (1.0 - src.a);
}

[shader("fragment")]
float4 fragmentMain(VertexOut in) : SV_Target {
    float cx = clamp(in.local.x, 0.0, in.segLen);
    float d = length(in.local - float2(cx, 0.0)) - in.halfWidth;

    float4 outColor = float4(0.0);
    if (in.strokeAlpha > 0.0 && in.strokePx > 0.001) {
        float haloAlpha = saturate(0.5 - (d - in.strokePx)) * in.strokeAlpha;
        float3 haloRgb = float3(0.008, 0.012, 0.020);
        outColor = over(float4(haloRgb * haloAlpha, haloAlpha), outColor);
    }

    float lineAlpha = saturate(0.5 - d);
    float3 rgb = in.color.rgb;
    float a = lineAlpha * in.color.a;

    if ((in.flags & FLAG_PULSE) != 0u) {
        // Traveling wave moving from locker (0) toward target (segLen).
        float wave = 0.5 + 0.5 * sin((in.local.x / 52.0 - lines.time * 2.2) * 6.2831853);
        float crest = wave * wave;
        rgb = lerp(rgb, float3(1.0), 0.35 * crest);
        a *= (0.32 + 0.68 * crest);
    }

    outColor = over(float4(rgb * a, a), outColor);
    if (outColor.a <= 0.001) {
        discard;
    }
    return outColor;
}
