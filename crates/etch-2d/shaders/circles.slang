// Draws anti-aliased SDF world-space rings and discs with configurable line thickness,
// outer contrast border stroke width, and optional interior fill.

import etch_gpu;

struct CircleInstance {
    float4 color;    // ring linear RGBA (straight alpha)
    float2 center;   // world meters
    float radiusM;   // world meters
    float widthPx;   // inner ring line thickness in physical pixels
    float haloAlpha; // contrast border opacity (0 = off)
    float fillAlpha; // translucent interior fill opacity (0 = outline only)
    float strokePx;  // outer contrast border thickness in physical pixels (0 = none)
    uint padding;
};

struct Circles {
    GpuSlice<CircleInstance> instances;
    float2 origin;      // world point at top-left of viewport, meters
    float2 worldToPx;   // meters to physical pixels (y negated so north is up)
    float2 pxToNdc;     // physical pixels to NDC
    float2 viewportPx;  // viewport size in physical pixels
    float scalePxPerM;  // camera.scale()
    float padding;
};

[[vk::push_constant]] ConstantBuffer<Circles> circles;

struct VertexOut {
    float4 position : SV_Position;
    float2 fromCenter : TEXCOORD0; // physical pixels from circle center
    nointerpolation float4 color : COLOR0;
    nointerpolation float radiusPx : TEXCOORD1;
    nointerpolation float halfWidth : TEXCOORD2;
    nointerpolation float haloAlpha : TEXCOORD3;
    nointerpolation float fillAlpha : TEXCOORD4;
    nointerpolation float strokePx : TEXCOORD5;
};

[shader("vertex")]
VertexOut vertexMain(uint id: SV_VulkanVertexID, uint index: SV_VulkanInstanceID) {
    CircleInstance inst = circles.instances.data[index];
    float2 centerPx = (inst.center - circles.origin) * circles.worldToPx;
    float radiusPx = inst.radiusM * circles.scalePxPerM;
    float halfWidth = inst.widthPx * 0.5;
    float border = (inst.haloAlpha > 0.0) ? inst.strokePx : 0.0;
    float extent = radiusPx + halfWidth + border + 2.0;

    // Clip bounding box to the viewport so huge zoomed-in rings stay fast to rasterize.
    float2 bMin = max(centerPx - extent, float2(-2.0));
    float2 bMax = min(centerPx + extent, circles.viewportPx + 2.0);

    VertexOut out;
    out.color = inst.color;
    out.radiusPx = radiusPx;
    out.halfWidth = halfWidth;
    out.haloAlpha = inst.haloAlpha;
    out.fillAlpha = inst.fillAlpha;
    out.strokePx = inst.strokePx;

    if (radiusPx < 0.5 || bMin.x >= bMax.x || bMin.y >= bMax.y) {
        out.position = float4(2.0, 2.0, 0.0, 1.0);
        out.fromCenter = float2(0.0);
        return out;
    }

    float2 corner = float2(id & 1u, id >> 1u);
    float2 screenPos = lerp(bMin, bMax, corner);
    out.position = float4(screenPos * circles.pxToNdc - 1.0, 0.0, 1.0);
    out.fromCenter = screenPos - centerPx;
    return out;
}

float4 over(float4 src, float4 dst) {
    return src + dst * (1.0 - src.a);
}

[shader("fragment")]
float4 fragmentMain(VertexOut in) : SV_Target {
    float dist = length(in.fromCenter);
    float dFill = dist - in.radiusPx;
    float dRing = abs(dFill) - in.halfWidth;

    float4 outColor = float4(0.0);

    // 1. Optional translucent interior fill.
    if (in.fillAlpha > 0.0) {
        float fa = saturate(0.5 - dFill) * in.fillAlpha;
        outColor = over(float4(in.color.rgb * fa, fa), outColor);
    }

    // 2. Optional dark contrast border stroke around the ring line.
    if (in.haloAlpha > 0.0 && in.strokePx > 0.001) {
        float ha = saturate(0.5 - (dRing - in.strokePx)) * in.haloAlpha;
        float3 haloRgb = float3(0.008, 0.012, 0.020);
        outColor = over(float4(haloRgb * ha, ha), outColor);
    }

    // 3. Crisp anti-aliased ring line.
    float sa = saturate(0.5 - dRing) * in.color.a;
    outColor = over(float4(in.color.rgb * sa, sa), outColor);

    if (outColor.a <= 0.001) {
        discard;
    }
    return outColor;
}
