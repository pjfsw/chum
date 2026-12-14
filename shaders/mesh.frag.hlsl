/* SDL_GPU (SPIR-V) convention for fragment shaders:
   samplers in descriptor set 2 (space2), uniform buffers in set 3 (space3).
   Texture order matches ModelTextureSlot in model.h */
Texture2D<float4> baseColorTexture  : register(t0, space2);
Texture2D<float4> normalTexture     : register(t1, space2);
Texture2D<float4> metalRoughTexture : register(t2, space2);
Texture2D<float4> occlusionTexture  : register(t3, space2);
SamplerState baseColorSampler  : register(s0, space2);
SamplerState normalSampler     : register(s1, space2);
SamplerState metalRoughSampler : register(s2, space2);
SamplerState occlusionSampler  : register(s3, space2);

Texture2D<float4> glossTexture      : register(t4, space2);
SamplerState glossSampler      : register(s4, space2);

/* Key light shadow map (slot 5), sampled with a depth-comparison sampler */
Texture2D<float> shadowMap : register(t5, space2);
SamplerComparisonState shadowSampler : register(s5, space2);

/* Must match MaterialParams in main.c */
struct MaterialParams
{
    float4 baseColorFactor;
    float  metallicFactor;
    float  roughnessFactor;
    float  normalScale;
    float  occlusionStrength;
    float3 cameraPosition;
    float  encodeSrgb;
    float3 strandDirection;  /* world-space direction long hair runs along */
    float  regionMask;       /* 1: occlusion channel is a hair (0) / skin (1) mask */
};
ConstantBuffer<MaterialParams> material : register(b0, space3);

/* Must match LightParams in main.c. Directions point from the surface towards the light. */
#define MAX_LIGHTS 4
struct Light
{
    float3 direction;
    float  pad0;
    float3 radiance;   /* color * intensity */
    float  pad1;
};
struct LightParams
{
    Light  lights[MAX_LIGHTS];
    float3 ambientSky;
    float  lightCount;
    float3 ambientGround;
    float  exposure;
    float4x4 shadowMatrix;      /* world -> key light clip space */
    float  shadowLight;         /* index of the light that casts shadows, -1 = none */
    float  shadowTexelSize;
    float  shadowNormalOffset;
    float  pad;
};
ConstantBuffer<LightParams> lighting : register(b1, space3);

struct VertexOutput
{
    float4 position : SV_POSITION;
    float3 normal   : TEXCOORD0;
    float2 uv       : TEXCOORD1;
    float3 worldPos : TEXCOORD2;
};

static const float PI = 3.14159265;

/* Normal mapping without stored tangents: build the tangent frame per pixel from the
   screen-space derivatives of position and uv ("cotangent frame", C. Schueler). */
float3 perturbNormal(float3 N, float3 worldPos, float2 uv)
{
    float3 dp1 = ddx(worldPos);
    float3 dp2 = ddy(worldPos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);

    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = rsqrt(max(max(dot(T, T), dot(B, B)), 1e-20));

    float3 t = normalTexture.Sample(normalSampler, uv).xyz * 2.0 - 1.0;
    t.xy *= material.normalScale;
    /* glTF normal maps have +Y "up" in the image, but glTF uv.y grows downwards */
    t.y = -t.y;

    return normalize(t.x * T * invmax + t.y * B * invmax + t.z * N);
}

/* GGX / Cook-Torrance specular, the same model glTF viewers use */
float3 specularGGX(float3 N, float3 V, float3 L, float roughness, float3 F0, out float3 F)
{
    float3 H = normalize(V + L);
    float NdotL = saturate(dot(N, L));
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = saturate(dot(N, H));
    float VdotH = saturate(dot(V, H));

    float a = roughness * roughness;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * d * d);

    float k = a * 0.5;
    float G = (NdotL / (NdotL * (1.0 - k) + k)) * (NdotV / (NdotV * (1.0 - k) + k));

    F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    return D * G * F / max(4.0 * NdotL * NdotV, 1e-4);
}

/* 0 = fully in shadow, 1 = fully lit. Each comparison tap already blends 2x2 texels;
   a 3x3 grid of taps on top gives soft-ish edges (PCF). */
float shadowFactor(float3 worldPos, float3 geometricNormal)
{
    /* Look up a point pushed slightly off the surface, so it doesn't shadow itself */
    float3 p = worldPos + geometricNormal * lighting.shadowNormalOffset;
    float4 clip = mul(lighting.shadowMatrix, float4(p, 1.0));
    float3 ndc = clip.xyz / clip.w;
    /* NDC y is up, texture v is down */
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
    {
        return 1.0;  /* outside the light's box: nothing to cast a shadow */
    }

    float lit = 0.0;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            float2 offset = float2(x, y) * lighting.shadowTexelSize * 1.5;
            lit += shadowMap.SampleCmpLevelZero(shadowSampler, uv + offset, ndc.z);
        }
    }
    return lit / 9.0;
}

/* Kajiya-Kay strand highlight: hair reflects in a ring around the strand direction T,
   which shows up as a band across the hair instead of a round spot. */
float strandSpecular(float3 T, float3 V, float3 L, float exponent)
{
    float3 H = normalize(L + V);
    float TdotH = dot(T, H);
    float sinTH = sqrt(saturate(1.0 - TdotH * TdotH));
    float dirAtten = smoothstep(-1.0, 0.0, TdotH);
    return dirAtten * pow(sinTH, exponent);
}

/* Hair: two shifted highlights (Scheuermann/Marschner-style), a sharp white one and a
   broader one tinted by the hair color */
float3 hairLight(float3 N, float3 V, float3 L, float3 T, float3 albedo)
{
    float NdotL = saturate(dot(N, L));
    float3 T1 = normalize(T + N * 0.10);
    float3 T2 = normalize(T - N * 0.10);
    float3 tint = albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 1e-3);
    float3 spec = 0.10 * strandSpecular(T1, V, L, 120.0)
                + 0.06 * tint * strandSpecular(T2, V, L, 30.0);
    return (albedo / PI + spec) * NdotL;
}

/* Skin (and cloth, which shares the mask): satin GGX sheen plus "wrapped" diffuse, so light
   bleeds a little past the shadow line as it does through real skin */
float3 skinLight(float3 N, float3 V, float3 L, float3 albedo)
{
    float NdotL = saturate(dot(N, L));
    float wrap = saturate((dot(N, L) + 0.35) / 1.35);
    float3 F;
    float3 spec = specularGGX(N, V, L, 0.5, float3(0.028, 0.028, 0.028), F);
    return (1.0 - F) * albedo / PI * wrap + spec * NdotL;
}

/* Wet clear layer (cornea, moist lips): smooth, low reflectivity, on top of the base.
   Full gloss (eyes) is very smooth; partial gloss (gray in the mask, e.g. lips) is a broader sheen. */
static const float COAT_F0 = 0.03;
float coatRoughness(float gloss)
{
    return lerp(0.30, 0.07, gloss);
}

/* A simple studio surrounding for reflections in the wet layer: a softbox where the key light
   is, a second one just above the camera (the classic portrait "catchlight" in the eyes), and
   a dim sky. Broader for rougher coats. */
float3 studioReflection(float3 R, float3 keyDirection, float3 keyRadiance, float roughness)
{
    float sharpness = 2.0 / max(roughness * roughness, 1e-3);
    float3 frontDirection = normalize(float3(0.1, 0.4, 1.0));
    float key = pow(saturate(dot(R, keyDirection)), sharpness * 0.25) * 3.0;
    float front = pow(saturate(dot(R, frontDirection)), sharpness * 0.5) * 6.0;
    float sky = saturate(R.y * 0.5 + 0.5) * 0.25;
    return keyRadiance * key + front + sky;
}

/* Filmic tone curve (Narkowicz ACES fit): keeps highlights from clipping harshly */
float3 toneMap(float3 x)
{
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

float4 main(VertexOutput input) : SV_Target0
{
    /* Material inputs. Base color is sampled from an sRGB texture, so it is already linear here. */
    float4 albedo = baseColorTexture.Sample(baseColorSampler, input.uv) * material.baseColorFactor;
    float4 mr = metalRoughTexture.Sample(metalRoughSampler, input.uv);
    float roughness = clamp(mr.g * material.roughnessFactor, 0.05, 1.0);
    float metallic = saturate(mr.b * material.metallicFactor);
    float occlusionSample = occlusionTexture.Sample(occlusionSampler, input.uv).r;
    float ao = lerp(1.0, occlusionSample, material.occlusionStrength);

    /* Models with a hair/skin mask instead of occlusion: soften the hard mask edge a little
       and don't use it as occlusion */
    bool regions = material.regionMask > 0.5;
    float skinAmount = smoothstep(0.25, 0.75, occlusionSample);
    if (regions)
    {
        ao = 1.0;
    }

    float gloss = glossTexture.Sample(glossSampler, input.uv).r;
    float3 geometricNormal = normalize(input.normal);
    float3 N = perturbNormal(geometricNormal, input.worldPos, input.uv);
    float3 V = normalize(material.cameraPosition - input.worldPos);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo.rgb, metallic);
    float3 diffuseColor = albedo.rgb * (1.0 - metallic);

    /* Directional lights (key, fill, rim, ... set up in main.c) */
    float3 color = float3(0.0, 0.0, 0.0);
    int count = min((int)lighting.lightCount, MAX_LIGHTS);

    /* Strand direction projected onto the surface */
    float3 S = normalize(material.strandDirection);
    float3 T = normalize(S - N * dot(N, S) + 1e-5);

    for (int i = 0; i < count; i++)
    {
        float3 L = normalize(lighting.lights[i].direction);
        float3 radiance = lighting.lights[i].radiance;
        if (i == (int)lighting.shadowLight)
        {
            radiance *= shadowFactor(input.worldPos, geometricNormal);
        }

        /* Wet layer: sharp highlight on top of whatever is below */
        if (gloss > 0.0)
        {
            float3 Fc;
            float3 coat = specularGGX(N, V, L, coatRoughness(gloss), float3(COAT_F0, COAT_F0, COAT_F0), Fc);
            color += coat * saturate(dot(N, L)) * radiance * gloss;
        }
        if (regions)
        {
            float3 hair = hairLight(N, V, L, T, diffuseColor);
            float3 skin = skinLight(N, V, L, diffuseColor);
            color += lerp(hair, skin, skinAmount) * radiance;
        }
        else
        {
            float NdotL = saturate(dot(N, L));
            float3 F;
            float3 spec = specularGGX(N, V, L, roughness, F0, F);
            color += ((1.0 - F) * diffuseColor / PI + spec) * radiance * NdotL;
        }
    }

    /* Catchlight: the wet layer reflects the key light's softbox */
    if (gloss > 0.0 && count > 0)
    {
        float3 R = reflect(-V, N);
        float NdotV = saturate(dot(N, V));
        float fresnel = COAT_F0 + (1.0 - COAT_F0) * pow(1.0 - NdotV, 5.0);
        color += studioReflection(R, normalize(lighting.lights[0].direction), lighting.lights[0].radiance,
                                  coatRoughness(gloss)) * fresnel * gloss;
    }

    /* Sky/ground ambient, darkened by the baked occlusion */
    float3 ambient = lerp(lighting.ambientGround, lighting.ambientSky, N.y * 0.5 + 0.5);
    color += ambient * (diffuseColor + F0 * 0.5) * ao;

    color = toneMap(color * lighting.exposure);

    /* Without an sRGB swapchain, encode for the screen here */
    if (material.encodeSrgb > 0.5)
    {
        color = pow(color, 1.0 / 2.2);
    }
    return float4(color, albedo.a);
}
