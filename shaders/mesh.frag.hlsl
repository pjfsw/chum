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
    float ao = lerp(1.0, occlusionTexture.Sample(occlusionSampler, input.uv).r, material.occlusionStrength);

    float3 N = perturbNormal(normalize(input.normal), input.worldPos, input.uv);
    float3 V = normalize(material.cameraPosition - input.worldPos);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo.rgb, metallic);
    float3 diffuseColor = albedo.rgb * (1.0 - metallic);

    /* Directional lights (key, fill, rim, ... set up in main.c) */
    float3 color = float3(0.0, 0.0, 0.0);
    int count = min((int)lighting.lightCount, MAX_LIGHTS);
    for (int i = 0; i < count; i++)
    {
        float3 L = normalize(lighting.lights[i].direction);
        float NdotL = saturate(dot(N, L));
        float3 F;
        float3 spec = specularGGX(N, V, L, roughness, F0, F);
        color += ((1.0 - F) * diffuseColor / PI + spec) * lighting.lights[i].radiance * NdotL;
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
