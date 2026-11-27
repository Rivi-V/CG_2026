#version 450

layout(location = 0) in vec3 fragWorldPosition;
layout(location = 1) in vec3 fragWorldNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 3) in vec4 fragShadowPosition;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneData {
    mat4 model;
    mat4 view;
    mat4 projection;
    mat4 lightViewProjection;

    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 ambientColorIntensity;

    vec4 materialTint;
    vec4 materialSpecularShininess;
    vec4 shadowParams;
} scene;

layout(set = 0, binding = 1)
uniform sampler2D albedoTexture;

// Comparison sampler required by lab 4.
layout(set = 0, binding = 2)
uniform sampler2DShadow shadowMap;

vec3 safeNormalize(
    vec3 value,
    vec3 fallbackValue
) {
    float len =
        length(value);

    if (len < 0.0001) {
        return fallbackValue;
    }

    return value / len;
}

float shadowVisibility() {
    vec3 projected =
        fragShadowPosition.xyz /
        fragShadowPosition.w;

    vec2 uv =
        projected.xy * 0.5 + 0.5;

    // Outside the shadow map = not shadowed.
    if (
        uv.x < 0.0 ||
        uv.x > 1.0 ||
        uv.y < 0.0 ||
        uv.y > 1.0 ||
        projected.z < 0.0 ||
        projected.z > 1.0
    ) {
        return 1.0;
    }

    // sampler2DShadow compares:
    // reference depth < stored depth
    // because VkSampler uses VK_COMPARE_OP_LESS.
    float referenceDepth =
        projected.z -
        scene.shadowParams.x;

    return texture(
        shadowMap,
        vec3(
            uv,
            referenceDepth
        )
    );
}

void main() {
    vec3 albedo =
        texture(
            albedoTexture,
            fragUV
        ).rgb *
        scene.materialTint.rgb;

    vec3 N =
        safeNormalize(
            fragWorldNormal,
            vec3(0.0, 1.0, 0.0)
        );

    vec3 L =
        safeNormalize(
            -scene.lightDirection.xyz,
            vec3(0.0, 1.0, 0.0)
        );

    vec3 V =
        safeNormalize(
            scene.cameraPosition.xyz -
                fragWorldPosition,
            vec3(0.0, 0.0, 1.0)
        );

    vec3 H =
        safeNormalize(
            L + V,
            N
        );

    float diffuseFactor =
        max(
            dot(N, L),
            0.0
        );

    float specularFactor =
        0.0;

    if (diffuseFactor > 0.0) {
        specularFactor =
            pow(
                max(
                    dot(N, H),
                    0.0
                ),
                scene
                    .materialSpecularShininess
                    .w
            );
    }

    float visibility =
        shadowVisibility();

    vec3 ambient =
        scene.ambientColorIntensity.rgb *
        scene.ambientColorIntensity.w *
        albedo;

    vec3 diffuse =
        scene.lightColorIntensity.rgb *
        scene.lightColorIntensity.w *
        diffuseFactor *
        albedo;

    vec3 specular =
        scene.lightColorIntensity.rgb *
        scene.lightColorIntensity.w *
        specularFactor *
        scene
            .materialSpecularShininess
            .rgb;

    // Ambient stays visible in shadow.
    // Direct light is multiplied by the shadow comparison result.
    vec3 result =
        ambient +
        visibility *
        (
            diffuse +
            specular
        );

    outColor =
        vec4(
            result,
            1.0
        );
}
