#version 450

layout(location = 0) in vec3 inPosition;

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

void main() {
    // Shadow pass only writes depth from the sun's point of view.
    gl_Position =
        scene.lightViewProjection *
        scene.model *
        vec4(
            inPosition,
            1.0
        );
}
