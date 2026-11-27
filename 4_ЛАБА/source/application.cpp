#include "application.hpp"

#include <imgui.h>
#include <vulkan/vulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace application {
namespace {
constexpr float PI = 3.14159265358979323846f;
constexpr uint32_t SEGMENTS = 32;
constexpr uint32_t SHADOW_SIZE = 2048;
constexpr uint32_t OBJECT_COUNT = 2;

struct Vec2 {
    float x, y;
};

struct Vec3 {
    float x, y, z;
};

struct alignas(16) Vec4 {
    float x, y, z, w;
};

struct alignas(16) Mat4 {
    float m[16]{};
};

struct Vertex {
    Vec3 position;
    Vec3 normal;
    Vec2 uv;
};

struct alignas(16) SceneData {
    Mat4 model;
    Mat4 view;
    Mat4 projection;
    Mat4 lightViewProjection;

    Vec4 cameraPosition;
    Vec4 lightDirection;
    Vec4 lightColorIntensity;
    Vec4 ambientColorIntensity;

    Vec4 materialTint;
    Vec4 materialSpecularShininess;

    // x = shadow bias
    Vec4 shadowParams;
};

struct MeshRange {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
};

VkBuffer vertexBuffer = VK_NULL_HANDLE;
VmaAllocation vertexAllocation = VK_NULL_HANDLE;

VkBuffer indexBuffer = VK_NULL_HANDLE;
VmaAllocation indexAllocation = VK_NULL_HANDLE;

MeshRange coneMesh{};
MeshRange floorMesh{};

VkBuffer uniformBuffer = VK_NULL_HANDLE;
VmaAllocation uniformAllocation = VK_NULL_HANDLE;
void* uniformMapped = nullptr;
VkDeviceSize uniformStride = 0;

VkImage albedoImage = VK_NULL_HANDLE;
VmaAllocation albedoAllocation = VK_NULL_HANDLE;
VkImageView albedoImageView = VK_NULL_HANDLE;
VkSampler albedoSampler = VK_NULL_HANDLE;

VkFormat shadowFormat = VK_FORMAT_UNDEFINED;
VkImage shadowImage = VK_NULL_HANDLE;
VmaAllocation shadowAllocation = VK_NULL_HANDLE;
VkImageView shadowImageView = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkImageLayout shadowLayout = VK_IMAGE_LAYOUT_UNDEFINED;

VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;

VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline mainPipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;

VkCommandPool uploadCommandPool = VK_NULL_HANDLE;

// Camera
float cameraPosition[3] = {0.0f, 0.4f, 5.0f};
float cameraRotation[3] = {-5.0f, 0.0f, 0.0f};
float cameraFov = 60.0f;

// Directional light
float lightDirection[3] = {-1.0f, -2.0f, -1.0f};
float lightColor[3] = {1.0f, 1.0f, 1.0f};
float lightIntensity = 1.2f;

// Ambient
float ambientColor[3] = {1.0f, 1.0f, 1.0f};
float ambientIntensity = 0.18f;

// Material
float specularColor[3] = {1.0f, 1.0f, 1.0f};
float shininess = 32.0f;

// Lab 4 controls
float shadowArea = 6.0f;
float shadowBias = 0.003f;

Vec3 add(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 sub(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 mul(Vec3 v, float s) {
    return {v.x * s, v.y * s, v.z * s};
}

float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

Vec3 normalize(Vec3 v) {
    const float length =
        std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);

    if (length < 0.000001f) {
        return {0.0f, 1.0f, 0.0f};
    }

    return {
        v.x / length,
        v.y / length,
        v.z / length
    };
}

Mat4 identity() {
    Mat4 r{};

    r.m[0] = 1.0f;
    r.m[5] = 1.0f;
    r.m[10] = 1.0f;
    r.m[15] = 1.0f;

    return r;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};

    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                r.m[column * 4 + row] +=
                    a.m[k * 4 + row] *
                    b.m[column * 4 + k];
            }
        }
    }

    return r;
}

Mat4 translation(float x, float y, float z) {
    Mat4 r = identity();

    r.m[12] = x;
    r.m[13] = y;
    r.m[14] = z;

    return r;
}

Mat4 rotationX(float angle) {
    Mat4 r = identity();

    const float c = std::cos(angle);
    const float s = std::sin(angle);

    r.m[5] = c;
    r.m[6] = s;
    r.m[9] = -s;
    r.m[10] = c;

    return r;
}

Mat4 rotationY(float angle) {
    Mat4 r = identity();

    const float c = std::cos(angle);
    const float s = std::sin(angle);

    r.m[0] = c;
    r.m[2] = -s;
    r.m[8] = s;
    r.m[10] = c;

    return r;
}

Mat4 rotationZ(float angle) {
    Mat4 r = identity();

    const float c = std::cos(angle);
    const float s = std::sin(angle);

    r.m[0] = c;
    r.m[1] = s;
    r.m[4] = -s;
    r.m[5] = c;

    return r;
}

Mat4 perspective(
    float fov,
    float aspect,
    float nearPlane,
    float farPlane
) {
    Mat4 r{};

    const float f = 1.0f / std::tan(fov * 0.5f);

    r.m[0] = f / aspect;
    r.m[5] = -f;
    r.m[10] = farPlane / (nearPlane - farPlane);
    r.m[11] = -1.0f;
    r.m[14] =
        farPlane * nearPlane /
        (nearPlane - farPlane);

    return r;
}

Mat4 orthographic(
    float left,
    float right,
    float bottom,
    float top,
    float nearPlane,
    float farPlane
) {
    Mat4 r = identity();

    r.m[0] = 2.0f / (right - left);

    // Vulkan viewport convention.
    r.m[5] = -2.0f / (top - bottom);

    // Right-handed, zero-to-one depth.
    r.m[10] = -1.0f / (farPlane - nearPlane);

    r.m[12] =
        -(right + left) /
        (right - left);

    r.m[13] =
        -(top + bottom) /
        (top - bottom);

    r.m[14] =
        -nearPlane /
        (farPlane - nearPlane);

    return r;
}

Mat4 lookAt(
    Vec3 eye,
    Vec3 center,
    Vec3 up
) {
    const Vec3 f =
        normalize(
            sub(center, eye)
        );

    Vec3 s =
        cross(f, up);

    if (std::abs(dot(s, s)) < 0.00001f) {
        up = {0.0f, 0.0f, 1.0f};
        s = cross(f, up);
    }

    s = normalize(s);

    const Vec3 u =
        cross(s, f);

    Mat4 r = identity();

    r.m[0] = s.x;
    r.m[4] = s.y;
    r.m[8] = s.z;

    r.m[1] = u.x;
    r.m[5] = u.y;
    r.m[9] = u.z;

    r.m[2] = -f.x;
    r.m[6] = -f.y;
    r.m[10] = -f.z;

    r.m[12] = -dot(s, eye);
    r.m[13] = -dot(u, eye);
    r.m[14] = dot(f, eye);

    return r;
}

Mat4 makeView() {
    const float pitch =
        cameraRotation[0] * PI / 180.0f;

    const float yaw =
        cameraRotation[1] * PI / 180.0f;

    const float roll =
        cameraRotation[2] * PI / 180.0f;

    return multiply(
        rotationZ(-roll),
        multiply(
            rotationX(-pitch),
            multiply(
                rotationY(-yaw),
                translation(
                    -cameraPosition[0],
                    -cameraPosition[1],
                    -cameraPosition[2]
                )
            )
        )
    );
}

Mat4 makeLightViewProjection() {
    Vec3 direction = normalize({
        lightDirection[0],
        lightDirection[1],
        lightDirection[2]
    });

    // Direction is the direction in which sunlight travels.
    // Put the light "camera" in the opposite direction.
    const Vec3 target{0.0f, 0.0f, 0.0f};

    const Vec3 eye =
        sub(
            target,
            mul(direction, 10.0f)
        );

    const Mat4 lightView =
        lookAt(
            eye,
            target,
            {0.0f, 1.0f, 0.0f}
        );

    const Mat4 lightProjection =
        orthographic(
            -shadowArea,
            shadowArea,
            -shadowArea,
            shadowArea,
            0.1f,
            30.0f
        );

    return multiply(
        lightProjection,
        lightView
    );
}

bool createMappedBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    const void* data,
    VkBuffer& buffer,
    VmaAllocation& allocation,
    void** mapped = nullptr
) {
    auto& context =
        graphics::internal::context;

    VkBufferCreateInfo bufferInfo{};

    bufferInfo.sType =
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;

    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode =
        VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};

    allocationInfo.usage =
        VMA_MEMORY_USAGE_AUTO;

    allocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
        VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo resultInfo{};

    if (vmaCreateBuffer(
            context.allocator,
            &bufferInfo,
            &allocationInfo,
            &buffer,
            &allocation,
            &resultInfo
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create mapped buffer\n";

        return false;
    }

    if (data) {
        std::memcpy(
            resultInfo.pMappedData,
            data,
            static_cast<size_t>(size)
        );

        vmaFlushAllocation(
            context.allocator,
            allocation,
            0,
            size
        );
    }

    if (mapped) {
        *mapped =
            resultInfo.pMappedData;
    }

    return true;
}

bool createDeviceBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer& buffer,
    VmaAllocation& allocation
) {
    auto& context =
        graphics::internal::context;

    VkBufferCreateInfo bufferInfo{};

    bufferInfo.sType =
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;

    bufferInfo.size = size;

    bufferInfo.usage =
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        usage;

    bufferInfo.sharingMode =
        VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};

    allocationInfo.usage =
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    allocationInfo.requiredFlags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (vmaCreateBuffer(
            context.allocator,
            &bufferInfo,
            &allocationInfo,
            &buffer,
            &allocation,
            nullptr
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create device buffer\n";

        return false;
    }

    return true;
}

bool createUploadCommandPool() {
    auto& context =
        graphics::internal::context;

    VkCommandPoolCreateInfo info{};

    info.sType =
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;

    info.flags =
        VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

    info.queueFamilyIndex =
        context.graphics_queue_index;

    if (vkCreateCommandPool(
            context.device,
            &info,
            nullptr,
            &uploadCommandPool
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create upload command pool\n";

        return false;
    }

    return true;
}

VkCommandBuffer beginUploadCommands() {
    auto& context =
        graphics::internal::context;

    VkCommandBufferAllocateInfo allocateInfo{};

    allocateInfo.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;

    allocateInfo.commandPool =
        uploadCommandPool;

    allocateInfo.level =
        VK_COMMAND_BUFFER_LEVEL_PRIMARY;

    allocateInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer =
        VK_NULL_HANDLE;

    if (vkAllocateCommandBuffers(
            context.device,
            &allocateInfo,
            &commandBuffer
        ) != VK_SUCCESS) {

        return VK_NULL_HANDLE;
    }

    VkCommandBufferBeginInfo beginInfo{};

    beginInfo.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    beginInfo.flags =
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(
            commandBuffer,
            &beginInfo
        ) != VK_SUCCESS) {

        vkFreeCommandBuffers(
            context.device,
            uploadCommandPool,
            1,
            &commandBuffer
        );

        return VK_NULL_HANDLE;
    }

    return commandBuffer;
}

bool endUploadCommands(
    VkCommandBuffer commandBuffer
) {
    auto& context =
        graphics::internal::context;

    if (vkEndCommandBuffer(
            commandBuffer
        ) != VK_SUCCESS) {

        return false;
    }

    VkSubmitInfo submitInfo{};

    submitInfo.sType =
        VK_STRUCTURE_TYPE_SUBMIT_INFO;

    submitInfo.commandBufferCount = 1;

    submitInfo.pCommandBuffers =
        &commandBuffer;

    if (vkQueueSubmit(
            context.graphics_queue,
            1,
            &submitInfo,
            VK_NULL_HANDLE
        ) != VK_SUCCESS) {

        return false;
    }

    vkQueueWaitIdle(
        context.graphics_queue
    );

    vkFreeCommandBuffers(
        context.device,
        uploadCommandPool,
        1,
        &commandBuffer
    );

    return true;
}

bool copyBuffer(
    VkBuffer source,
    VkBuffer destination,
    VkDeviceSize size
) {
    VkCommandBuffer commandBuffer =
        beginUploadCommands();

    if (!commandBuffer) {
        return false;
    }

    VkBufferCopy copy{};

    copy.size = size;

    vkCmdCopyBuffer(
        commandBuffer,
        source,
        destination,
        1,
        &copy
    );

    return endUploadCommands(
        commandBuffer
    );
}

bool uploadToDeviceBuffer(
    const void* data,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer& buffer,
    VmaAllocation& allocation
) {
    auto& context =
        graphics::internal::context;

    VkBuffer stagingBuffer =
        VK_NULL_HANDLE;

    VmaAllocation stagingAllocation =
        VK_NULL_HANDLE;

    if (!createMappedBuffer(
            size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            data,
            stagingBuffer,
            stagingAllocation
        )) {

        return false;
    }

    if (!createDeviceBuffer(
            size,
            usage,
            buffer,
            allocation
        )) {

        vmaDestroyBuffer(
            context.allocator,
            stagingBuffer,
            stagingAllocation
        );

        return false;
    }

    const bool copied =
        copyBuffer(
            stagingBuffer,
            buffer,
            size
        );

    vmaDestroyBuffer(
        context.allocator,
        stagingBuffer,
        stagingAllocation
    );

    return copied;
}

bool createGeometry() {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;

    vertices.reserve(
        SEGMENTS * 6 + 4
    );

    indices.reserve(
        SEGMENTS * 6 + 6
    );

    const Vec3 apex{
        0.0f,
        1.0f,
        0.0f
    };

    const Vec3 center{
        0.0f,
        -1.0f,
        0.0f
    };

    const Vec3 baseNormal{
        0.0f,
        -1.0f,
        0.0f
    };

    coneMesh.firstIndex =
        static_cast<uint32_t>(
            indices.size()
        );

    for (
        uint32_t i = 0;
        i < SEGMENTS;
        ++i
    ) {
        const float u0 =
            static_cast<float>(i) /
            static_cast<float>(
                SEGMENTS
            );

        const float u1 =
            static_cast<float>(i + 1) /
            static_cast<float>(
                SEGMENTS
            );

        const float a0 =
            2.0f * PI * u0;

        const float a1 =
            2.0f * PI * u1;

        const Vec3 current{
            std::cos(a0),
            -1.0f,
            std::sin(a0)
        };

        const Vec3 next{
            std::cos(a1),
            -1.0f,
            std::sin(a1)
        };

        const Vec3 sideNormal =
            normalize(
                cross(
                    sub(next, apex),
                    sub(current, apex)
                )
            );

        const uint32_t first =
            static_cast<uint32_t>(
                vertices.size()
            );

        vertices.push_back({
            apex,
            sideNormal,
            {
                (u0 + u1) * 0.5f,
                0.0f
            }
        });

        vertices.push_back({
            current,
            sideNormal,
            {u0, 1.0f}
        });

        vertices.push_back({
            next,
            sideNormal,
            {u1, 1.0f}
        });

        vertices.push_back({
            center,
            baseNormal,
            {0.5f, 0.5f}
        });

        vertices.push_back({
            current,
            baseNormal,
            {
                0.5f +
                    0.5f *
                    std::cos(a0),

                0.5f +
                    0.5f *
                    std::sin(a0)
            }
        });

        vertices.push_back({
            next,
            baseNormal,
            {
                0.5f +
                    0.5f *
                    std::cos(a1),

                0.5f +
                    0.5f *
                    std::sin(a1)
            }
        });

        for (
            uint32_t j = 0;
            j < 6;
            ++j
        ) {
            indices.push_back(
                first + j
            );
        }
    }

    coneMesh.indexCount =
        static_cast<uint32_t>(
            indices.size()
        ) -
        coneMesh.firstIndex;

    // Floor geometry is required so the cone has somewhere to cast a shadow.
    const uint32_t floorVertex =
        static_cast<uint32_t>(
            vertices.size()
        );

    const Vec3 floorNormal{
        0.0f,
        1.0f,
        0.0f
    };

    vertices.push_back({
        {-5.0f, 0.0f, -5.0f},
        floorNormal,
        {0.0f, 0.0f}
    });

    vertices.push_back({
        {5.0f, 0.0f, -5.0f},
        floorNormal,
        {1.0f, 0.0f}
    });

    vertices.push_back({
        {5.0f, 0.0f, 5.0f},
        floorNormal,
        {1.0f, 1.0f}
    });

    vertices.push_back({
        {-5.0f, 0.0f, 5.0f},
        floorNormal,
        {0.0f, 1.0f}
    });

    floorMesh.firstIndex =
        static_cast<uint32_t>(
            indices.size()
        );

    indices.push_back(
        floorVertex + 0
    );

    indices.push_back(
        floorVertex + 1
    );

    indices.push_back(
        floorVertex + 2
    );

    indices.push_back(
        floorVertex + 2
    );

    indices.push_back(
        floorVertex + 3
    );

    indices.push_back(
        floorVertex + 0
    );

    floorMesh.indexCount = 6;

    if (!uploadToDeviceBuffer(
            vertices.data(),
            sizeof(Vertex) *
                vertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertexBuffer,
            vertexAllocation
        )) {

        return false;
    }

    if (!uploadToDeviceBuffer(
            indices.data(),
            sizeof(uint32_t) *
                indices.size(),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            indexBuffer,
            indexAllocation
        )) {

        return false;
    }

    return true;
}

bool transitionColorImage(
    VkImage image,
    VkImageLayout oldLayout,
    VkImageLayout newLayout
) {
    VkCommandBuffer commandBuffer =
        beginUploadCommands();

    if (!commandBuffer) {
        return false;
    }

    VkImageMemoryBarrier barrier{};

    barrier.sType =
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

    barrier.oldLayout =
        oldLayout;

    barrier.newLayout =
        newLayout;

    barrier.srcQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    barrier.image =
        image;

    barrier.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_COLOR_BIT;

    barrier.subresourceRange.baseMipLevel =
        0;

    barrier.subresourceRange.levelCount =
        1;

    barrier.subresourceRange.baseArrayLayer =
        0;

    barrier.subresourceRange.layerCount =
        1;

    VkPipelineStageFlags srcStage;
    VkPipelineStageFlags dstStage;

    if (
        oldLayout ==
            VK_IMAGE_LAYOUT_UNDEFINED &&
        newLayout ==
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
    ) {
        barrier.srcAccessMask = 0;

        barrier.dstAccessMask =
            VK_ACCESS_TRANSFER_WRITE_BIT;

        srcStage =
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

        dstStage =
            VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    else {
        barrier.srcAccessMask =
            VK_ACCESS_TRANSFER_WRITE_BIT;

        barrier.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT;

        srcStage =
            VK_PIPELINE_STAGE_TRANSFER_BIT;

        dstStage =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }

    vkCmdPipelineBarrier(
        commandBuffer,
        srcStage,
        dstStage,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &barrier
    );

    return endUploadCommands(
        commandBuffer
    );
}

bool copyBufferToImage(
    VkBuffer buffer,
    VkImage image,
    uint32_t width,
    uint32_t height
) {
    VkCommandBuffer commandBuffer =
        beginUploadCommands();

    if (!commandBuffer) {
        return false;
    }

    VkBufferImageCopy region{};

    region.imageSubresource.aspectMask =
        VK_IMAGE_ASPECT_COLOR_BIT;

    region.imageSubresource.mipLevel =
        0;

    region.imageSubresource.baseArrayLayer =
        0;

    region.imageSubresource.layerCount =
        1;

    region.imageExtent = {
        width,
        height,
        1
    };

    vkCmdCopyBufferToImage(
        commandBuffer,
        buffer,
        image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &region
    );

    return endUploadCommands(
        commandBuffer
    );
}

bool createAlbedoTexture() {
    auto& context =
        graphics::internal::context;

    int width = 0;
    int height = 0;
    int channels = 0;

    stbi_set_flip_vertically_on_load(
        1
    );

    stbi_uc* pixels =
        stbi_load(
            "textures/cone.png",
            &width,
            &height,
            &channels,
            STBI_rgb_alpha
        );

    if (!pixels) {
        std::cerr
            << "Cannot load textures/cone.png\n";

        return false;
    }

    const VkDeviceSize imageSize =
        static_cast<VkDeviceSize>(
            width
        ) *
        static_cast<VkDeviceSize>(
            height
        ) *
        4;

    VkBuffer stagingBuffer =
        VK_NULL_HANDLE;

    VmaAllocation stagingAllocation =
        VK_NULL_HANDLE;

    if (!createMappedBuffer(
            imageSize,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            pixels,
            stagingBuffer,
            stagingAllocation
        )) {

        stbi_image_free(
            pixels
        );

        return false;
    }

    stbi_image_free(
        pixels
    );

    VkImageCreateInfo imageInfo{};

    imageInfo.sType =
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;

    imageInfo.imageType =
        VK_IMAGE_TYPE_2D;

    imageInfo.extent = {
        static_cast<uint32_t>(
            width
        ),
        static_cast<uint32_t>(
            height
        ),
        1
    };

    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;

    imageInfo.format =
        VK_FORMAT_R8G8B8A8_SRGB;

    imageInfo.tiling =
        VK_IMAGE_TILING_OPTIMAL;

    imageInfo.initialLayout =
        VK_IMAGE_LAYOUT_UNDEFINED;

    imageInfo.usage =
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT;

    imageInfo.sharingMode =
        VK_SHARING_MODE_EXCLUSIVE;

    imageInfo.samples =
        VK_SAMPLE_COUNT_1_BIT;

    VmaAllocationCreateInfo allocationInfo{};

    allocationInfo.usage =
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    allocationInfo.requiredFlags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (vmaCreateImage(
            context.allocator,
            &imageInfo,
            &allocationInfo,
            &albedoImage,
            &albedoAllocation,
            nullptr
        ) != VK_SUCCESS) {

        vmaDestroyBuffer(
            context.allocator,
            stagingBuffer,
            stagingAllocation
        );

        return false;
    }

    bool success =
        transitionColorImage(
            albedoImage,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );

    if (success) {
        success =
            copyBufferToImage(
                stagingBuffer,
                albedoImage,
                static_cast<uint32_t>(
                    width
                ),
                static_cast<uint32_t>(
                    height
                )
            );
    }

    if (success) {
        success =
            transitionColorImage(
                albedoImage,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
    }

    vmaDestroyBuffer(
        context.allocator,
        stagingBuffer,
        stagingAllocation
    );

    if (!success) {
        return false;
    }

    VkImageViewCreateInfo viewInfo{};

    viewInfo.sType =
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;

    viewInfo.image =
        albedoImage;

    viewInfo.viewType =
        VK_IMAGE_VIEW_TYPE_2D;

    viewInfo.format =
        VK_FORMAT_R8G8B8A8_SRGB;

    viewInfo.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_COLOR_BIT;

    viewInfo.subresourceRange.baseMipLevel =
        0;

    viewInfo.subresourceRange.levelCount =
        1;

    viewInfo.subresourceRange.baseArrayLayer =
        0;

    viewInfo.subresourceRange.layerCount =
        1;

    if (vkCreateImageView(
            context.device,
            &viewInfo,
            nullptr,
            &albedoImageView
        ) != VK_SUCCESS) {

        return false;
    }

    VkSamplerCreateInfo samplerInfo{};

    samplerInfo.sType =
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    samplerInfo.magFilter =
        VK_FILTER_LINEAR;

    samplerInfo.minFilter =
        VK_FILTER_LINEAR;

    samplerInfo.addressModeU =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;

    samplerInfo.addressModeV =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;

    samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;

    samplerInfo.mipmapMode =
        VK_SAMPLER_MIPMAP_MODE_LINEAR;

    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;

    if (vkCreateSampler(
            context.device,
            &samplerInfo,
            nullptr,
            &albedoSampler
        ) != VK_SUCCESS) {

        return false;
    }

    return true;
}

VkFormat selectShadowFormat() {
    auto& context =
        graphics::internal::context;

    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D16_UNORM
    };

    for (VkFormat format : candidates) {
        VkFormatProperties properties{};

        vkGetPhysicalDeviceFormatProperties(
            context.physical_device,
            format,
            &properties
        );

        const VkFormatFeatureFlags required =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

        if (
            (properties.optimalTilingFeatures & required) ==
            required
        ) {
            return format;
        }
    }

    return VK_FORMAT_UNDEFINED;
}

bool createShadowResources() {
    auto& context =
        graphics::internal::context;

    shadowFormat =
        selectShadowFormat();

    if (shadowFormat ==
        VK_FORMAT_UNDEFINED) {

        std::cerr
            << "No sampled depth format for shadow map\n";

        return false;
    }

    VkImageCreateInfo imageInfo{};

    imageInfo.sType =
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;

    imageInfo.imageType =
        VK_IMAGE_TYPE_2D;

    imageInfo.extent = {
        SHADOW_SIZE,
        SHADOW_SIZE,
        1
    };

    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;

    imageInfo.format =
        shadowFormat;

    imageInfo.tiling =
        VK_IMAGE_TILING_OPTIMAL;

    imageInfo.initialLayout =
        VK_IMAGE_LAYOUT_UNDEFINED;

    imageInfo.usage =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT;

    imageInfo.samples =
        VK_SAMPLE_COUNT_1_BIT;

    imageInfo.sharingMode =
        VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};

    allocationInfo.usage =
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    allocationInfo.requiredFlags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (vmaCreateImage(
            context.allocator,
            &imageInfo,
            &allocationInfo,
            &shadowImage,
            &shadowAllocation,
            nullptr
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create shadow map image\n";

        return false;
    }

    VkImageViewCreateInfo viewInfo{};

    viewInfo.sType =
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;

    viewInfo.image =
        shadowImage;

    viewInfo.viewType =
        VK_IMAGE_VIEW_TYPE_2D;

    viewInfo.format =
        shadowFormat;

    viewInfo.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_DEPTH_BIT;

    viewInfo.subresourceRange.baseMipLevel =
        0;

    viewInfo.subresourceRange.levelCount =
        1;

    viewInfo.subresourceRange.baseArrayLayer =
        0;

    viewInfo.subresourceRange.layerCount =
        1;

    if (vkCreateImageView(
            context.device,
            &viewInfo,
            nullptr,
            &shadowImageView
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create shadow map image view\n";

        return false;
    }

    VkSamplerCreateInfo samplerInfo{};

    samplerInfo.sType =
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    samplerInfo.magFilter =
        VK_FILTER_NEAREST;

    samplerInfo.minFilter =
        VK_FILTER_NEAREST;

    samplerInfo.addressModeU =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;

    samplerInfo.addressModeV =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;

    samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;

    samplerInfo.borderColor =
        VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;

    // Required by lab 4: depth comparison sampler.
    samplerInfo.compareEnable =
        VK_TRUE;

    // Required comparison: less-than.
    samplerInfo.compareOp =
        VK_COMPARE_OP_LESS;

    samplerInfo.mipmapMode =
        VK_SAMPLER_MIPMAP_MODE_NEAREST;

    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;

    if (vkCreateSampler(
            context.device,
            &samplerInfo,
            nullptr,
            &shadowSampler
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create shadow comparison sampler\n";

        return false;
    }

    return true;
}

VkDeviceSize alignSize(
    VkDeviceSize size,
    VkDeviceSize alignment
) {
    if (alignment == 0) {
        return size;
    }

    return
        (size + alignment - 1) &
        ~(alignment - 1);
}

bool createDescriptors() {
    auto& context =
        graphics::internal::context;

    VkDescriptorSetLayoutBinding bindings[3]{};

    bindings[0].binding = 0;

    bindings[0].descriptorType =
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

    bindings[0].descriptorCount = 1;

    bindings[0].stageFlags =
        VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[1].binding = 1;

    bindings[1].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    bindings[1].descriptorCount = 1;

    bindings[1].stageFlags =
        VK_SHADER_STAGE_FRAGMENT_BIT;

    // Lab 4 shadow map.
    bindings[2].binding = 2;

    bindings[2].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    bindings[2].descriptorCount = 1;

    bindings[2].stageFlags =
        VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};

    layoutInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;

    layoutInfo.bindingCount = 3;

    layoutInfo.pBindings =
        bindings;

    if (vkCreateDescriptorSetLayout(
            context.device,
            &layoutInfo,
            nullptr,
            &descriptorSetLayout
        ) != VK_SUCCESS) {

        std::cerr
            << "Failed to create descriptor set layout\n";

        return false;
    }

    VkPhysicalDeviceProperties properties{};

    vkGetPhysicalDeviceProperties(
        context.physical_device,
        &properties
    );

    uniformStride =
        alignSize(
            sizeof(SceneData),
            properties.limits
                .minUniformBufferOffsetAlignment
        );

    if (!createMappedBuffer(
            uniformStride *
                OBJECT_COUNT,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            nullptr,
            uniformBuffer,
            uniformAllocation,
            &uniformMapped
        )) {

        return false;
    }

    VkDescriptorPoolSize poolSizes[2]{};

    poolSizes[0].type =
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

    poolSizes[0].descriptorCount = 1;

    poolSizes[1].type =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    poolSizes[1].descriptorCount = 2;

    VkDescriptorPoolCreateInfo poolInfo{};

    poolInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;

    poolInfo.maxSets = 1;

    poolInfo.poolSizeCount = 2;

    poolInfo.pPoolSizes =
        poolSizes;

    if (vkCreateDescriptorPool(
            context.device,
            &poolInfo,
            nullptr,
            &descriptorPool
        ) != VK_SUCCESS) {

        return false;
    }

    VkDescriptorSetAllocateInfo allocateInfo{};

    allocateInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;

    allocateInfo.descriptorPool =
        descriptorPool;

    allocateInfo.descriptorSetCount =
        1;

    allocateInfo.pSetLayouts =
        &descriptorSetLayout;

    if (vkAllocateDescriptorSets(
            context.device,
            &allocateInfo,
            &descriptorSet
        ) != VK_SUCCESS) {

        return false;
    }

    VkDescriptorBufferInfo bufferInfo{};

    bufferInfo.buffer =
        uniformBuffer;

    bufferInfo.offset = 0;

    bufferInfo.range =
        sizeof(SceneData);

    VkDescriptorImageInfo albedoInfo{};

    albedoInfo.sampler =
        albedoSampler;

    albedoInfo.imageView =
        albedoImageView;

    albedoInfo.imageLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo shadowInfo{};

    shadowInfo.sampler =
        shadowSampler;

    shadowInfo.imageView =
        shadowImageView;

    shadowInfo.imageLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet writes[3]{};

    writes[0].sType =
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;

    writes[0].dstSet =
        descriptorSet;

    writes[0].dstBinding = 0;

    writes[0].descriptorCount = 1;

    writes[0].descriptorType =
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

    writes[0].pBufferInfo =
        &bufferInfo;

    writes[1].sType =
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;

    writes[1].dstSet =
        descriptorSet;

    writes[1].dstBinding = 1;

    writes[1].descriptorCount = 1;

    writes[1].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    writes[1].pImageInfo =
        &albedoInfo;

    writes[2].sType =
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;

    writes[2].dstSet =
        descriptorSet;

    writes[2].dstBinding = 2;

    writes[2].descriptorCount = 1;

    writes[2].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    writes[2].pImageInfo =
        &shadowInfo;

    vkUpdateDescriptorSets(
        context.device,
        3,
        writes,
        0,
        nullptr
    );

    return true;
}

VkShaderModule loadShader(
    const char* path
) {
    auto& context =
        graphics::internal::context;

    std::ifstream file(
        path,
        std::ios::binary |
        std::ios::ate
    );

    if (!file) {
        std::cerr
            << "Cannot open shader: "
            << path
            << '\n';

        return VK_NULL_HANDLE;
    }

    const std::streamsize size =
        file.tellg();

    if (
        size <= 0 ||
        size % 4 != 0
    ) {
        std::cerr
            << "Invalid shader: "
            << path
            << '\n';

        return VK_NULL_HANDLE;
    }

    file.seekg(0);

    std::vector<uint32_t> code(
        static_cast<size_t>(
            size
        ) /
        sizeof(uint32_t)
    );

    file.read(
        reinterpret_cast<char*>(
            code.data()
        ),
        size
    );

    VkShaderModuleCreateInfo info{};

    info.sType =
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;

    info.codeSize =
        static_cast<size_t>(
            size
        );

    info.pCode =
        code.data();

    VkShaderModule module =
        VK_NULL_HANDLE;

    if (vkCreateShaderModule(
            context.device,
            &info,
            nullptr,
            &module
        ) != VK_SUCCESS) {

        return VK_NULL_HANDLE;
    }

    return module;
}

bool createPipelineLayout() {
    auto& context =
        graphics::internal::context;

    VkPipelineLayoutCreateInfo info{};

    info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;

    info.setLayoutCount = 1;

    info.pSetLayouts =
        &descriptorSetLayout;

    return vkCreatePipelineLayout(
        context.device,
        &info,
        nullptr,
        &pipelineLayout
    ) == VK_SUCCESS;
}

void fillCommonVertexInput(
    VkVertexInputBindingDescription& binding,
    VkVertexInputAttributeDescription attributes[3]
) {
    binding.binding = 0;

    binding.stride =
        static_cast<uint32_t>(
            sizeof(Vertex)
        );

    binding.inputRate =
        VK_VERTEX_INPUT_RATE_VERTEX;

    attributes[0].location = 0;
    attributes[0].binding = 0;

    attributes[0].format =
        VK_FORMAT_R32G32B32_SFLOAT;

    attributes[0].offset =
        static_cast<uint32_t>(
            offsetof(
                Vertex,
                position
            )
        );

    attributes[1].location = 1;
    attributes[1].binding = 0;

    attributes[1].format =
        VK_FORMAT_R32G32B32_SFLOAT;

    attributes[1].offset =
        static_cast<uint32_t>(
            offsetof(
                Vertex,
                normal
            )
        );

    attributes[2].location = 2;
    attributes[2].binding = 0;

    attributes[2].format =
        VK_FORMAT_R32G32_SFLOAT;

    attributes[2].offset =
        static_cast<uint32_t>(
            offsetof(
                Vertex,
                uv
            )
        );
}

bool createMainPipeline() {
    auto& context =
        graphics::internal::context;

    const VkShaderModule vert =
        loadShader(
            "shaders/cone.vert.spv"
        );

    const VkShaderModule frag =
        loadShader(
            "shaders/cone.frag.spv"
        );

    if (!vert || !frag) {
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};

    stages[0].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;

    stages[0].stage =
        VK_SHADER_STAGE_VERTEX_BIT;

    stages[0].module = vert;
    stages[0].pName = "main";

    stages[1].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;

    stages[1].stage =
        VK_SHADER_STAGE_FRAGMENT_BIT;

    stages[1].module = frag;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};

    VkVertexInputAttributeDescription attributes[3]{};

    fillCommonVertexInput(
        binding,
        attributes
    );

    VkPipelineVertexInputStateCreateInfo vertexInput{};

    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    vertexInput.vertexBindingDescriptionCount = 1;

    vertexInput.pVertexBindingDescriptions =
        &binding;

    vertexInput.vertexAttributeDescriptionCount = 3;

    vertexInput.pVertexAttributeDescriptions =
        attributes;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};

    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;

    inputAssembly.topology =
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};

    viewportState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;

    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};

    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;

    rasterizer.polygonMode =
        VK_POLYGON_MODE_FILL;

    rasterizer.cullMode =
        VK_CULL_MODE_NONE;

    rasterizer.frontFace =
        VK_FRONT_FACE_COUNTER_CLOCKWISE;

    rasterizer.lineWidth =
        1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling{};

    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;

    multisampling.rasterizationSamples =
        VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{};

    depth.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    depth.depthTestEnable =
        VK_TRUE;

    depth.depthWriteEnable =
        VK_TRUE;

    depth.depthCompareOp =
        VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState colorAttachment{};

    colorAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blend{};

    blend.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;

    blend.attachmentCount = 1;

    blend.pAttachments =
        &colorAttachment;

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamic{};

    dynamic.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;

    dynamic.dynamicStateCount = 2;

    dynamic.pDynamicStates =
        dynamicStates;

    VkGraphicsPipelineCreateInfo info{};

    info.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;

    info.stageCount = 2;

    info.pStages =
        stages;

    info.pVertexInputState =
        &vertexInput;

    info.pInputAssemblyState =
        &inputAssembly;

    info.pViewportState =
        &viewportState;

    info.pRasterizationState =
        &rasterizer;

    info.pMultisampleState =
        &multisampling;

    info.pDepthStencilState =
        &depth;

    info.pColorBlendState =
        &blend;

    info.pDynamicState =
        &dynamic;

    info.layout =
        pipelineLayout;

    info.renderPass =
        context.render_pass;

    info.subpass = 0;

    const VkResult result =
        vkCreateGraphicsPipelines(
            context.device,
            VK_NULL_HANDLE,
            1,
            &info,
            nullptr,
            &mainPipeline
        );

    vkDestroyShaderModule(
        context.device,
        vert,
        nullptr
    );

    vkDestroyShaderModule(
        context.device,
        frag,
        nullptr
    );

    return result ==
        VK_SUCCESS;
}

bool createShadowPipeline() {
    auto& context =
        graphics::internal::context;

    const VkShaderModule vert =
        loadShader(
            "shaders/shadow.vert.spv"
        );

    if (!vert) {
        return false;
    }

    VkPipelineShaderStageCreateInfo stage{};

    stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;

    stage.stage =
        VK_SHADER_STAGE_VERTEX_BIT;

    stage.module = vert;
    stage.pName = "main";

    VkVertexInputBindingDescription binding{};

    binding.binding = 0;

    binding.stride =
        static_cast<uint32_t>(
            sizeof(Vertex)
        );

    binding.inputRate =
        VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription position{};

    position.location = 0;
    position.binding = 0;

    position.format =
        VK_FORMAT_R32G32B32_SFLOAT;

    position.offset =
        static_cast<uint32_t>(
            offsetof(
                Vertex,
                position
            )
        );

    VkPipelineVertexInputStateCreateInfo vertexInput{};

    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    vertexInput.vertexBindingDescriptionCount = 1;

    vertexInput.pVertexBindingDescriptions =
        &binding;

    vertexInput.vertexAttributeDescriptionCount = 1;

    vertexInput.pVertexAttributeDescriptions =
        &position;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};

    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;

    inputAssembly.topology =
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};

    viewportState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;

    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};

    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;

    rasterizer.polygonMode =
        VK_POLYGON_MODE_FILL;

    rasterizer.cullMode =
        VK_CULL_MODE_NONE;

    rasterizer.frontFace =
        VK_FRONT_FACE_COUNTER_CLOCKWISE;

    rasterizer.lineWidth =
        1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling{};

    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;

    multisampling.rasterizationSamples =
        VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{};

    depth.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    depth.depthTestEnable =
        VK_TRUE;

    depth.depthWriteEnable =
        VK_TRUE;

    depth.depthCompareOp =
        VK_COMPARE_OP_LESS;

    VkPipelineColorBlendStateCreateInfo blend{};

    blend.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;

    blend.attachmentCount = 0;

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamic{};

    dynamic.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;

    dynamic.dynamicStateCount = 2;

    dynamic.pDynamicStates =
        dynamicStates;

    // Dynamic Rendering: no VkRenderPass / VkFramebuffer.
    VkPipelineRenderingCreateInfoKHR renderingInfo{};

    renderingInfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;

    renderingInfo.colorAttachmentCount = 0;

    renderingInfo.depthAttachmentFormat =
        shadowFormat;

    VkGraphicsPipelineCreateInfo info{};

    info.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;

    info.pNext =
        &renderingInfo;

    info.stageCount = 1;

    info.pStages =
        &stage;

    info.pVertexInputState =
        &vertexInput;

    info.pInputAssemblyState =
        &inputAssembly;

    info.pViewportState =
        &viewportState;

    info.pRasterizationState =
        &rasterizer;

    info.pMultisampleState =
        &multisampling;

    info.pDepthStencilState =
        &depth;

    info.pColorBlendState =
        &blend;

    info.pDynamicState =
        &dynamic;

    info.layout =
        pipelineLayout;

    info.renderPass =
        VK_NULL_HANDLE;

    info.subpass = 0;

    const VkResult result =
        vkCreateGraphicsPipelines(
            context.device,
            VK_NULL_HANDLE,
            1,
            &info,
            nullptr,
            &shadowPipeline
        );

    vkDestroyShaderModule(
        context.device,
        vert,
        nullptr
    );

    if (result != VK_SUCCESS) {
        std::cerr
            << "Failed to create dynamic-rendering shadow pipeline\n";
    }

    return result ==
        VK_SUCCESS;
}

void transitionShadowImage(
    VkCommandBuffer commandBuffer,
    VkImageLayout newLayout
) {
    if (shadowLayout ==
        newLayout) {

        return;
    }

    VkImageMemoryBarrier barrier{};

    barrier.sType =
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

    barrier.oldLayout =
        shadowLayout;

    barrier.newLayout =
        newLayout;

    barrier.srcQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    barrier.image =
        shadowImage;

    barrier.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_DEPTH_BIT;

    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    VkPipelineStageFlags srcStage;
    VkPipelineStageFlags dstStage;

    if (
        shadowLayout ==
            VK_IMAGE_LAYOUT_UNDEFINED
    ) {
        barrier.srcAccessMask = 0;

        srcStage =
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    }
    else {
        barrier.srcAccessMask =
            VK_ACCESS_SHADER_READ_BIT;

        srcStage =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }

    if (
        newLayout ==
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    ) {
        barrier.dstAccessMask =
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        dstStage =
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    }
    else {
        barrier.srcAccessMask =
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        barrier.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT;

        srcStage =
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

        dstStage =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }

    vkCmdPipelineBarrier(
        commandBuffer,
        srcStage,
        dstStage,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &barrier
    );

    shadowLayout =
        newLayout;
}

void writeSceneData(
    uint32_t objectIndex,
    const Mat4& model,
    Vec4 materialTint
) {
    auto& context =
        graphics::internal::context;

    const float aspect =
        static_cast<float>(
            context.swapchain_extent.width
        ) /
        static_cast<float>(
            context.swapchain_extent.height
        );

    SceneData data{};

    data.model =
        model;

    data.view =
        makeView();

    data.projection =
        perspective(
            cameraFov *
                PI / 180.0f,
            aspect,
            0.1f,
            100.0f
        );

    data.lightViewProjection =
        makeLightViewProjection();

    data.cameraPosition = {
        cameraPosition[0],
        cameraPosition[1],
        cameraPosition[2],
        1.0f
    };

    data.lightDirection = {
        lightDirection[0],
        lightDirection[1],
        lightDirection[2],
        0.0f
    };

    data.lightColorIntensity = {
        lightColor[0],
        lightColor[1],
        lightColor[2],
        lightIntensity
    };

    data.ambientColorIntensity = {
        ambientColor[0],
        ambientColor[1],
        ambientColor[2],
        ambientIntensity
    };

    data.materialTint =
        materialTint;

    data.materialSpecularShininess = {
        specularColor[0],
        specularColor[1],
        specularColor[2],
        shininess
    };

    data.shadowParams = {
        shadowBias,
        shadowArea,
        0.0f,
        0.0f
    };

    char* destination =
        static_cast<char*>(
            uniformMapped
        ) +
        uniformStride *
            objectIndex;

    std::memcpy(
        destination,
        &data,
        sizeof(data)
    );
}

void updateUniforms() {
    auto& context =
        graphics::internal::context;

    // Cone rests on y = -1, floor is slightly below it.
    writeSceneData(
        0,
        identity(),
        {1.0f, 1.0f, 1.0f, 1.0f}
    );

    writeSceneData(
        1,
        translation(
            0.0f,
            -1.05f,
            0.0f
        ),
        {0.55f, 0.55f, 0.55f, 1.0f}
    );

    vmaFlushAllocation(
        context.allocator,
        uniformAllocation,
        0,
        uniformStride *
            OBJECT_COUNT
    );
}

void bindObject(
    VkCommandBuffer commandBuffer,
    uint32_t objectIndex
) {
    const uint32_t dynamicOffset =
        static_cast<uint32_t>(
            uniformStride *
            objectIndex
        );

    vkCmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipelineLayout,
        0,
        1,
        &descriptorSet,
        1,
        &dynamicOffset
    );
}

void drawMesh(
    VkCommandBuffer commandBuffer,
    const MeshRange& mesh
) {
    vkCmdDrawIndexed(
        commandBuffer,
        mesh.indexCount,
        1,
        mesh.firstIndex,
        0,
        0
    );
}

void recordShadowPass(
    VkCommandBuffer commandBuffer
) {
    transitionShadowImage(
        commandBuffer,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    );

    VkRenderingAttachmentInfoKHR depthAttachment{};

    depthAttachment.sType =
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR;

    depthAttachment.imageView =
        shadowImageView;

    depthAttachment.imageLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    depthAttachment.loadOp =
        VK_ATTACHMENT_LOAD_OP_CLEAR;

    depthAttachment.storeOp =
        VK_ATTACHMENT_STORE_OP_STORE;

    depthAttachment.clearValue.depthStencil.depth =
        1.0f;

    VkRenderingInfoKHR renderingInfo{};

    renderingInfo.sType =
        VK_STRUCTURE_TYPE_RENDERING_INFO_KHR;

    renderingInfo.renderArea.offset =
        {0, 0};

    renderingInfo.renderArea.extent = {
        SHADOW_SIZE,
        SHADOW_SIZE
    };

    renderingInfo.layerCount = 1;

    renderingInfo.colorAttachmentCount = 0;

    renderingInfo.pDepthAttachment =
        &depthAttachment;

    // Lab requirement: dynamic rendering.
    vkCmdBeginRendering(
        commandBuffer,
        &renderingInfo
    );

    VkViewport viewport{};

    viewport.x = 0.0f;
    viewport.y = 0.0f;

    viewport.width =
        static_cast<float>(
            SHADOW_SIZE
        );

    viewport.height =
        static_cast<float>(
            SHADOW_SIZE
        );

    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;

    vkCmdSetViewport(
        commandBuffer,
        0,
        1,
        &viewport
    );

    VkRect2D scissor{};

    scissor.offset =
        {0, 0};

    scissor.extent = {
        SHADOW_SIZE,
        SHADOW_SIZE
    };

    vkCmdSetScissor(
        commandBuffer,
        0,
        1,
        &scissor
    );

    vkCmdBindPipeline(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        shadowPipeline
    );

    const VkDeviceSize vertexOffset =
        0;

    vkCmdBindVertexBuffers(
        commandBuffer,
        0,
        1,
        &vertexBuffer,
        &vertexOffset
    );

    vkCmdBindIndexBuffer(
        commandBuffer,
        indexBuffer,
        0,
        VK_INDEX_TYPE_UINT32
    );

    bindObject(
        commandBuffer,
        0
    );

    drawMesh(
        commandBuffer,
        coneMesh
    );

    bindObject(
        commandBuffer,
        1
    );

    drawMesh(
        commandBuffer,
        floorMesh
    );

    vkCmdEndRendering(
        commandBuffer
    );

    transitionShadowImage(
        commandBuffer,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    );
}

void recordMainPass(
    VkCommandBuffer commandBuffer,
    const graphics::internal::FrameData& fd
) {
    auto& context =
        graphics::internal::context;

    VkClearValue clears[2]{};

    clears[0].color.float32[0] =
        0.04f;

    clears[0].color.float32[1] =
        0.05f;

    clears[0].color.float32[2] =
        0.08f;

    clears[0].color.float32[3] =
        1.0f;

    clears[1].depthStencil.depth =
        1.0f;

    VkRenderPassBeginInfo renderPass{};

    renderPass.sType =
        VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;

    renderPass.renderPass =
        context.render_pass;

    renderPass.framebuffer =
        fd.framebuffer;

    renderPass.renderArea.offset =
        {0, 0};

    renderPass.renderArea.extent =
        context.swapchain_extent;

    renderPass.clearValueCount =
        2;

    renderPass.pClearValues =
        clears;

    vkCmdBeginRenderPass(
        commandBuffer,
        &renderPass,
        VK_SUBPASS_CONTENTS_INLINE
    );

    VkViewport viewport{};

    viewport.width =
        static_cast<float>(
            context.swapchain_extent.width
        );

    viewport.height =
        static_cast<float>(
            context.swapchain_extent.height
        );

    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;

    vkCmdSetViewport(
        commandBuffer,
        0,
        1,
        &viewport
    );

    VkRect2D scissor{};

    scissor.offset =
        {0, 0};

    scissor.extent =
        context.swapchain_extent;

    vkCmdSetScissor(
        commandBuffer,
        0,
        1,
        &scissor
    );

    vkCmdBindPipeline(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        mainPipeline
    );

    const VkDeviceSize vertexOffset =
        0;

    vkCmdBindVertexBuffers(
        commandBuffer,
        0,
        1,
        &vertexBuffer,
        &vertexOffset
    );

    vkCmdBindIndexBuffer(
        commandBuffer,
        indexBuffer,
        0,
        VK_INDEX_TYPE_UINT32
    );

    bindObject(
        commandBuffer,
        0
    );

    drawMesh(
        commandBuffer,
        coneMesh
    );

    bindObject(
        commandBuffer,
        1
    );

    drawMesh(
        commandBuffer,
        floorMesh
    );

    vkCmdEndRenderPass(
        commandBuffer
    );
}

} // namespace

bool initialize() {
    auto& context =
        graphics::internal::context;
    if (
        !createUploadCommandPool() ||
        !createGeometry() ||
        !createAlbedoTexture() ||
        !createShadowResources() ||
        !createDescriptors() ||
        !createPipelineLayout() ||
        !createMainPipeline() ||
        !createShadowPipeline()
    ) {
        shutdown();
        return false;
    }

    return true;
}

void shutdown() {
    auto& context =
        graphics::internal::context;

    vkQueueWaitIdle(
        context.graphics_queue
    );

    if (shadowPipeline) {
        vkDestroyPipeline(
            context.device,
            shadowPipeline,
            nullptr
        );
    }

    if (mainPipeline) {
        vkDestroyPipeline(
            context.device,
            mainPipeline,
            nullptr
        );
    }

    if (pipelineLayout) {
        vkDestroyPipelineLayout(
            context.device,
            pipelineLayout,
            nullptr
        );
    }

    if (descriptorPool) {
        vkDestroyDescriptorPool(
            context.device,
            descriptorPool,
            nullptr
        );
    }

    if (descriptorSetLayout) {
        vkDestroyDescriptorSetLayout(
            context.device,
            descriptorSetLayout,
            nullptr
        );
    }

    if (shadowSampler) {
        vkDestroySampler(
            context.device,
            shadowSampler,
            nullptr
        );
    }

    if (shadowImageView) {
        vkDestroyImageView(
            context.device,
            shadowImageView,
            nullptr
        );
    }

    if (shadowImage) {
        vmaDestroyImage(
            context.allocator,
            shadowImage,
            shadowAllocation
        );
    }

    if (albedoSampler) {
        vkDestroySampler(
            context.device,
            albedoSampler,
            nullptr
        );
    }

    if (albedoImageView) {
        vkDestroyImageView(
            context.device,
            albedoImageView,
            nullptr
        );
    }

    if (albedoImage) {
        vmaDestroyImage(
            context.allocator,
            albedoImage,
            albedoAllocation
        );
    }

    if (uniformBuffer) {
        vmaDestroyBuffer(
            context.allocator,
            uniformBuffer,
            uniformAllocation
        );
    }

    if (indexBuffer) {
        vmaDestroyBuffer(
            context.allocator,
            indexBuffer,
            indexAllocation
        );
    }

    if (vertexBuffer) {
        vmaDestroyBuffer(
            context.allocator,
            vertexBuffer,
            vertexAllocation
        );
    }

    if (uploadCommandPool) {
        vkDestroyCommandPool(
            context.device,
            uploadCommandPool,
            nullptr
        );
    }
}

void update(
    [[maybe_unused]] double time
) {
    ImGui::Begin("Lab 4");

    ImGui::TextUnformatted(
        "Shadow mapping / directional light"
    );

    ImGui::Separator();

    ImGui::TextUnformatted(
        "Camera"
    );

    ImGui::DragFloat3(
        "Position",
        cameraPosition,
        0.05f
    );

    ImGui::DragFloat3(
        "Rotation",
        cameraRotation,
        1.0f
    );

    ImGui::SliderFloat(
        "FOV",
        &cameraFov,
        20.0f,
        120.0f
    );

    ImGui::Separator();

    ImGui::TextUnformatted(
        "Sun"
    );

    ImGui::DragFloat3(
        "Direction",
        lightDirection,
        0.05f
    );

    ImGui::ColorEdit3(
        "Light color",
        lightColor
    );

    ImGui::SliderFloat(
        "Light intensity",
        &lightIntensity,
        0.0f,
        10.0f
    );

    ImGui::Separator();

    // Required lab 4 controls.
    ImGui::TextUnformatted(
        "Shadow"
    );

    ImGui::SliderFloat(
        "Ortho area",
        &shadowArea,
        2.0f,
        15.0f
    );

    ImGui::SliderFloat(
        "Depth bias",
        &shadowBias,
        0.0f,
        0.02f,
        "%.5f"
    );

    ImGui::Separator();

    ImGui::TextUnformatted(
        "Ambient"
    );

    ImGui::ColorEdit3(
        "Ambient color",
        ambientColor
    );

    ImGui::SliderFloat(
        "Ambient intensity",
        &ambientIntensity,
        0.0f,
        1.0f
    );

    ImGui::Separator();

    ImGui::TextUnformatted(
        "Material"
    );

    ImGui::ColorEdit3(
        "Specular color",
        specularColor
    );

    ImGui::SliderFloat(
        "Shininess",
        &shininess,
        1.0f,
        128.0f
    );

    ImGui::End();
}

void render(
    const graphics::internal::FrameData& fd
) {
    updateUniforms();

    vkResetCommandBuffer(
        fd.command_buffer,
        0
    );

    VkCommandBufferBeginInfo begin{};

    begin.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    begin.flags =
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(
            fd.command_buffer,
            &begin
        ) != VK_SUCCESS) {

        return;
    }

    // 1) Depth from the sun -> shadow map.
    recordShadowPass(
        fd.command_buffer
    );

    // 2) Normal scene render samples the shadow map.
    recordMainPass(
        fd.command_buffer,
        fd
    );

    vkEndCommandBuffer(
        fd.command_buffer
    );
}

} // namespace application



