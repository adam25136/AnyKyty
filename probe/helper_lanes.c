#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SIZE 256
#define COUNTERS 64
#define WAIT_NS 10000000000ull

enum {
    LIVE = 0, SUBGROUPS = 1, QUADS = 2, ACT_HIST = 3, QB_HIST = 8, VIS_HIST = 13, LIVE_HIST = 18,
    ORPHAN_BALLOT = 23, ORPHAN_QB = 24, ORPHAN_VIS = 25, LAYOUT_BAD = 26, LIVE_NOT_ACTIVE = 27,
    STUCK_SUBGROUPS = 28, STUCK_LIVE = 29, MISSED_LIVE = 30, DOUBLE_LIVE = 31, MAX_ITERS = 32,
    SUM_ITERS = 33, SUBGROUP_SIZE = 34, HELPERS_BALLOT = 35, HELPERS_VIS = 36, STUCK_HELPER_BITS = 37,
    STUCK_LIVE_BITS = 38, FINISHED_SUBGROUPS = 39, MIN_SUBGROUP_SIZE = 40
};

static PFN_vkGetInstanceProcAddr gipa;
#define FN(name) static PFN_##name name
FN(vkCreateInstance); FN(vkEnumeratePhysicalDevices); FN(vkGetPhysicalDeviceProperties2);
FN(vkGetPhysicalDeviceFeatures2); FN(vkGetPhysicalDeviceMemoryProperties); FN(vkGetPhysicalDeviceQueueFamilyProperties);
FN(vkCreateDevice); FN(vkGetDeviceProcAddr); FN(vkDestroyDevice); FN(vkDestroyInstance);
FN(vkGetDeviceQueue); FN(vkCreateBuffer); FN(vkGetBufferMemoryRequirements); FN(vkAllocateMemory);
FN(vkBindBufferMemory); FN(vkMapMemory); FN(vkCreateImage); FN(vkGetImageMemoryRequirements);
FN(vkBindImageMemory); FN(vkCreateImageView); FN(vkCreateShaderModule); FN(vkCreateDescriptorSetLayout);
FN(vkCreateDescriptorPool); FN(vkAllocateDescriptorSets); FN(vkUpdateDescriptorSets); FN(vkCreatePipelineLayout);
FN(vkCreateGraphicsPipelines); FN(vkCreateCommandPool); FN(vkAllocateCommandBuffers); FN(vkResetCommandPool);
FN(vkBeginCommandBuffer); FN(vkEndCommandBuffer); FN(vkCmdPipelineBarrier); FN(vkCmdBeginRendering);
FN(vkCmdEndRendering); FN(vkCmdBindPipeline); FN(vkCmdBindDescriptorSets); FN(vkCmdPushConstants);
FN(vkCmdBindVertexBuffers); FN(vkCmdDraw); FN(vkCreateFence); FN(vkResetFences); FN(vkWaitForFences);
FN(vkQueueSubmit); FN(vkDeviceWaitIdle);

static VkPhysicalDevice physical;
static VkPhysicalDeviceMemoryProperties memory_props;
static VkDevice device;
static VkQueue queue;

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { printf("FAILED %s: %d\n", what, r); exit(1); }
}

static uint32_t find_type(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < memory_props.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (memory_props.memoryTypes[i].propertyFlags & want) == want) return i;
    printf("FAILED no memory type for bits 0x%x flags 0x%x\n", bits, want);
    exit(1);
}

static VkBuffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, void** mapped) {
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    VkBuffer buffer;
    check(vkCreateBuffer(device, &info, NULL, &buffer), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    VkMemoryAllocateInfo alloc = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &alloc, NULL, &memory), "vkAllocateMemory buffer");
    check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
    check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, mapped), "vkMapMemory");
    return buffer;
}

static void* read_file(const char* path, size_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("FAILED open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void* data = malloc(*size);
    if (fread(data, 1, *size, f) != *size) { printf("FAILED read %s\n", path); exit(1); }
    fclose(f);
    return data;
}

static VkShaderModule load_module(const char* path) {
    size_t size;
    void* code = read_file(path, &size);
    VkShaderModuleCreateInfo info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = size;
    info.pCode = code;
    VkShaderModule module;
    check(vkCreateShaderModule(device, &info, NULL, &module), path);
    free(code);
    return module;
}

static uint64_t rng_state;
static double rnd(void) {
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

static float to_ndc(double pixel) { return (float)(pixel / (SIZE / 2.0) - 1.0); }

static uint32_t build_geometry(int scene, float* v, uint32_t max_vertices) {
    uint32_t n = 0;
    rng_state = 774u + (uint64_t)scene * 1000003u;
    if (scene == 0) {
        while (n + 6 <= max_vertices && n < 20000 * 6) {
            double cx = rnd() * SIZE, cy = rnd() * SIZE, s = 0.5 + rnd() * 3.5;
            for (int k = 0; k < 3; k++) {
                v[n++] = to_ndc(cx + (rnd() * 2 - 1) * s);
                v[n++] = to_ndc(cy + (rnd() * 2 - 1) * s);
            }
        }
    } else if (scene == 1) {
        while (n + 6 <= max_vertices && n < 4000 * 6) {
            double x = rnd() * SIZE, y = rnd() * SIZE, angle = rnd() * 6.283185307179586;
            double length = 8 + rnd() * 56, width = 0.25 + rnd() * 1.25;
            double dx = cos(angle), dy = sin(angle), nx = -dy, ny = dx;
            v[n++] = to_ndc(x - nx * width / 2); v[n++] = to_ndc(y - ny * width / 2);
            v[n++] = to_ndc(x + nx * width / 2); v[n++] = to_ndc(y + ny * width / 2);
            v[n++] = to_ndc(x + dx * length);    v[n++] = to_ndc(y + dy * length);
        }
    } else {
        v[n++] = -1; v[n++] = -1; v[n++] = 3; v[n++] = -1; v[n++] = -1; v[n++] = 3;
    }
    return n / 2;
}


FN(vkCmdSetViewport); FN(vkCmdSetScissor);

typedef struct { const char* name; int geometry; int image; int depth; int32_t sx, sy; uint32_t sw, sh; } Case;
static const Case cases[] = {
    {"small triangles (20,000, 0.5-4 px)", 0, 0, 0, 0, 0, 256, 256},
    {"slivers (4,000, 0.25-1.5 px wide)", 1, 0, 0, 0, 0, 256, 256},
    {"one full-screen triangle", 2, 0, 0, 0, 0, 256, 256},
    {"full-screen triangle, scissor at (1,1) size 253x253", 2, 0, 0, 1, 1, 253, 253},
    {"small triangles, scissor at (1,1) size 253x253", 0, 0, 0, 1, 1, 253, 253},
    {"full-screen triangle on a 255x255 target", 2, 1, 0, 0, 0, 255, 255},
    {"small triangles on a 255x255 target", 0, 1, 0, 0, 0, 255, 255},
    {"full-screen triangle behind a depth prepass of the small triangles (early fragment tests)", 2, 0, 1, 0, 0, 256, 256},
};
#define CASES ((int)(sizeof(cases) / sizeof(cases[0])))
#define MAX_VARIANTS 32

typedef struct { int mr, fq, exec, kill, early, div, ctrl; } Variant;
static const char* exec_names[3] = {"Kyty copy (WQM of live)", "WQM & ballot(true)", "WQM & QuadBallot(true)"};

static VkImage make_image(VkFormat format, uint32_t size, VkImageUsageFlags usage, VkImageAspectFlags aspect, VkImageView* view) {
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = (VkExtent3D){size, size, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    VkImage image;
    check(vkCreateImage(device, &info, NULL, &image), "vkCreateImage");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, image, &req);
    VkMemoryAllocateInfo alloc = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &alloc, NULL, &memory), "vkAllocateMemory image");
    check(vkBindImageMemory(device, image, memory, 0), "vkBindImageMemory");
    VkImageViewCreateInfo view_info = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = (VkImageSubresourceRange){aspect, 0, 1, 0, 1};
    check(vkCreateImageView(device, &view_info, NULL, view), "vkCreateImageView");
    return image;
}

static VkPipeline make_pipeline(VkPipelineLayout layout, VkShaderModule vs, VkShaderModule fs, int depth, int prepass) {
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";
    VkVertexInputBindingDescription vb = {0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription va = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vb;
    vi.vertexAttributeDescriptionCount = 1; vi.pVertexAttributeDescriptions = &va;
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = prepass ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = prepass ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState blend = {0};
    blend.colorWriteMask = prepass ? 0 : VK_COLOR_COMPONENT_R_BIT;
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1; cb.pAttachments = &blend;
    VkDynamicState dynamic[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2; dy.pDynamicStates = dynamic;
    VkFormat color_format = VK_FORMAT_R32_UINT;
    VkPipelineRenderingCreateInfo rendering = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1; rendering.pColorAttachmentFormats = &color_format;
    rendering.depthAttachmentFormat = depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo pipe = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipe.pNext = &rendering;
    pipe.stageCount = prepass ? 1 : 2; pipe.pStages = stages;
    pipe.pVertexInputState = &vi; pipe.pInputAssemblyState = &ia; pipe.pViewportState = &vp;
    pipe.pRasterizationState = &rs; pipe.pMultisampleState = &ms; pipe.pColorBlendState = &cb;
    pipe.pDepthStencilState = depth ? &ds : NULL;
    pipe.pDynamicState = &dy;
    pipe.layout = layout;
    VkPipeline pipeline;
    check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipe, NULL, &pipeline), "vkCreateGraphicsPipelines");
    return pipeline;
}

static void print_hist(const char* label, const uint64_t* h, int from, int to) {
    printf("   %s", label);
    for (int i = from; i <= to; i++) printf("%s%llu", i == from ? " " : "/", (unsigned long long)h[i]);
    printf("\n");
}

int main(int argc, char** argv) {
    int plain = 0, rounds = 3;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plain")) plain = 1;
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
    }
    setvbuf(stdout, NULL, _IONBF, 0);
#ifdef _WIN32
    HMODULE loader = LoadLibraryA("vulkan-1.dll");
    if (!loader) { printf("no vulkan-1.dll\n"); return 1; }
    gipa = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(loader, "vkGetInstanceProcAddr");
#else
    void* loader = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!loader) { printf("no libvulkan.so.1\n"); return 1; }
    gipa = (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
#endif
    vkCreateInstance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "helper_lanes";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    VkInstance instance;
    check(vkCreateInstance(&instance_info, NULL, &instance), "vkCreateInstance");
#define IFN(name) name = (PFN_##name)gipa(instance, #name)
    IFN(vkEnumeratePhysicalDevices); IFN(vkGetPhysicalDeviceProperties2); IFN(vkGetPhysicalDeviceFeatures2);
    IFN(vkGetPhysicalDeviceMemoryProperties); IFN(vkGetPhysicalDeviceQueueFamilyProperties); IFN(vkCreateDevice);
    IFN(vkGetDeviceProcAddr); IFN(vkDestroyInstance);
    uint32_t count = 1;
    VkResult er = vkEnumeratePhysicalDevices(instance, &count, &physical);
    if (er != VK_SUCCESS && er != VK_INCOMPLETE) check(er, "vkEnumeratePhysicalDevices");

    VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties subgroup = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    subgroup.pNext = &driver;
    VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(physical, &props);
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    VkPhysicalDeviceShaderQuadControlFeaturesKHR quad_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR mr_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    mr_have.pNext = &quad_have;
    VkPhysicalDeviceVulkan13Features v13_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13_have.pNext = &mr_have;
    VkPhysicalDeviceFeatures2 features_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features_have.pNext = &v13_have;
    vkGetPhysicalDeviceFeatures2(physical, &features_have);
    printf("GPU: %s, driver %s %s, Vulkan %u.%u.%u\n", props.properties.deviceName, driver.driverName, driver.driverInfo,
           VK_API_VERSION_MAJOR(props.properties.apiVersion), VK_API_VERSION_MINOR(props.properties.apiVersion),
           VK_API_VERSION_PATCH(props.properties.apiVersion));
    printf("subgroupSize %u, supportedStages 0x%x (fragment %s), supportedOperations 0x%x (ballot %s, shuffle %s, quad %s), quadOperationsInAllStages %u\n",
           subgroup.subgroupSize, subgroup.supportedStages, (subgroup.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) ? "yes" : "no",
           subgroup.supportedOperations, (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) ? "yes" : "no",
           (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) ? "yes" : "no",
           (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) ? "yes" : "no", subgroup.quadOperationsInAllStages);
    printf("shaderMaximalReconvergence %u, shaderQuadControl %u, dynamicRendering %u, fragmentStoresAndAtomics %u\n", mr_have.shaderMaximalReconvergence,
           quad_have.shaderQuadControl, v13_have.dynamicRendering, features_have.features.fragmentStoresAndAtomics);
    printf("device: %s\n", plain ? "no extensions (--plain), only the variants without the two execution modes" :
                                   "VK_KHR_shader_maximal_reconvergence + VK_KHR_shader_quad_control enabled");

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, NULL);
    VkQueueFamilyProperties families[16];
    if (family_count > 16) family_count = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families);
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; i++)
        if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { family = i; break; }
    if (family == UINT32_MAX) { printf("FAILED no graphics queue\n"); return 1; }
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkPhysicalDeviceShaderQuadControlFeaturesKHR quad_on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
    quad_on.shaderQuadControl = VK_TRUE;
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR mr_on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    mr_on.shaderMaximalReconvergence = VK_TRUE;
    mr_on.pNext = &quad_on;
    VkPhysicalDeviceVulkan13Features v13_on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13_on.dynamicRendering = VK_TRUE;
    v13_on.pNext = plain ? NULL : &mr_on;
    VkPhysicalDeviceFeatures2 features_on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features_on.pNext = &v13_on;
    features_on.features.fragmentStoresAndAtomics = VK_TRUE;
    const char* extensions[] = {VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME, VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME};
    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &features_on;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = plain ? 0 : 2;
    device_info.ppEnabledExtensionNames = extensions;
    if (!plain && (!mr_have.shaderMaximalReconvergence || !quad_have.shaderQuadControl)) { printf("FAILED features missing\n"); return 1; }
    check(vkCreateDevice(physical, &device_info, NULL, &device), "vkCreateDevice");
#define DFN(name) name = (PFN_##name)vkGetDeviceProcAddr(device, #name)
    DFN(vkDestroyDevice); DFN(vkGetDeviceQueue); DFN(vkCreateBuffer); DFN(vkGetBufferMemoryRequirements);
    DFN(vkAllocateMemory); DFN(vkBindBufferMemory); DFN(vkMapMemory); DFN(vkCreateImage);
    DFN(vkGetImageMemoryRequirements); DFN(vkBindImageMemory); DFN(vkCreateImageView); DFN(vkCreateShaderModule);
    DFN(vkCreateDescriptorSetLayout); DFN(vkCreateDescriptorPool); DFN(vkAllocateDescriptorSets);
    DFN(vkUpdateDescriptorSets); DFN(vkCreatePipelineLayout); DFN(vkCreateGraphicsPipelines); DFN(vkCreateCommandPool);
    DFN(vkAllocateCommandBuffers); DFN(vkResetCommandPool); DFN(vkBeginCommandBuffer); DFN(vkEndCommandBuffer);
    DFN(vkCmdPipelineBarrier); DFN(vkCmdBeginRendering); DFN(vkCmdEndRendering); DFN(vkCmdBindPipeline);
    DFN(vkCmdBindDescriptorSets); DFN(vkCmdPushConstants); DFN(vkCmdBindVertexBuffers); DFN(vkCmdDraw);
    DFN(vkCreateFence); DFN(vkResetFences); DFN(vkWaitForFences); DFN(vkQueueSubmit); DFN(vkDeviceWaitIdle);
    DFN(vkCmdSetViewport); DFN(vkCmdSetScissor);
    vkGetDeviceQueue(device, family, 0, &queue);

    uint32_t* counters;
    VkBuffer counter_buffer = make_buffer(COUNTERS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, (void**)&counters);
    const uint32_t max_floats = (20000 + 4000 + 1) * 6;
    float* vertices;
    VkBuffer vertex_buffer = make_buffer((VkDeviceSize)max_floats * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, (void**)&vertices);
    uint32_t geom_first[3], geom_count[3], used = 0;
    for (int g = 0; g < 3; g++) {
        geom_first[g] = used / 2;
        geom_count[g] = build_geometry(g, vertices + used, max_floats - used);
        used += geom_count[g] * 2;
    }
    printf("geometry: %u, %u and %u vertices\n", geom_count[0], geom_count[1], geom_count[2]);

    VkImageView views[2], depth_view;
    VkImage images[2];
    const uint32_t image_size[2] = {256, 255};
    for (int i = 0; i < 2; i++)
        images[i] = make_image(VK_FORMAT_R32_UINT, image_size[i], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &views[i]);
    VkImage depth_image = make_image(VK_FORMAT_D32_SFLOAT, 256, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth_view);

    VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo set_layout_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_layout_info.bindingCount = 1;
    set_layout_info.pBindings = &binding;
    VkDescriptorSetLayout set_layout;
    check(vkCreateDescriptorSetLayout(device, &set_layout_info, NULL, &set_layout), "vkCreateDescriptorSetLayout");
    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    VkDescriptorPool descriptor_pool;
    check(vkCreateDescriptorPool(device, &pool_info, NULL, &descriptor_pool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo set_alloc = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_alloc.descriptorPool = descriptor_pool;
    set_alloc.descriptorSetCount = 1;
    set_alloc.pSetLayouts = &set_layout;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(device, &set_alloc, &set), "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo buffer_desc = {counter_buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_desc;
    vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
    VkPushConstantRange push_range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 12};
    VkPipelineLayoutCreateInfo layout_info = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push_range;
    VkPipelineLayout pipeline_layout;
    check(vkCreatePipelineLayout(device, &layout_info, NULL, &pipeline_layout), "vkCreatePipelineLayout");

    VkShaderModule vs = load_module("vs.spv");
    Variant variants[MAX_VARIANTS];
    VkPipeline pipelines[MAX_VARIANTS];
    int variant_count = 0;
    for (int mr = 0; mr < 2; mr++) for (int fq = 0; fq < 2; fq++) {
        if (plain && (mr || fq)) continue;
        for (int ex = 0; ex < 3; ex++) variants[variant_count++] = (Variant){mr, fq, ex, 0, 0, 0, 0};
        variants[variant_count++] = (Variant){mr, fq, 0, 0, 1, 0, 0};
        variants[variant_count++] = (Variant){mr, fq, 0, 0, 0, 1, 0};
    }
    variants[variant_count++] = (Variant){0, 0, 0, 1, 0, 0, 0};
    for (int ex = 0; ex < 3; ex++) variants[variant_count++] = (Variant){0, 0, ex, 0, 0, 0, 1};
    for (int v = 0; v < variant_count; v++) {
        char path[64];
        snprintf(path, sizeof(path), "fs_mr%d_fq%d_e%d_k%d_z%d_d%d_c%d.spv", variants[v].mr, variants[v].fq, variants[v].exec, variants[v].kill, variants[v].early, variants[v].div, variants[v].ctrl);
        pipelines[v] = make_pipeline(pipeline_layout, vs, load_module(path), variants[v].early, 0);
    }
    VkPipeline prepass = make_pipeline(pipeline_layout, vs, VK_NULL_HANDLE, 1, 1);

    VkCommandPoolCreateInfo cmd_pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmd_pool_info.queueFamilyIndex = family;
    VkCommandPool cmd_pool;
    check(vkCreateCommandPool(device, &cmd_pool_info, NULL, &cmd_pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cmd_alloc = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_alloc.commandPool = cmd_pool;
    cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device, &cmd_alloc, &cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    check(vkCreateFence(device, &fence_info, NULL, &fence), "vkCreateFence");

    static uint64_t sums[CASES][MAX_VARIANTS][COUNTERS];
    static uint32_t maxes[CASES][MAX_VARIANTS], sg_min[CASES][MAX_VARIANTS], sg_max[CASES][MAX_VARIANTS];
    static int runs[CASES][MAX_VARIANTS];
    for (int s = 0; s < CASES; s++) for (int v = 0; v < variant_count; v++) sg_min[s][v] = UINT32_MAX;
    printf("rounds %d, loop limit 256 passes, keys = hash of the pixel mod 4, 13 or 64 by round, seed 774 + round\n", rounds);

    for (int round = 0; round < rounds; round++) {
        for (int s = 0; s < CASES; s++) {
            const Case* k = &cases[s];
            for (int step = 0; step < variant_count; step++) {
                int v = (step + round * 5 + s) % variant_count;
                if (variants[v].early != k->depth) continue;
                memset(counters, 0, COUNTERS * 4);
                counters[MIN_SUBGROUP_SIZE] = UINT32_MAX;
                check(vkResetCommandPool(device, cmd_pool, 0), "vkResetCommandPool");
                VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
                VkImageMemoryBarrier barriers[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
                barriers[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barriers[0].image = images[k->image];
                barriers[0].subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                barriers[1] = barriers[0];
                barriers[1].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                barriers[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                barriers[1].image = depth_image;
                barriers[1].subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                     0, 0, NULL, 0, NULL, k->depth ? 2 : 1, barriers);
                VkRenderingAttachmentInfo color = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                color.imageView = views[k->image];
                color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingAttachmentInfo depth = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                depth.imageView = depth_view;
                depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depth.clearValue.depthStencil.depth = 1.0f;
                VkRenderingInfo rendering_info = {VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering_info.renderArea = (VkRect2D){{0, 0}, {image_size[k->image], image_size[k->image]}};
                rendering_info.layerCount = 1;
                rendering_info.colorAttachmentCount = 1;
                rendering_info.pColorAttachments = &color;
                rendering_info.pDepthAttachment = k->depth ? &depth : NULL;
                vkCmdBeginRendering(cmd, &rendering_info);
                VkViewport viewport = {0, 0, (float)image_size[k->image], (float)image_size[k->image], 0, 1};
                VkRect2D scissor = {{k->sx, k->sy}, {k->sw, k->sh}};
                vkCmdSetViewport(cmd, 0, 1, &viewport);
                vkCmdSetScissor(cmd, 0, 1, &scissor);
                VkDeviceSize offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
                if (k->depth) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, prepass);
                    vkCmdDraw(cmd, geom_count[0], 1, geom_first[0], 1);
                }
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[v]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &set, 0, NULL);
                const uint32_t key_mods[3] = {4, 13, 64}; uint32_t push[3] = {256, key_mods[round % 3], 774u + (uint32_t)round};
                vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), push);
                vkCmdDraw(cmd, geom_count[k->geometry], 1, geom_first[k->geometry], 0);
                vkCmdEndRendering(cmd);
                VkMemoryBarrier to_host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                to_host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, NULL, 0, NULL);
                check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
                VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
                submit.commandBufferCount = 1;
                submit.pCommandBuffers = &cmd;
                check(vkResetFences(device, 1, &fence), "vkResetFences");
                check(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");
                check(vkWaitForFences(device, 1, &fence, VK_TRUE, WAIT_NS), "vkWaitForFences");
                for (int i = 0; i < COUNTERS; i++) sums[s][v][i] += counters[i];
                if (counters[MAX_ITERS] > maxes[s][v]) maxes[s][v] = counters[MAX_ITERS];
                if (counters[MIN_SUBGROUP_SIZE] < sg_min[s][v]) sg_min[s][v] = counters[MIN_SUBGROUP_SIZE];
                if (counters[SUBGROUP_SIZE] > sg_max[s][v]) sg_max[s][v] = counters[SUBGROUP_SIZE];
                runs[s][v]++;
            }
        }
        printf("round %d of %d done\n", round + 1, rounds);
    }

    for (int s = 0; s < CASES; s++) {
        printf("\n== case %d: %s\n", s, cases[s].name);
        for (int v = 0; v < variant_count; v++) {
            if (!runs[s][v]) continue;
            const uint64_t* c = sums[s][v];
            printf("-- maximal reconvergence %s, full quads %s, early tests %s, OpKill at the end %s, divergent work %s, control (quad lane 3 helpers skip the probe) %s, loop exec: %s (%d draws)\n",
                   variants[v].mr ? "ON " : "off", variants[v].fq ? "ON " : "off", variants[v].early ? "ON " : "off",
                   variants[v].kill ? "ON " : "off", variants[v].div ? "ON " : "off", variants[v].ctrl ? "ON " : "off", exec_names[variants[v].exec], runs[s][v]);
            printf("   live invocations %llu, quads with a live lane %llu, subgroups with a live lane %llu, subgroup size %u-%u\n",
                   (unsigned long long)c[LIVE], (unsigned long long)c[QUADS], (unsigned long long)c[SUBGROUPS], sg_min[s][v], sg_max[s][v]);
            print_hist("quads by live lanes 1/2/3/4:", c + LIVE_HIST, 1, 4);
            print_hist("quads by lanes in subgroupBallot(true) 0/1/2/3/4:", c + ACT_HIST, 0, 4);
            print_hist("quads by lanes in Kyty's QuadBallot(true) 0/1/2/3/4:", c + QB_HIST, 0, 4);
            print_hist("quads by lanes that answer a quad broadcast 0/1/2/3/4:", c + VIS_HIST, 0, 4);
            printf("   helper lanes in subgroupBallot(true) %llu, helper lanes that answer a quad broadcast %llu\n",
                   (unsigned long long)c[HELPERS_BALLOT], (unsigned long long)c[HELPERS_VIS]);
            printf("   quads whose WQM bits include a lane missing from: subgroupBallot(true) %llu, QuadBallot(true) %llu, quad broadcast %llu\n",
                   (unsigned long long)c[ORPHAN_BALLOT], (unsigned long long)c[ORPHAN_QB], (unsigned long long)c[ORPHAN_VIS]);
            printf("   quads not laid out as lanes 4k..4k+3 = one 2x2 pixel block: %llu; live lanes missing from subgroupBallot(true): %llu\n",
                   (unsigned long long)c[LAYOUT_BAD], (unsigned long long)c[LIVE_NOT_ACTIVE]);
            printf("   waterfall: subgroups at the 256-pass limit %llu of %llu (bits left: helper %llu, live %llu); finished subgroups max %u passes, mean %.2f\n",
                   (unsigned long long)c[STUCK_SUBGROUPS], (unsigned long long)c[SUBGROUPS], (unsigned long long)c[STUCK_HELPER_BITS],
                   (unsigned long long)c[STUCK_LIVE_BITS], maxes[s][v],
                   c[FINISHED_SUBGROUPS] ? (double)c[SUM_ITERS] / (double)c[FINISHED_SUBGROUPS] : 0.0);
            printf("   live lanes: in a stuck subgroup %llu, never matched %llu, matched more than once %llu\n",
                   (unsigned long long)c[STUCK_LIVE], (unsigned long long)c[MISSED_LIVE], (unsigned long long)c[DOUBLE_LIVE]);
        }
    }
    vkDeviceWaitIdle(device);
    printf("\nDONE\n");
    return 0;
}
