#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GIB (1ull << 30)
#define MIB (1ull << 20)
#define WAIT_NS 10000000000ull

static PFN_vkGetInstanceProcAddr gipa;
#define FN(name) static PFN_##name name
FN(vkCreateInstance); FN(vkDestroyInstance); FN(vkEnumeratePhysicalDevices); FN(vkGetPhysicalDeviceProperties2);
FN(vkGetPhysicalDeviceMemoryProperties); FN(vkGetPhysicalDeviceQueueFamilyProperties); FN(vkCreateDevice);
FN(vkGetDeviceProcAddr); FN(vkDestroyDevice); FN(vkGetDeviceQueue); FN(vkGetDeviceBufferMemoryRequirements);
FN(vkCreateBuffer); FN(vkDestroyBuffer); FN(vkGetBufferMemoryRequirements); FN(vkAllocateMemory); FN(vkFreeMemory);
FN(vkQueueBindSparse); FN(vkCreateFence); FN(vkDestroyFence); FN(vkWaitForFences); FN(vkResetFences);
FN(vkDeviceWaitIdle); FN(vkGetMemoryHostPointerPropertiesEXT); FN(vkGetBufferDeviceAddress);

static const VkBufferUsageFlags MIRROR_USAGE =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
    VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
static const VkBufferCreateFlags SPARSE_FLAGS = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;

static VkInstance instance;
static VkPhysicalDevice physical;
static VkPhysicalDeviceMemoryProperties memory_props;
static uint32_t sparse_family = UINT32_MAX;

static const char* flag_text(VkMemoryPropertyFlags f, char* out) {
    out[0] = 0;
    if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) strcat(out, "DEVICE_LOCAL ");
    if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) strcat(out, "HOST_VISIBLE ");
    if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) strcat(out, "HOST_COHERENT ");
    if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) strcat(out, "HOST_CACHED ");
    if (!out[0]) strcat(out, "none ");
    return out;
}

static void print_types(const char* label, uint32_t bits) {
    char text[128];
    printf("  %s 0x%x:", label, bits);
    for (uint32_t t = 0; t < memory_props.memoryTypeCount; t++)
        if (bits >> t & 1u) printf(" [%u heap %u %s]", t, memory_props.memoryTypes[t].heapIndex,
                                   flag_text(memory_props.memoryTypes[t].propertyFlags, text));
    printf("\n");
}

static VkDevice make_device(int host_import) {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, sparse_family, 1, &priority};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12};
    f13.maintenance4 = VK_TRUE;
    VkPhysicalDeviceFeatures features = {0};
    features.sparseBinding = VK_TRUE;
    features.sparseResidencyBuffer = VK_TRUE;
    const char* ext[] = {"VK_EXT_external_memory_host"};
    VkDeviceCreateInfo info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &queue, 0, NULL,
                               host_import ? 1u : 0u, ext, &features};
    VkDevice device = VK_NULL_HANDLE;
    VkResult r = vkCreateDevice(physical, &info, NULL, &device);
    if (r != VK_SUCCESS) { printf("vkCreateDevice: %d\n", r); return VK_NULL_HANDLE; }
#define DL(name) name = (PFN_##name)vkGetDeviceProcAddr(device, #name)
    DL(vkDestroyDevice); DL(vkGetDeviceQueue); DL(vkGetDeviceBufferMemoryRequirements); DL(vkCreateBuffer);
    DL(vkDestroyBuffer); DL(vkGetBufferMemoryRequirements); DL(vkAllocateMemory); DL(vkFreeMemory);
    DL(vkQueueBindSparse); DL(vkCreateFence); DL(vkDestroyFence); DL(vkWaitForFences); DL(vkResetFences);
    DL(vkDeviceWaitIdle); DL(vkGetBufferDeviceAddress);
    if (host_import) DL(vkGetMemoryHostPointerPropertiesEXT);
    return device;
}

static VkMemoryRequirements requirements(VkDevice device, VkBufferCreateFlags flags, VkDeviceSize size,
                                         VkBufferUsageFlags usage) {
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, flags, size, usage};
    VkDeviceBufferMemoryRequirements query = {VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, NULL, &info};
    VkMemoryRequirements2 out = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceBufferMemoryRequirements(device, &query, &out);
    return out.memoryRequirements;
}

static VkResult bind_wait(VkDevice device, VkQueue queue, VkFence fence, VkBuffer buffer, VkDeviceSize offset,
                          VkDeviceSize size, VkDeviceMemory memory) {
    VkSparseMemoryBind bind = {offset, size, memory, 0, 0};
    VkSparseBufferMemoryBindInfo buffer_bind = {buffer, 1, &bind};
    VkBindSparseInfo info = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    info.bufferBindCount = 1;
    info.pBufferBinds = &buffer_bind;
    vkResetFences(device, 1, &fence);
    VkResult r = vkQueueBindSparse(queue, 1, &info, fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(device, 1, &fence, VK_TRUE, WAIT_NS);
    return r;
}

static VkDeviceMemory allocate(VkDevice device, VkDeviceSize size, uint32_t type, VkResult* result) {
    VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL,
                                       VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, size, type};
    VkDeviceMemory memory = VK_NULL_HANDLE;
    *result = vkAllocateMemory(device, &info, NULL, &memory);
    return *result == VK_SUCCESS ? memory : VK_NULL_HANDLE;
}

static void bind_each_type(VkDevice device) {
    VkQueue queue;
    vkGetDeviceQueue(device, sparse_family, 0, &queue);
    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    vkCreateFence(device, &fence_info, NULL, &fence);
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, SPARSE_FLAGS, 32 * MIB, MIRROR_USAGE};
    VkBuffer buffer;
    VkResult r = vkCreateBuffer(device, &info, NULL, &buffer);
    if (r != VK_SUCCESS) { printf("  32 MiB sparse buffer: %d\n", r); return; }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    printf("  created 32 MiB sparse buffer: memoryTypeBits 0x%x, alignment %llu\n", req.memoryTypeBits,
           (unsigned long long)req.alignment);
    for (uint32_t t = 0; t < memory_props.memoryTypeCount; t++) {
        if (!(req.memoryTypeBits >> t & 1u)) continue;
        VkDeviceMemory memory = allocate(device, req.alignment, t, &r);
        if (!memory) { printf("  type %u: allocate %d\n", t, r); continue; }
        VkResult bound = bind_wait(device, queue, fence, buffer, 0, req.alignment, memory);
        VkResult unbound = bind_wait(device, queue, fence, buffer, 0, req.alignment, VK_NULL_HANDLE);
        printf("  type %u: bind %d, unbind %d\n", t, bound, unbound);
        vkFreeMemory(device, memory, NULL);
    }
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyFence(device, fence, NULL);
}

static void mirror_size_probe(VkDeviceSize space) {
    static const uint64_t sizes[] = {864 * GIB, 832 * GIB, 800 * GIB, 768 * GIB, 704 * GIB,
                                     640 * GIB, 512 * GIB, 256 * GIB, 128 * GIB, 64 * GIB};
    const uint64_t headroom = 96 * GIB;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        uint64_t size = sizes[i];
        if (size > space) { printf("  %llu GiB: above sparseAddressSpaceSize\n", (unsigned long long)(size / GIB)); continue; }
        VkDevice device = make_device(0);
        if (!device) return;
        VkQueue queue;
        vkGetDeviceQueue(device, sparse_family, 0, &queue);
        VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        vkCreateFence(device, &fence_info, NULL, &fence);
        VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, SPARSE_FLAGS, size, MIRROR_USAGE};
        VkBuffer buffer = VK_NULL_HANDLE, room = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkResult made = vkCreateBuffer(device, &info, NULL, &buffer);
        VkResult r = made;
        VkResult bound = r, unbound = r, room_made = VK_NOT_READY, room_bound = VK_NOT_READY;
        uint64_t room_size = 0;
        if (r == VK_SUCCESS) {
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device, buffer, &req);
            uint32_t type = UINT32_MAX;
            for (uint32_t t = 0; t < memory_props.memoryTypeCount && type == UINT32_MAX; t++)
                if ((req.memoryTypeBits >> t & 1u) && (memory_props.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) type = t;
            memory = allocate(device, req.alignment, type, &r);
            bound = memory ? bind_wait(device, queue, fence, buffer, size - req.alignment, req.alignment, memory) : r;
            unbound = bound == VK_SUCCESS ? bind_wait(device, queue, fence, buffer, size - req.alignment, req.alignment, VK_NULL_HANDLE) : bound;
            room_size = (space > size ? space - size : 0);
            if (room_size > headroom) room_size = headroom;
            room_size &= ~(req.alignment - 1);
            if (unbound == VK_SUCCESS && room_size >= req.alignment) {
                VkBufferCreateInfo room_info = info;
                room_info.size = room_size;
                room_made = vkCreateBuffer(device, &room_info, NULL, &room);
                if (room_made == VK_SUCCESS)
                    room_bound = bind_wait(device, queue, fence, room, room_size - req.alignment, req.alignment, memory);
            }
        }
        printf("  %llu GiB: buffer %d, bind at end %d, unbind %d, room %llu GiB: buffer %d, bind %d\n",
               (unsigned long long)(size / GIB), made, bound, unbound,
               (unsigned long long)(room_size / GIB), room_made, room_bound);
        int lost = bound == VK_ERROR_DEVICE_LOST || unbound == VK_ERROR_DEVICE_LOST || room_bound == VK_ERROR_DEVICE_LOST;
        if (!lost && bound != VK_TIMEOUT && room_bound != VK_TIMEOUT) {
            vkDeviceWaitIdle(device);
            if (room) vkDestroyBuffer(device, room, NULL);
            if (buffer) vkDestroyBuffer(device, buffer, NULL);
            if (memory) vkFreeMemory(device, memory, NULL);
            vkDestroyFence(device, fence, NULL);
            vkDestroyDevice(device, NULL);
        }
        if (room_bound == VK_SUCCESS) { printf("  first size that binds with room: %llu GiB\n", (unsigned long long)(size / GIB)); return; }
        if (lost || bound == VK_TIMEOUT || room_bound == VK_TIMEOUT) { printf("  stopped\n"); return; }
    }
}

static void host_import(VkDevice device, uint32_t sparse_bits) {
    const SIZE_T size = 2 * MIB;
    void* private_memory = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, (DWORD)size, NULL);
    void* view = section ? MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size) : NULL;
    void* view2 = section ? MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size) : NULL;
    struct { const char* name; void* ptr; } cases[] = {
        {"VirtualAlloc (private)", private_memory},
        {"MapViewOfFile of a pagefile section", view},
        {"second MapViewOfFile of the same section", view2},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (!cases[i].ptr) { printf("  %s: no pointer\n", cases[i].name); continue; }
        memset(cases[i].ptr, 0x5a, 4096);
        VkMemoryHostPointerPropertiesEXT props = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        VkResult r = vkGetMemoryHostPointerPropertiesEXT(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                                         cases[i].ptr, &props);
        printf("  %s: properties %d, ", cases[i].name, r);
        print_types("memoryTypeBits", props.memoryTypeBits);
        printf("    in the sparse mask: 0x%x\n", props.memoryTypeBits & sparse_bits);
        for (uint32_t t = 0; t < memory_props.memoryTypeCount && r == VK_SUCCESS; t++) {
            if (!(props.memoryTypeBits >> t & 1u)) continue;
            VkImportMemoryHostPointerInfoEXT import = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, NULL,
                                                       VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, cases[i].ptr};
            VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &import, size, t};
            VkDeviceMemory memory = VK_NULL_HANDLE;
            VkResult a = vkAllocateMemory(device, &info, NULL, &memory);
            printf("    import as type %u: %d\n", t, a);
            if (a == VK_SUCCESS) vkFreeMemory(device, memory, NULL);
        }
    }
    if (view2) UnmapViewOfFile(view2);
    if (view) UnmapViewOfFile(view);
    if (section) CloseHandle(section);
    if (private_memory) VirtualFree(private_memory, 0, MEM_RELEASE);
}

int main(int argc, char** argv) {
    int skip_size_probe = argc > 1 && strcmp(argv[1], "--no-size-probe") == 0;
    HMODULE loader = LoadLibraryA("vulkan-1.dll");
    if (!loader) { printf("no vulkan-1.dll\n"); return 1; }
    gipa = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(loader, "vkGetInstanceProcAddr");
#define IL(name) name = (PFN_##name)gipa(instance, #name)
    IL(vkCreateInstance);
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "sparse_probe", 1, NULL, 0, VK_API_VERSION_1_3};
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app};
    VkResult r = vkCreateInstance(&instance_info, NULL, &instance);
    if (r != VK_SUCCESS) { printf("vkCreateInstance: %d\n", r); return 1; }
    IL(vkDestroyInstance); IL(vkEnumeratePhysicalDevices); IL(vkGetPhysicalDeviceProperties2);
    IL(vkGetPhysicalDeviceMemoryProperties); IL(vkGetPhysicalDeviceQueueFamilyProperties); IL(vkCreateDevice);
    IL(vkGetDeviceProcAddr);
    uint32_t count = 8;
    VkPhysicalDevice devices[8];
    vkEnumeratePhysicalDevices(instance, &count, devices);
    VkPhysicalDeviceMaintenance4Properties m4 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
    VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m4};
    for (uint32_t i = 0; i < count; i++) {
        vkGetPhysicalDeviceProperties2(devices[i], &props);
        if (props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { physical = devices[i]; break; }
    }
    if (!physical) { printf("no discrete GPU\n"); return 1; }
    uint32_t v = props.properties.driverVersion;
    printf("%s, driver %u.%02u (raw 0x%x), Vulkan %u.%u.%u\n", props.properties.deviceName, v >> 22, (v >> 14) & 0xff, v,
           VK_API_VERSION_MAJOR(props.properties.apiVersion), VK_API_VERSION_MINOR(props.properties.apiVersion),
           VK_API_VERSION_PATCH(props.properties.apiVersion));
    printf("sparseAddressSpaceSize %llu GiB (0x%llx), maxBufferSize %llu GiB\n",
           (unsigned long long)(props.properties.limits.sparseAddressSpaceSize / GIB),
           (unsigned long long)props.properties.limits.sparseAddressSpaceSize, (unsigned long long)(m4.maxBufferSize / GIB));
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    char text[128];
    for (uint32_t h = 0; h < memory_props.memoryHeapCount; h++)
        printf("heap %u: %.2f GiB%s\n", h, memory_props.memoryHeaps[h].size / (double)GIB,
               memory_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? " DEVICE_LOCAL" : "");
    for (uint32_t t = 0; t < memory_props.memoryTypeCount; t++)
        printf("type %u: heap %u, %s\n", t, memory_props.memoryTypes[t].heapIndex,
               flag_text(memory_props.memoryTypes[t].propertyFlags, text));
    uint32_t families = 16;
    VkQueueFamilyProperties family_props[16];
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, family_props);
    for (uint32_t f = 0; f < families; f++) {
        printf("queue family %u: flags 0x%x, %u queues\n", f, family_props[f].queueFlags, family_props[f].queueCount);
        if ((family_props[f].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) && sparse_family == UINT32_MAX) sparse_family = f;
    }
    printf("sparse family %u\n", sparse_family);
    VkDevice device = make_device(1);
    if (!device) return 1;
    if (argc > 1 && strcmp(argv[1], "--vuid-control") == 0) {
        VkBufferCreateInfo zero = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
        VkBuffer buffer = VK_NULL_HANDLE;
        printf("zero-size buffer control: %d\n", vkCreateBuffer(device, &zero, NULL, &buffer));
        return 0;
    }
    printf("\nmemory requirements (vkGetDeviceBufferMemoryRequirements):\n");
    struct { const char* name; VkBufferCreateFlags flags; VkDeviceSize size; VkBufferUsageFlags usage; } queries[] = {
        {"sparse, mirror usage, 32 MiB", SPARSE_FLAGS, 32 * MIB, MIRROR_USAGE},
        {"sparse, mirror usage, 64 GiB", SPARSE_FLAGS, 64 * GIB, MIRROR_USAGE},
        {"sparse, mirror usage, 768 GiB", SPARSE_FLAGS, 768 * GIB, MIRROR_USAGE},
        {"sparse, transfer only, 32 MiB", SPARSE_FLAGS, 32 * MIB, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT},
        {"sparse binding only (no residency), mirror usage, 32 MiB", VK_BUFFER_CREATE_SPARSE_BINDING_BIT, 32 * MIB, MIRROR_USAGE},
        {"not sparse, mirror usage, 32 MiB", 0, 32 * MIB, MIRROR_USAGE},
    };
    uint32_t sparse_bits = 0;
    for (size_t i = 0; i < sizeof(queries) / sizeof(queries[0]); i++) {
        VkMemoryRequirements req = requirements(device, queries[i].flags, queries[i].size, queries[i].usage);
        printf(" %s: alignment %llu\n", queries[i].name, (unsigned long long)req.alignment);
        print_types("memoryTypeBits", req.memoryTypeBits);
        if (i == 0) sparse_bits = req.memoryTypeBits;
    }
    printf("\nbind and unbind one block of each type in a 32 MiB sparse buffer:\n");
    bind_each_type(device);
    printf("\nhost pointer import (VK_EXT_external_memory_host, 2 MiB):\n");
    host_import(device, sparse_bits);
    vkDestroyDevice(device, NULL);
    if (!skip_size_probe) {
        printf("\nmirror size probe (AnyKyty's sizes, one block bound at the end, then 96 GiB of room beside it):\n");
        mirror_size_probe(props.properties.limits.sparseAddressSpaceSize);
    }
    vkDestroyInstance(instance, NULL);
    return 0;
}
