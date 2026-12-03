#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <emmintrin.h>
#include <spirv/unified1/spirv.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KIB 1024ull
#define MIB (1024ull * 1024ull)
#define WAIT_NS 5000000000ull
#define MAX_TRIALS 256

static PFN_vkGetInstanceProcAddr gipa;
#define FN(name) static PFN_##name name
FN(vkCreateInstance); FN(vkDestroyInstance); FN(vkEnumeratePhysicalDevices); FN(vkGetPhysicalDeviceProperties);
FN(vkGetPhysicalDeviceMemoryProperties); FN(vkCreateDevice); FN(vkGetDeviceProcAddr);
FN(vkGetPhysicalDeviceCalibrateableTimeDomainsKHR); FN(vkDestroyDevice); FN(vkGetDeviceQueue); FN(vkCreateBuffer);
FN(vkDestroyBuffer); FN(vkGetBufferMemoryRequirements); FN(vkAllocateMemory); FN(vkFreeMemory); FN(vkBindBufferMemory);
FN(vkMapMemory); FN(vkCreateCommandPool); FN(vkDestroyCommandPool); FN(vkResetCommandPool); FN(vkAllocateCommandBuffers);
FN(vkBeginCommandBuffer); FN(vkEndCommandBuffer); FN(vkCmdCopyBuffer); FN(vkCmdPipelineBarrier); FN(vkCmdWriteTimestamp);
FN(vkCmdResetQueryPool); FN(vkCreateQueryPool); FN(vkDestroyQueryPool); FN(vkGetQueryPoolResults); FN(vkQueueSubmit);
FN(vkCreateSemaphore); FN(vkDestroySemaphore); FN(vkWaitSemaphores); FN(vkGetSemaphoreCounterValue);
FN(vkDeviceWaitIdle); FN(vkGetMemoryHostPointerPropertiesEXT); FN(vkGetCalibratedTimestampsKHR);
FN(vkSignalSemaphore); FN(vkCreateShaderModule); FN(vkDestroyShaderModule); FN(vkCreatePipelineLayout);
FN(vkDestroyPipelineLayout); FN(vkCreateComputePipelines); FN(vkDestroyPipeline); FN(vkCmdBindPipeline);
FN(vkCmdPushConstants); FN(vkCmdDispatch); FN(vkGetBufferDeviceAddress); FN(vkCmdFillBuffer); FN(vkCreateEvent);
FN(vkDestroyEvent); FN(vkResetEvent); FN(vkGetEventStatus); FN(vkCmdSetEvent);

static VkPhysicalDevice physical;
static VkPhysicalDeviceMemoryProperties memory_props;
static VkDevice device;
static VkQueue queue;
static VkCommandPool pool;
static VkSemaphore timeline;
static uint64_t timeline_value;
static double tick_us;
static double qpc_per_ns;
static double timestamp_ns;

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { printf("FAILED %s: %d\n", what, r); exit(1); }
}

__attribute__((noinline)) static void store_copy(void* dst, const void* src, size_t bytes) {
    __m128i* d = (__m128i*)dst;
    const __m128i* s = (const __m128i*)src;
    for (size_t i = 0; i < bytes / 16; i++) _mm_store_si128(d + i, _mm_loadu_si128(s + i));
}

static uint64_t now_ticks(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return (uint64_t)t.QuadPart; }

static uint32_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)(x ^ (x >> 31));
}

static uint32_t find_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t t = 0; t < memory_props.memoryTypeCount; t++) {
        VkMemoryPropertyFlags f = memory_props.memoryTypes[t].propertyFlags;
        if ((bits >> t & 1u) && (f & want) == want && !(f & avoid)) return t;
    }
    return UINT32_MAX;
}

static VkBuffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, int imported) {
    VkExternalMemoryBufferCreateInfo external = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL,
                                                 VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, imported ? &external : NULL, 0, size, usage};
    VkBuffer buffer;
    check(vkCreateBuffer(device, &info, NULL, &buffer), "vkCreateBuffer");
    return buffer;
}

static VkDeviceMemory bind_new(VkBuffer buffer, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, void** mapped) {
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    uint32_t type = find_type(req.memoryTypeBits, want, avoid);
    if (type == UINT32_MAX) { printf("FAILED no memory type\n"); exit(1); }
    VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, req.size, type};
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &info, NULL, &memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
    if (mapped) check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, mapped), "vkMapMemory");
    return memory;
}

static VkDeviceMemory bind_import(VkBuffer buffer, void* host, VkDeviceSize size, int cached, uint32_t* type_out) {
    VkMemoryHostPointerPropertiesEXT props = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    check(vkGetMemoryHostPointerPropertiesEXT(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host, &props),
          "vkGetMemoryHostPointerPropertiesEXT");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = find_type(req.memoryTypeBits & props.memoryTypeBits,
                              cached ? coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT : coherent,
                              cached ? 0 : VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (type == UINT32_MAX) { printf("FAILED no import type\n"); exit(1); }
    VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkImportMemoryHostPointerInfoEXT import = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, &flags,
                                               VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host};
    VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &import, size, type};
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &info, NULL, &memory), "import");
    check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory import");
    *type_out = type;
    return memory;
}

static VkCommandBuffer begin_buffer(void) {
    VkCommandBufferAllocateInfo alloc = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device, &alloc, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
    return cmd;
}

typedef struct { VkBuffer a, b; VkDeviceSize size; uint32_t repeats; } Delay;

static void record_delay(VkCommandBuffer cmd, const Delay* delay) {
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    VkBufferCopy region = {0, 0, delay->size};
    for (uint32_t i = 0; i < delay->repeats; i++) {
        vkCmdCopyBuffer(cmd, delay->a, delay->b, 1, &region);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, NULL,
                             0, NULL);
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, NULL, 0, NULL, 0, NULL);
}

enum { READER_COPY, READER_SHADER, READER_COUNT };
static const char* reader_names[READER_COUNT] = {"vkCmdCopyBuffer", "compute shader"};
enum { SHADER_GROUP = 64 };
static VkPipeline copy_pipeline;
static VkPipelineLayout copy_layout;

static uint32_t spirv_words[256];
static uint32_t spirv_count;

static void spirv_op(SpvOp op, uint32_t operands, const uint32_t* words) {
    if (spirv_count + operands + 1 > sizeof(spirv_words) / sizeof(spirv_words[0])) { printf("FAILED shader too long\n"); exit(1); }
    spirv_words[spirv_count++] = (operands + 1) << SpvWordCountShift | op;
    for (uint32_t i = 0; i < operands; i++) spirv_words[spirv_count++] = words[i];
}

#define OP(op, ...)                                                   \
    do {                                                              \
        const uint32_t operands_[] = {__VA_ARGS__};                   \
        spirv_op(op, sizeof(operands_) / sizeof(operands_[0]), operands_); \
    } while (0)

static void build_copy_shader(void) {
    enum {
        Void = 1, VoidFn, Uint, Int, Uvec4, Uvec3, InUvec3, InUint, GlobalId, Words, Block, BlockPointer, Push, PushPointer,
        PushVariable, PushMember, Uvec4Pointer, Uint0, Int0, Int1, Main, Entry, IdPointer, Id, SrcMember, Src, DstMember, Dst,
        From, Value, To, Bound
    };
    spirv_count = 0;
    spirv_words[spirv_count++] = SpvMagicNumber;
    spirv_words[spirv_count++] = 0x00010500;
    spirv_words[spirv_count++] = 0;
    spirv_words[spirv_count++] = Bound;
    spirv_words[spirv_count++] = 0;
    OP(SpvOpCapability, SpvCapabilityShader);
    OP(SpvOpCapability, SpvCapabilityPhysicalStorageBufferAddresses);
    OP(SpvOpMemoryModel, SpvAddressingModelPhysicalStorageBuffer64, SpvMemoryModelGLSL450);
    OP(SpvOpEntryPoint, SpvExecutionModelGLCompute, Main, 0x6e69616d, 0, GlobalId, PushVariable);
    OP(SpvOpExecutionMode, Main, SpvExecutionModeLocalSize, SHADER_GROUP, 1, 1);
    OP(SpvOpDecorate, GlobalId, SpvDecorationBuiltIn, SpvBuiltInGlobalInvocationId);
    OP(SpvOpDecorate, Words, SpvDecorationArrayStride, 16);
    OP(SpvOpDecorate, Block, SpvDecorationBlock);
    OP(SpvOpMemberDecorate, Block, 0, SpvDecorationOffset, 0);
    OP(SpvOpDecorate, Push, SpvDecorationBlock);
    OP(SpvOpMemberDecorate, Push, 0, SpvDecorationOffset, 0);
    OP(SpvOpMemberDecorate, Push, 1, SpvDecorationOffset, 8);
    OP(SpvOpTypeVoid, Void);
    OP(SpvOpTypeFunction, VoidFn, Void);
    OP(SpvOpTypeInt, Uint, 32, 0);
    OP(SpvOpTypeInt, Int, 32, 1);
    OP(SpvOpTypeVector, Uvec4, Uint, 4);
    OP(SpvOpTypeVector, Uvec3, Uint, 3);
    OP(SpvOpTypePointer, InUvec3, SpvStorageClassInput, Uvec3);
    OP(SpvOpTypePointer, InUint, SpvStorageClassInput, Uint);
    OP(SpvOpVariable, InUvec3, GlobalId, SpvStorageClassInput);
    OP(SpvOpTypeRuntimeArray, Words, Uvec4);
    OP(SpvOpTypeStruct, Block, Words);
    OP(SpvOpTypePointer, BlockPointer, SpvStorageClassPhysicalStorageBuffer, Block);
    OP(SpvOpTypeStruct, Push, BlockPointer, BlockPointer);
    OP(SpvOpTypePointer, PushPointer, SpvStorageClassPushConstant, Push);
    OP(SpvOpVariable, PushPointer, PushVariable, SpvStorageClassPushConstant);
    OP(SpvOpTypePointer, PushMember, SpvStorageClassPushConstant, BlockPointer);
    OP(SpvOpTypePointer, Uvec4Pointer, SpvStorageClassPhysicalStorageBuffer, Uvec4);
    OP(SpvOpConstant, Uint, Uint0, 0);
    OP(SpvOpConstant, Int, Int0, 0);
    OP(SpvOpConstant, Int, Int1, 1);
    OP(SpvOpFunction, Void, Main, SpvFunctionControlMaskNone, VoidFn);
    OP(SpvOpLabel, Entry);
    OP(SpvOpAccessChain, InUint, IdPointer, GlobalId, Uint0);
    OP(SpvOpLoad, Uint, Id, IdPointer);
    OP(SpvOpAccessChain, PushMember, SrcMember, PushVariable, Int0);
    OP(SpvOpLoad, BlockPointer, Src, SrcMember);
    OP(SpvOpAccessChain, PushMember, DstMember, PushVariable, Int1);
    OP(SpvOpLoad, BlockPointer, Dst, DstMember);
    OP(SpvOpAccessChain, Uvec4Pointer, From, Src, Int0, Id);
    OP(SpvOpLoad, Uvec4, Value, From, SpvMemoryAccessAlignedMask, 16);
    OP(SpvOpAccessChain, Uvec4Pointer, To, Dst, Int0, Id);
    OP(SpvOpStore, To, Value, SpvMemoryAccessAlignedMask, 16);
    spirv_op(SpvOpReturn, 0, NULL);
    spirv_op(SpvOpFunctionEnd, 0, NULL);
}

static void create_copy_pipeline(void) {
    build_copy_shader();
    VkShaderModuleCreateInfo module_info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spirv_count * 4, spirv_words};
    VkShaderModule module;
    check(vkCreateShaderModule(device, &module_info, NULL, &module), "vkCreateShaderModule");
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo layout_info = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, 1, &range};
    check(vkCreatePipelineLayout(device, &layout_info, NULL, &copy_layout), "vkCreatePipelineLayout");
    VkComputePipelineCreateInfo pipeline_info = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                                                            VK_SHADER_STAGE_COMPUTE_BIT, module, "main", NULL};
    pipeline_info.layout = copy_layout;
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, NULL, &copy_pipeline), "vkCreateComputePipelines");
    vkDestroyShaderModule(device, module, NULL);
}

static VkDeviceAddress address_of(VkBuffer buffer) {
    VkBufferDeviceAddressInfo info = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, buffer};
    return vkGetBufferDeviceAddress(device, &info);
}

static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to, VkAccessFlags written,
                    VkAccessFlags used) {
    VkMemoryBarrier memory = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, written, used};
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &memory, 0, NULL, 0, NULL);
}

static void record_read(VkCommandBuffer cmd, int reader, VkBuffer src, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size) {
    if (reader == READER_COPY) {
        VkBufferCopy region = {0, offset, size};
        vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    } else {
        const VkDeviceAddress addresses[2] = {address_of(src), address_of(dst) + offset};
        vkCmdPushConstants(cmd, copy_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(addresses), addresses);
        vkCmdDispatch(cmd, (uint32_t)(size / 16 / SHADER_GROUP), 1, 1);
    }
}

#define FLAG_STRIDE (4 * KIB)
#define FLAG_DONE 2u

typedef struct {
    int reader;
    VkBuffer src, dst, flags, marks, scratch;
    VkQueryPool queries;
    VkDeviceSize size;
    uint32_t slices, before;
    VkEvent warmed;
} Reads;

enum { LATER_PLAIN, LATER_DELAYED, LATER_WARM_DELAYED };

static int use_flags = 1;

static VkCommandBuffer record_reads(const Reads* r, int first_part, int shape, const Delay* delay) {
    VkCommandBuffer cmd = begin_buffer();
    const VkPipelineStageFlags stage = r->reader == READER_COPY ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkAccessFlags read_access = r->reader == READER_COPY ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
    const VkAccessFlags write_access = r->reader == READER_COPY ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT;
    if (r->reader == READER_SHADER) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, copy_pipeline);
    if (first_part) {
        vkCmdResetQueryPool(cmd, r->queries, 0, r->slices + 3);
        vkCmdFillBuffer(cmd, r->dst, 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, r->marks, 0, VK_WHOLE_SIZE, UINT32_MAX);
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    } else {
        barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0);
    }
    if (shape == LATER_WARM_DELAYED) {
        record_read(cmd, r->reader, r->src, r->scratch, 0, r->size);
        barrier(cmd, stage, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, write_access, 0);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, r->queries, r->slices + 2);
        vkCmdSetEvent(cmd, r->warmed, stage);
    }
    if (shape != LATER_PLAIN) record_delay(cmd, delay);
    const uint32_t begin = first_part ? 0 : r->before;
    const uint32_t end = first_part ? r->before : r->slices;
    for (uint32_t i = begin; i < end; i++) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, r->queries, i);
        if (!first_part && use_flags) {
            VkBufferCopy mark = {(VkDeviceSize)i * FLAG_STRIDE, (VkDeviceSize)i * 4, 4};
            vkCmdCopyBuffer(cmd, r->flags, r->marks, 1, &mark);
            barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, stage, 0, 0);
        }
        record_read(cmd, r->reader, r->src, r->dst, (VkDeviceSize)i * r->size, r->size);
        barrier(cmd, stage, stage | VK_PIPELINE_STAGE_TRANSFER_BIT, write_access, read_access | write_access);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, r->queries, first_part ? r->slices + 1 : r->slices);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    return cmd;
}

static VkCommandBuffer record_readback(VkBuffer dst, VkBuffer readback, VkDeviceSize bytes) {
    VkCommandBuffer cmd = begin_buffer();
    VkMemoryBarrier written = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &written, 0, NULL, 0,
                         NULL);
    VkBufferCopy region = {0, 0, bytes};
    vkCmdCopyBuffer(cmd, dst, readback, 1, &region);
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    return cmd;
}

static VkSemaphore gate;
static uint64_t gate_value;

static void submit_gated(VkCommandBuffer cmd, uint64_t signal, uint64_t wait) {
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkTimelineSemaphoreSubmitInfo values = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, wait ? 1u : 0u, &wait,
                                            1, &signal};
    VkSubmitInfo info = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &values, wait ? 1u : 0u, &gate, &stage, 1, &cmd, 1, &timeline};
    check(vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE), "vkQueueSubmit");
}

static void submit(VkCommandBuffer cmd, uint64_t signal) { submit_gated(cmd, signal, 0); }

static void open_gate(uint64_t value) {
    VkSemaphoreSignalInfo info = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, NULL, gate, value};
    check(vkSignalSemaphore(device, &info), "vkSignalSemaphore");
}

static void wait_value(uint64_t value) {
    VkSemaphoreWaitInfo info = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, NULL, 0, 1, &timeline, &value};
    check(vkWaitSemaphores(device, &info, WAIT_NS), "vkWaitSemaphores");
}

static double time_delay(const Delay* delay) {
    VkCommandBuffer cmd = begin_buffer();
    record_delay(cmd, delay);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    double best = 1e9;
    for (int i = 0; i < 5; i++) {
        const uint64_t t0 = now_ticks();
        submit(cmd, ++timeline_value);
        wait_value(timeline_value);
        const double us = (double)(now_ticks() - t0) * tick_us;
        if (us < best) best = us;
    }
    check(vkResetCommandPool(device, pool, 0), "vkResetCommandPool");
    return best;
}

static uint64_t counter(void) {
    uint64_t value = 0;
    check(vkGetSemaphoreCounterValue(device, timeline, &value), "vkGetSemaphoreCounterValue");
    return value;
}

static void poll_value(uint64_t value) {
    const uint64_t start = now_ticks();
    while (counter() < value)
        if ((double)(now_ticks() - start) * tick_us > 5e6) { printf("FAILED poll timeout\n"); exit(1); }
}

static void poll_event(VkEvent event) {
    const uint64_t start = now_ticks();
    while (vkGetEventStatus(device, event) != VK_EVENT_SET)
        if ((double)(now_ticks() - start) * tick_us > 5e6) { printf("FAILED event poll timeout\n"); exit(1); }
}

static void calibrate(uint64_t* gpu, uint64_t* qpc, uint64_t* deviation) {
    VkCalibratedTimestampInfoKHR infos[2] = {
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, NULL, VK_TIME_DOMAIN_DEVICE_KHR},
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, NULL, VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR},
    };
    uint64_t values[2];
    check(vkGetCalibratedTimestampsKHR(device, 2, infos, values, deviation), "vkGetCalibratedTimestampsKHR");
    *gpu = values[0];
    *qpc = values[1];
}

static int compare_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return x < y ? -1 : x > y;
}

static double quantile(const double* sorted, int n, double q) {
    if (n == 0) return 0.0;
    double pos = q * (double)(n - 1);
    int low = (int)pos;
    int high = low + 1 < n ? low + 1 : low;
    return sorted[low] + (sorted[high] - sorted[low]) * (pos - (double)low);
}

static void summary(const char* name, double* values, int n) {
    qsort(values, (size_t)n, sizeof(double), compare_double);
    printf(" %s %.1f [%.1f-%.1f]", name, quantile(values, n, 0.5), quantile(values, n, 0.25), quantile(values, n, 0.75));
}

enum { WHEN_BEFORE, WHEN_DURING, WHEN_AFTER, WHEN_COUNT };
enum { SEEN_OLD, SEEN_NEW, SEEN_MIXED, SEEN_OTHER, SEEN_COUNT };
static const char* when_names[WHEN_COUNT] = {"ended before the write", "overlapped the write", "started after the write"};
static const char* flag_names[2] = {"did not see the write-done flag", "saw the write-done flag"};

typedef struct {
    int trials, first_slices, first_old, raced_trials, after_trials, warm_before;
    int flagged[2][SEEN_COUNT];
    int later[WHEN_COUNT][SEEN_COUNT];
    int contradictions, flag_missing, mixed, mixed_prefix, stale_flagged, stale_after, early_new, regressed_reads;
    double stale_flagged_max_us, stale_after_max_us, mixed_new_fraction_sum, early_new_max_us;
    uint64_t words_neither, regressed_words;
    uint64_t max_deviation_ns;
    double wait_us[MAX_TRIALS], write_us[MAX_TRIALS], anchor_us[MAX_TRIALS];
    double* read_us;
    int reads;
} Stats;

__attribute__((noinline)) static void flush_range(const void* start, size_t bytes) {
    const char* c = (const char*)start;
    for (size_t i = 0; i < bytes; i += 64) _mm_clflush(c + i);
    _mm_mfence();
}

__attribute__((noinline)) static void set_flags(volatile uint32_t* flags, uint32_t begin, uint32_t end, uint32_t value) {
    for (uint32_t i = begin; i < end; i++) flags[(size_t)i * (FLAG_STRIDE / 4)] = value;
    for (uint32_t i = begin; i < end; i++) _mm_clflush((const void*)&flags[(size_t)i * (FLAG_STRIDE / 4)]);
    _mm_mfence();
}

static double to_qpc(uint64_t stamp, uint64_t cal_gpu, uint64_t cal_qpc) {
    return (double)cal_qpc + (double)(int64_t)(stamp - cal_gpu) * timestamp_ns * qpc_per_ns;
}

enum { KIND_PRIVATE, KIND_SECTION };
enum { ARM_NO_WAIT, ARM_FLUSH, ARM_DELAYED, ARM_WARM, ARM_GATE, ARM_SUBMIT_AFTER, ARM_WAIT, ARM_COUNT };
static const char* arm_names[ARM_COUNT] = {
    "NO WAIT: rewrite while the later reads run",
    "NO WAIT + CLFLUSH: the same, then clflush every line of the range and mfence",
    "DELAYED, NO SYNC: the later reads' submission starts with GPU-only work that outlasts the rewrite, no host-to-GPU sync",
    "WARM DELAYED, NO SYNC: the same, but that submission first reads the range once, and the CPU waits for that read"
    " before rewriting",
    "SEMAPHORE GATE: the later reads' submission waits on a timeline value the CPU signals after the rewrite",
    "SUBMIT AFTER: the later reads are submitted after the rewrite",
    "WAIT: the CPU waits for the later reads, then rewrites",
};

static void run_case(int reader, int kind, int cached, VkDeviceSize size, uint32_t slices, uint32_t before, int rounds,
                     int per_round, uint64_t seed, const Delay* delay) {
    if (size % (16 * SHADER_GROUP)) { printf("FAILED size not a multiple of %d bytes\n", 16 * SHADER_GROUP); exit(1); }
    void* gpu_view = NULL;
    void* cpu_view = NULL;
    HANDLE section = NULL;
    if (kind == KIND_PRIVATE) {
        gpu_view = cpu_view = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    } else {
        section = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, (DWORD)(size >> 32), (DWORD)size, NULL);
        cpu_view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size);
        gpu_view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size);
    }
    const VkDeviceSize flag_bytes = (VkDeviceSize)slices * FLAG_STRIDE;
    uint32_t* flags_host = (uint32_t*)VirtualAlloc(NULL, flag_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!gpu_view || !cpu_view || !flags_host) { printf("FAILED host memory\n"); exit(1); }
    const size_t words = (size_t)(size / 4);
    uint32_t* next = (uint32_t*)malloc(size);
    uint32_t* prev = (uint32_t*)malloc(size);
    uint64_t* stamps = (uint64_t*)malloc(sizeof(uint64_t) * (slices + 3));
    uint8_t* seen_new = (uint8_t*)malloc(words);

    const VkBufferUsageFlags shader_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer src = make_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | shader_usage, 1);
    uint32_t src_type = 0;
    VkDeviceMemory src_memory = bind_import(src, gpu_view, size, cached, &src_type);
    VkBuffer flags = make_buffer(flag_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1);
    uint32_t flags_type = 0;
    VkDeviceMemory flags_memory = bind_import(flags, flags_host, flag_bytes, cached, &flags_type);
    VkBuffer dst = make_buffer(size * slices, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | shader_usage, 0);
    VkDeviceMemory dst_memory = bind_new(dst, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, NULL);
    VkBuffer scratch = make_buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | shader_usage, 0);
    VkDeviceMemory scratch_memory = bind_new(scratch, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, NULL);
    const VkMemoryPropertyFlags host_read =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkBuffer marks = make_buffer((VkDeviceSize)slices * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    void* marks_map = NULL;
    VkDeviceMemory marks_memory = bind_new(marks, host_read, 0, &marks_map);
    const uint32_t* mark = (const uint32_t*)marks_map;
    VkBuffer readback = make_buffer(size * slices, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    void* readback_map = NULL;
    VkDeviceMemory readback_memory = bind_new(readback, host_read, 0, &readback_map);
    const uint32_t* out = (const uint32_t*)readback_map;
    VkQueryPoolCreateInfo query_info = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, slices + 3};
    VkQueryPool queries;
    check(vkCreateQueryPool(device, &query_info, NULL, &queries), "vkCreateQueryPool");
    VkEventCreateInfo event_info = {VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    VkEvent warmed;
    check(vkCreateEvent(device, &event_info, NULL, &warmed), "vkCreateEvent");

    const Reads r = {reader, src, dst, flags, marks, scratch, queries, size, slices, before, warmed};
    VkCommandBuffer first = record_reads(&r, 1, LATER_PLAIN, NULL);
    VkCommandBuffer later[ARM_COUNT];
    later[ARM_NO_WAIT] = record_reads(&r, 0, LATER_PLAIN, NULL);
    later[ARM_DELAYED] = record_reads(&r, 0, LATER_DELAYED, delay);
    later[ARM_WARM] = record_reads(&r, 0, LATER_WARM_DELAYED, delay);
    later[ARM_FLUSH] = later[ARM_GATE] = later[ARM_SUBMIT_AFTER] = later[ARM_WAIT] = later[ARM_NO_WAIT];
    VkCommandBuffer back = record_readback(dst, readback, size * slices);

    Stats stats[ARM_COUNT];
    memset(stats, 0, sizeof(stats));
    for (int arm = 0; arm < ARM_COUNT; arm++)
        stats[arm].read_us = (double*)malloc(sizeof(double) * (size_t)rounds * per_round * slices);
    uint64_t trial = 0;
    for (int round = -1; round < rounds; round++) {
        const int steps = round < 0 ? ARM_COUNT : ARM_COUNT * per_round;
        for (int step = 0; step < steps; step++) {
            const int arm = (step + (round < 0 ? 0 : round)) % ARM_COUNT;
            const uint64_t old_seed = seed ^ (trial * 2 + 1) * 0x100000001b3ull;
            const uint64_t new_seed = seed ^ (trial * 2 + 2) * 0x100000001b3ull;
            trial++;
            for (size_t i = 0; i < words; i++) prev[i] = mix(old_seed + i);
            for (size_t i = 0; i < words; i++) next[i] = mix(new_seed + i);
            store_copy(cpu_view, prev, size);
            set_flags(flags_host, 0, slices, 0);
            if (arm == ARM_WARM) check(vkResetEvent(device, warmed), "vkResetEvent");
            const uint64_t base = timeline_value;
            submit(first, base + 1);
            if (arm == ARM_GATE) submit_gated(later[arm], base + 2, ++gate_value);
            else if (arm != ARM_SUBMIT_AFTER) submit(later[arm], base + 2);
            poll_value(base + 1);
            if (arm == ARM_WARM) poll_event(warmed);
            uint64_t cal_gpu, cal_qpc, deviation;
            calibrate(&cal_gpu, &cal_qpc, &deviation);
            const uint64_t t0 = now_ticks();
            if (arm == ARM_WAIT) wait_value(base + 2);
            const uint64_t t1 = now_ticks();
            store_copy(cpu_view, next, size);
            if (arm == ARM_FLUSH) flush_range(cpu_view, size);
            set_flags(flags_host, before, slices, FLAG_DONE);
            const uint64_t t2 = now_ticks();
            if (arm == ARM_GATE) open_gate(gate_value);
            if (arm == ARM_SUBMIT_AFTER) submit(later[arm], base + 2);
            wait_value(base + 2);
            submit(back, base + 3);
            wait_value(base + 3);
            timeline_value = base + 3;
            if (round < 0) continue;
            const uint32_t written = arm == ARM_WARM ? slices + 3 : slices + 2;
            check(vkGetQueryPoolResults(device, queries, 0, written, sizeof(uint64_t) * written, stamps, sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                  "vkGetQueryPoolResults");
            Stats* s = &stats[arm];
            if (deviation > s->max_deviation_ns) s->max_deviation_ns = deviation;
            const double margin = (double)deviation * qpc_per_ns;
            const double write_begin = (double)t1 - margin, write_end = (double)t2 + margin;
            if (arm == ARM_WARM) s->warm_before += to_qpc(stamps[slices + 2], cal_gpu, cal_qpc) < write_begin;
            int raced = 0, all_after = 1;
            memset(seen_new, 0, words);
            for (uint32_t slice = 0; slice < slices; slice++) {
                const double start = to_qpc(stamps[slice], cal_gpu, cal_qpc);
                const double end = to_qpc(slice + 1 == before ? stamps[slices + 1] : stamps[slice + 1], cal_gpu, cal_qpc);
                s->read_us[s->reads++] = (end - start) * tick_us;
                const uint32_t* o = out + (size_t)slice * words;
                int seen;
                uint64_t old_count = 0, new_count = 0, neither = 0;
                size_t first_old = words;
                if (memcmp(o, prev, size) == 0) { seen = SEEN_OLD; old_count = words; }
                else if (memcmp(o, next, size) == 0) { seen = SEEN_NEW; new_count = words; }
                else {
                    for (size_t i = 0; i < words; i++) {
                        if (o[i] == prev[i]) { old_count++; if (first_old == words) first_old = i; }
                        else if (o[i] == next[i]) new_count++;
                        else neither++;
                    }
                    seen = neither ? SEEN_OTHER : SEEN_MIXED;
                }
                s->words_neither += neither;
                if (slice < before) {
                    s->first_slices++;
                    s->first_old += seen == SEEN_OLD;
                    continue;
                }
                uint64_t regressed = 0;
                for (size_t i = 0; i < words; i++) {
                    if (o[i] == prev[i]) regressed += seen_new[i];
                    else if (o[i] == next[i]) seen_new[i] = 1;
                }
                if (regressed) { s->regressed_reads++; s->regressed_words += regressed; }
                const int when = end < write_begin ? WHEN_BEFORE : start > write_end ? WHEN_AFTER : WHEN_DURING;
                if (when == WHEN_BEFORE && seen != SEEN_OLD) {
                    const double early = ((double)t1 - end) * tick_us;
                    s->early_new++;
                    if (early > s->early_new_max_us) s->early_new_max_us = early;
                }
                raced |= when == WHEN_DURING;
                all_after &= when == WHEN_AFTER;
                s->later[when][seen]++;
                const uint32_t m = mark[slice];
                const int saw = m == FLAG_DONE;
                if (m != 0 && m != FLAG_DONE) s->flag_missing++;
                else s->flagged[saw][seen]++;
                s->contradictions += (when == WHEN_BEFORE && (seen != SEEN_OLD || saw)) ||
                                     (arm == ARM_WAIT && when == WHEN_AFTER) ||
                                     ((arm == ARM_GATE || arm == ARM_SUBMIT_AFTER) && when == WHEN_BEFORE);
                if (seen == SEEN_MIXED) {
                    s->mixed++;
                    s->mixed_new_fraction_sum += (double)new_count / (double)words;
                    if (first_old == new_count) s->mixed_prefix++;
                }
                const double late = (start - (double)t2) * tick_us;
                if (saw && seen != SEEN_NEW) {
                    s->stale_flagged++;
                    if (late > s->stale_flagged_max_us) s->stale_flagged_max_us = late;
                }
                if (when == WHEN_AFTER && seen != SEEN_NEW) {
                    s->stale_after++;
                    if (late > s->stale_after_max_us) s->stale_after_max_us = late;
                }
            }
            s->raced_trials += raced;
            s->after_trials += all_after;
            if (arm == ARM_WAIT) s->anchor_us[s->trials] = ((double)t1 - to_qpc(stamps[slices], cal_gpu, cal_qpc)) * tick_us;
            else s->anchor_us[s->trials] = (to_qpc(stamps[before], cal_gpu, cal_qpc) - (double)t2) * tick_us;
            s->wait_us[s->trials] = (double)(t1 - t0) * tick_us;
            s->write_us[s->trials] = (double)(t2 - t1) * tick_us;
            s->trials++;
        }
    }
    const char* kind_name = kind == KIND_PRIVATE ? "VirtualAlloc, one view" : "section, GPU view + CPU view";
    for (int arm = 0; arm < ARM_COUNT; arm++) {
        Stats* s = &stats[arm];
        printf("\n%s, %s, %llu KiB, import type %u, %s: %d trials, %u reads each (%u first, %u later)\n", reader_names[reader],
               kind_name, (unsigned long long)(size / KIB), src_type, arm_names[arm], s->trials, slices, before,
               slices - before);
        printf("  first reads all old: %d of %d; words matching neither pattern: %llu; flag copies missing: %d;"
               " calibration max deviation %llu ns",
               s->first_old, s->first_slices, (unsigned long long)s->words_neither, s->flag_missing,
               (unsigned long long)s->max_deviation_ns);
        if (arm == ARM_WARM) printf("; warm read placed before the write by timestamps in %d of %d trials", s->warm_before, s->trials);
        printf("\n");
        for (int f = 1; f >= 0; f--)
            printf("  later reads that %-31s old %5d  new %5d  mixed %5d  other %d\n", flag_names[f], s->flagged[f][SEEN_OLD],
                   s->flagged[f][SEEN_NEW], s->flagged[f][SEEN_MIXED], s->flagged[f][SEEN_OTHER]);
        printf("  by timestamps, widened by the calibration deviation:\n");
        for (int w = 0; w < WHEN_COUNT; w++)
            printf("    later reads that %-24s old %5d  new %5d  mixed %5d  other %d\n", when_names[w], s->later[w][SEEN_OLD],
                   s->later[w][SEEN_NEW], s->later[w][SEEN_MIXED], s->later[w][SEEN_OTHER]);
        printf("    timestamp contradictions: %d; trials with a later read overlapping the write: %d, with every later read"
               " after it: %d, of %d\n",
               s->contradictions, s->raced_trials, s->after_trials, s->trials);
        if (s->early_new)
            printf("    reads placed before the write that held new words: %d, the earliest ending %.1f us before the write"
                   " started\n",
                   s->early_new, s->early_new_max_us);
        printf("  regressed reads (an old word where an earlier later read of the trial had the new word): %d, words %llu\n",
               s->regressed_reads, (unsigned long long)s->regressed_words);
        if (s->mixed)
            printf("  mixed reads: mean new fraction %.3f, new words a prefix in %d of %d\n", s->mixed_new_fraction_sum / s->mixed,
                   s->mixed_prefix, s->mixed);
        if (s->stale_flagged)
            printf("  reads that saw the flag but returned old words: %d, the latest starting %.1f us after the write by"
                   " timestamps\n",
                   s->stale_flagged, s->stale_flagged_max_us);
        if (s->stale_after)
            printf("  reads placed after the write by timestamps that returned old words: %d, the latest starting %.1f us after"
                   " the write\n",
                   s->stale_after, s->stale_after_max_us);
        if (arm == ARM_WAIT || arm == ARM_GATE || arm == ARM_SUBMIT_AFTER) {
            printf("  causal check of the timestamps: %s, us, median [IQR]:",
                   arm == ARM_WAIT ? "the last later read ended before the CPU's wait returned, by"
                                   : "the first later read started after the write and flags were done, by");
            summary("", s->anchor_us, s->trials);
            printf(" min %.1f\n", s->anchor_us[0]);
        }
        printf("  us, median [IQR]:");
        summary("wait", s->wait_us, s->trials);
        summary("write+flags", s->write_us, s->trials);
        summary("read", s->read_us, s->reads);
        printf("\n");
    }
    fflush(stdout);
    vkDeviceWaitIdle(device);
    check(vkResetCommandPool(device, pool, 0), "vkResetCommandPool");
    vkDestroyEvent(device, warmed, NULL);
    vkDestroyQueryPool(device, queries, NULL);
    vkDestroyBuffer(device, readback, NULL);
    vkFreeMemory(device, readback_memory, NULL);
    vkDestroyBuffer(device, marks, NULL);
    vkFreeMemory(device, marks_memory, NULL);
    vkDestroyBuffer(device, scratch, NULL);
    vkFreeMemory(device, scratch_memory, NULL);
    vkDestroyBuffer(device, dst, NULL);
    vkFreeMemory(device, dst_memory, NULL);
    vkDestroyBuffer(device, flags, NULL);
    vkFreeMemory(device, flags_memory, NULL);
    vkDestroyBuffer(device, src, NULL);
    vkFreeMemory(device, src_memory, NULL);
    free(stamps);
    free(seen_new);
    for (int arm = 0; arm < ARM_COUNT; arm++) free(stats[arm].read_us);
    free(next);
    free(prev);
    VirtualFree(flags_host, 0, MEM_RELEASE);
    if (kind == KIND_PRIVATE) VirtualFree(gpu_view, 0, MEM_RELEASE);
    else { UnmapViewOfFile(gpu_view); UnmapViewOfFile(cpu_view); CloseHandle(section); }
}

int main(int argc, char** argv) {
    int rounds = 5, per_round = 4, only_kind = -1, only_cached = -1, only_reader = -1;
    uint64_t seed = 715;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--per-round") && i + 1 < argc) per_round = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--private")) only_kind = KIND_PRIVATE;
        else if (!strcmp(argv[i], "--section")) only_kind = KIND_SECTION;
        else if (!strcmp(argv[i], "--uncached")) only_cached = 0;
        else if (!strcmp(argv[i], "--cached")) only_cached = 1;
        else if (!strcmp(argv[i], "--copy")) only_reader = READER_COPY;
        else if (!strcmp(argv[i], "--shader")) only_reader = READER_SHADER;
        else if (!strcmp(argv[i], "--no-flags")) use_flags = 0;
    }
    if (rounds * per_round > MAX_TRIALS) { printf("too many trials\n"); return 1; }
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    tick_us = 1e6 / (double)frequency.QuadPart;
    qpc_per_ns = (double)frequency.QuadPart / 1e9;
    const uint64_t start = now_ticks();
    HMODULE loader = LoadLibraryA("vulkan-1.dll");
    if (!loader) { printf("no vulkan-1.dll\n"); return 1; }
    gipa = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(loader, "vkGetInstanceProcAddr");
    VkInstance instance = VK_NULL_HANDLE;
#define IL(name) name = (PFN_##name)gipa(instance, #name)
    IL(vkCreateInstance);
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "inflight_rewrite", 1, NULL, 0, VK_API_VERSION_1_3};
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app};
    check(vkCreateInstance(&instance_info, NULL, &instance), "vkCreateInstance");
    IL(vkDestroyInstance); IL(vkEnumeratePhysicalDevices); IL(vkGetPhysicalDeviceProperties);
    IL(vkGetPhysicalDeviceMemoryProperties); IL(vkCreateDevice); IL(vkGetDeviceProcAddr);
    IL(vkGetPhysicalDeviceCalibrateableTimeDomainsKHR);
    uint32_t count = 8;
    VkPhysicalDevice devices[8];
    vkEnumeratePhysicalDevices(instance, &count, devices);
    VkPhysicalDeviceProperties props;
    for (uint32_t i = 0; i < count; i++) {
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { physical = devices[i]; break; }
    }
    if (!physical) { printf("no discrete GPU\n"); return 1; }
    timestamp_ns = (double)props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    uint32_t domain_count = 8;
    VkTimeDomainKHR domains[8];
    int has_qpc = 0;
    if (vkGetPhysicalDeviceCalibrateableTimeDomainsKHR &&
        vkGetPhysicalDeviceCalibrateableTimeDomainsKHR(physical, &domain_count, domains) == VK_SUCCESS)
        for (uint32_t i = 0; i < domain_count; i++) has_qpc |= domains[i] == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
    if (!has_qpc) { printf("no calibrated QueryPerformanceCounter time domain\n"); return 1; }
    printf("%s, driver %u.%02u, seed %llu, %d rounds of %d trials per arm, arms alternate within each round\n",
           props.deviceName, props.driverVersion >> 22, (props.driverVersion >> 14) & 0xff, (unsigned long long)seed, rounds,
           per_round);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, 0, 1, &priority};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    const char* ext[] = {"VK_EXT_external_memory_host", "VK_KHR_calibrated_timestamps"};
    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12, 0, 1, &queue_info, 0, NULL, 2, ext, NULL};
    check(vkCreateDevice(physical, &device_info, NULL, &device), "vkCreateDevice");
#define DL(name) name = (PFN_##name)vkGetDeviceProcAddr(device, #name)
    DL(vkDestroyDevice); DL(vkGetDeviceQueue); DL(vkCreateBuffer); DL(vkDestroyBuffer); DL(vkGetBufferMemoryRequirements);
    DL(vkAllocateMemory); DL(vkFreeMemory); DL(vkBindBufferMemory); DL(vkMapMemory); DL(vkCreateCommandPool);
    DL(vkDestroyCommandPool); DL(vkResetCommandPool); DL(vkAllocateCommandBuffers); DL(vkBeginCommandBuffer);
    DL(vkEndCommandBuffer); DL(vkCmdCopyBuffer); DL(vkCmdPipelineBarrier); DL(vkCmdWriteTimestamp); DL(vkCmdResetQueryPool);
    DL(vkCreateQueryPool); DL(vkDestroyQueryPool); DL(vkGetQueryPoolResults); DL(vkQueueSubmit); DL(vkCreateSemaphore);
    DL(vkDestroySemaphore); DL(vkWaitSemaphores); DL(vkGetSemaphoreCounterValue); DL(vkDeviceWaitIdle);
    DL(vkGetMemoryHostPointerPropertiesEXT); DL(vkGetCalibratedTimestampsKHR); DL(vkSignalSemaphore);
    DL(vkCreateShaderModule); DL(vkDestroyShaderModule); DL(vkCreatePipelineLayout); DL(vkDestroyPipelineLayout);
    DL(vkCreateComputePipelines); DL(vkDestroyPipeline); DL(vkCmdBindPipeline); DL(vkCmdPushConstants); DL(vkCmdDispatch);
    DL(vkGetBufferDeviceAddress); DL(vkCmdFillBuffer); DL(vkCreateEvent); DL(vkDestroyEvent); DL(vkResetEvent);
    DL(vkGetEventStatus); DL(vkCmdSetEvent);
    vkGetDeviceQueue(device, 0, 0, &queue);
    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, 0};
    check(vkCreateCommandPool(device, &pool_info, NULL, &pool), "vkCreateCommandPool");
    VkSemaphoreTypeCreateInfo type_info = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo semaphore_info = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type_info};
    check(vkCreateSemaphore(device, &semaphore_info, NULL, &timeline), "vkCreateSemaphore");
    check(vkCreateSemaphore(device, &semaphore_info, NULL, &gate), "vkCreateSemaphore gate");
    create_copy_pipeline();
    Delay delay = {VK_NULL_HANDLE, VK_NULL_HANDLE, 4 * KIB, 256};
    delay.a = make_buffer(delay.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    delay.b = make_buffer(delay.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    VkDeviceMemory delay_a = bind_new(delay.a, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, NULL);
    VkDeviceMemory delay_b = bind_new(delay.b, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, NULL);
    const double short_us = time_delay(&delay);
    delay.repeats = 2048;
    const double long_us = time_delay(&delay);
    const double per_copy_us = (long_us - short_us) / (2048 - 256);
    delay.repeats = (uint32_t)(10000.0 / per_copy_us) + 1;
    printf("GPU-only delay for the DELAYED arm: %u copies of 4 KiB within VRAM, about %.2f us each, shortest of 5 submit-to-wait"
           " runs %.0f us\n",
           delay.repeats, per_copy_us, time_delay(&delay));
    printf("Each trial: the CPU writes the old pattern and clears one 4-byte flag per later read (each on its own 4 KiB"
           " page of a second imported range), submits reads 0..B-1 of the imported range and then reads B..N-1. Each"
           " read copies the whole range into its own device-local slice, with vkCmdCopyBuffer or with one compute"
           " dispatch that loads 16 bytes per invocation through a buffer device address. Before each later read the GPU"
           " copies that read's flag into a host-visible buffer, with a barrier so the read starts after that copy. The"
           " CPU polls until reads 0..B-1 are done, rewrites the range with 16-byte SSE2 stores, then sets every later"
           " read's flag, flushes the flag lines with clflush and runs mfence. A read that saw its flag started after the"
           " rewrite had finished; a read that did not see it may have started before or after. Arms differ only in how"
           " the rewrite is ordered against reads B..N-1. Timestamps give a second placement, calibrated against"
           " QueryPerformanceCounter just before the write: a read is before the write if its end is earlier than the"
           " write's start minus the calibration deviation, after it if its start is later than the write's end plus"
           " the deviation. A timestamp contradiction is a read placed before the write that holds new words or saw its"
           " flag, a WAIT read placed after it, or a GATE or SUBMIT AFTER read placed before it. Read times include the"
           " flag copy before each later read. One discarded warm-up trial per arm precedes each case, and every trial"
           " clears the output slices first. A barrier separates each read from the next, so a read that holds the old"
           " word at a position where an earlier later read of the same trial returned the new word read stale data;"
           " the regressed-read count uses neither clocks nor flags.\n");
    if (!use_flags) printf("--no-flags: the GPU skips the flag copies, so only the timestamps place the reads.\n");
    const struct { VkDeviceSize size; uint32_t slices, before; } cases[] = {
        {64 * KIB, 256, 64},
        {1 * MIB, 64, 16},
        {8 * MIB, 16, 4},
    };
    const int case_total = (only_reader >= 0 ? 1 : READER_COUNT) * (only_cached >= 0 ? 1 : 2) * (only_kind >= 0 ? 1 : 2) *
                           (int)(sizeof(cases) / sizeof(cases[0]));
    uint64_t case_number = 0;
    for (int reader = 0; reader < READER_COUNT; reader++) {
        if (only_reader >= 0 && reader != only_reader) continue;
        for (int cached = 0; cached <= 1; cached++) {
            if (only_cached >= 0 && cached != only_cached) continue;
            for (int kind = KIND_PRIVATE; kind <= KIND_SECTION; kind++) {
                if (only_kind >= 0 && kind != only_kind) continue;
                for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
                    fprintf(stderr, "[%llu/%d] %s, %s, %llu KiB, %s import\n", (unsigned long long)case_number + 1, case_total,
                            reader_names[reader], kind == KIND_PRIVATE ? "VirtualAlloc" : "section",
                            (unsigned long long)(cases[c].size / KIB), cached ? "cached" : "uncached");
                    run_case(reader, kind, cached, cases[c].size, cases[c].slices, cases[c].before, rounds, per_round,
                             seed ^ (++case_number << 40), &delay);
                }
            }
        }
    }
    fprintf(stderr, "[%d/%d] done\n", case_total, case_total);
    vkDestroyBuffer(device, delay.a, NULL);
    vkDestroyBuffer(device, delay.b, NULL);
    vkFreeMemory(device, delay_a, NULL);
    vkFreeMemory(device, delay_b, NULL);
    vkDestroyPipeline(device, copy_pipeline, NULL);
    vkDestroyPipelineLayout(device, copy_layout, NULL);
    vkDestroySemaphore(device, gate, NULL);
    vkDestroySemaphore(device, timeline, NULL);
    vkDestroyCommandPool(device, pool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    printf("\ntotal %.1f s\n", (double)(now_ticks() - start) * tick_us / 1e6);
    return 0;
}
