//! Vulkan implementation of [`GpuBackend`] via `ash` (`AGENTS.md` §4.5).
//!
//! * The Vulkan loader is opened at runtime: without it, [`VulkanBackend::new`] returns
//!   [`GpuError::Unavailable`] and mapov runs CPU-only.
//! * Devices below Vulkan 1.1 or without a compute queue are not usable (§2.4).
//! * Memory: on devices with a host-visible device-local heap (unified memory: mobile,
//!   Apple Silicon, APUs, or discrete GPUs with resizable BAR) buffers are used in place
//!   (zero-copy). Otherwise each buffer has a host-visible staging half and a
//!   device-local half, and copies are recorded around the dispatch. [`MemoryMode`]
//!   forces either path, so the staged path is testable on unified devices too.
//! * Simplicity over peak throughput for Milestone 1: each submission creates its own
//!   command and descriptor pools and destroys them on completion.

use std::ffi::{CStr, c_char};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use ash::vk;
use mapov_core::{DeviceKind, GpuCapabilities};

use crate::backend::{
    Access, DeviceInfo, GpuBackend, GpuError, HostBuffer, KernelDesc, Submission,
};

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
const PORTABILITY_ENUMERATION: &CStr = c"VK_KHR_portability_enumeration";
const PORTABILITY_SUBSET: &CStr = c"VK_KHR_portability_subset";
/// Push constants guaranteed by every Vulkan implementation.
const MAX_PUSH_CONSTANTS: u32 = 128;

/// Where buffer memory lives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryMode {
    /// Unified (zero-copy) when the device supports it, staged otherwise.
    #[default]
    Auto,
    /// Zero-copy; fails on devices without host-visible device-local memory.
    Unified,
    /// Host staging buffers plus device-local buffers, with copies around each dispatch.
    Staged,
}

/// Options for [`VulkanBackend::new`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VulkanOptions {
    /// Device index from [`list_devices`]; `None` picks the best usable device.
    pub device: Option<u32>,
    /// Memory placement.
    pub memory: MemoryMode,
    /// Enable the Khronos validation layer if installed (development only).
    pub validation: bool,
}

fn api_err(call: &'static str) -> impl Fn(vk::Result) -> GpuError {
    move |code| match code {
        vk::Result::ERROR_DEVICE_LOST => GpuError::DeviceLost,
        vk::Result::ERROR_OUT_OF_HOST_MEMORY => GpuError::OutOfMemory("host"),
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => GpuError::OutOfMemory("device"),
        code => GpuError::Api {
            call,
            code: format!("{code:?}"),
        },
    }
}

/// Serializes the loader's global (instance-level) calls. Some Windows loaders and
/// implicit layers misbehave when several threads enumerate or create instances at once
/// (observed: `VK_INCOMPLETE` from the count query of
/// `vkEnumerateInstanceExtensionProperties` while tests ran in parallel).
static LOADER_LOCK: Mutex<()> = Mutex::new(());

/// Re-runs a two-call enumeration while it reports `VK_INCOMPLETE`. `ash` retries only
/// when the second (fill) call returns it; a loader may also return it from the first
/// (count) call when the list changes concurrently.
fn retry_incomplete<T>(
    mut f: impl FnMut() -> ash::prelude::VkResult<T>,
) -> ash::prelude::VkResult<T> {
    for _ in 0..8 {
        match f() {
            Err(vk::Result::INCOMPLETE) => std::thread::yield_now(),
            other => return other,
        }
    }
    f()
}

/// The loader and an instance; destroys the instance on drop.
struct Instance {
    /// Function table only (no library handle); kept with the instance it created.
    _entry: ash::Entry,
    instance: ash::Instance,
    api_version: u32,
}

impl Instance {
    fn new(validation: bool) -> Result<Self, GpuError> {
        let gipa = crate::loader::get_instance_proc_addr().map_err(GpuError::Unavailable)?;
        // A poisoned lock only means another thread panicked mid-call; the loader itself
        // holds no state guarded by it, so continuing is sound.
        let _guard = LOADER_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: `gipa` is the loader's `vkGetInstanceProcAddr`, valid for the process
        // lifetime (the loader library is never unloaded).
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: gipa,
            })
        };
        // SAFETY: `entry` is a valid, loaded entry.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(api_err("vkEnumerateInstanceVersion"))?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < vk::API_VERSION_1_1 {
            return Err(GpuError::Unavailable(
                "the Vulkan loader only supports Vulkan 1.0; mapov needs 1.1".into(),
            ));
        }
        let api_version = if loader_version >= vk::API_VERSION_1_2 {
            vk::API_VERSION_1_2
        } else {
            vk::API_VERSION_1_1
        };

        // SAFETY: `entry` is valid; `None` asks for the loader's own extensions.
        let extensions =
            retry_incomplete(|| unsafe { entry.enumerate_instance_extension_properties(None) })
                .map_err(api_err("vkEnumerateInstanceExtensionProperties"))?;
        let has_ext = |name: &CStr| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let mut ext_names: Vec<*const c_char> = Vec::new();
        let mut flags = vk::InstanceCreateFlags::empty();
        if has_ext(PORTABILITY_ENUMERATION) {
            // MoltenVK (macOS/iOS) devices are only listed with this extension.
            ext_names.push(PORTABILITY_ENUMERATION.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let mut layer_names: Vec<*const c_char> = Vec::new();
        if validation {
            // SAFETY: `entry` is valid.
            let layers =
                retry_incomplete(|| unsafe { entry.enumerate_instance_layer_properties() })
                    .map_err(api_err("vkEnumerateInstanceLayerProperties"))?;
            if layers
                .iter()
                .any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == VALIDATION_LAYER))
            {
                layer_names.push(VALIDATION_LAYER.as_ptr());
            }
        }

        let app = vk::ApplicationInfo::default()
            .application_name(c"mapov")
            .engine_name(c"mapov")
            .api_version(api_version);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&ext_names)
            .enabled_layer_names(&layer_names)
            .flags(flags);
        // SAFETY: `info` and everything it points to (names are 'static C strings, `app`
        // and the vectors are alive) are valid for the duration of the call.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(|e| match e {
            // A loader without any installed driver (common on CI machines and after
            // uninstalling GPU drivers): no GPU, so mapov runs CPU-only (§2.4).
            vk::Result::ERROR_INCOMPATIBLE_DRIVER | vk::Result::ERROR_INITIALIZATION_FAILED => {
                GpuError::Unavailable(format!("no Vulkan driver installed ({e:?})"))
            }
            e => api_err("vkCreateInstance")(e),
        })?;
        Ok(Self {
            _entry: entry,
            instance,
            api_version,
        })
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        let _guard = LOADER_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: every child object (devices) is destroyed before the `Instance`, which
        // `Context` guarantees by field drop order; nothing else uses the instance.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// A physical device and what mapov needs to know about it.
struct Probe {
    physical: vk::PhysicalDevice,
    info: DeviceInfo,
    vk_type: vk::PhysicalDeviceType,
    queue_family: u32,
    /// Vulkan 1.2 feature structs may be used (instance and device both >= 1.2).
    use_vk12: bool,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    portability_subset: bool,
}

fn device_kind(t: vk::PhysicalDeviceType) -> DeviceKind {
    match t {
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::IntegratedGpu,
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::DiscreteGpu,
        _ => DeviceKind::OtherGpu,
    }
}

/// Whether some memory type is host-visible and device-local on the largest
/// device-local heap, i.e. the GPU's main memory is directly writable by the CPU.
fn has_unified_memory(mem: &vk::PhysicalDeviceMemoryProperties) -> bool {
    let heaps = &mem.memory_heaps[..mem.memory_heap_count as usize];
    let largest_local = heaps
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let both = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    mem.memory_types_as_slice().iter().any(|t| {
        t.property_flags.contains(both)
            && heaps
                .get(t.heap_index as usize)
                .is_some_and(|h| h.size >= largest_local)
    })
}

/// Queries one physical device; `Err` explains why it is unusable.
fn probe(inst: &Instance, physical: vk::PhysicalDevice, index: u32) -> Result<Probe, String> {
    let i = &inst.instance;
    // SAFETY: `physical` was returned by `vkEnumeratePhysicalDevices` on this instance.
    let props = unsafe { i.get_physical_device_properties(physical) };
    let name = props
        .device_name_as_c_str()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "<unnamed>".into());
    if props.api_version < vk::API_VERSION_1_1 {
        return Err(format!("{name}: Vulkan 1.0 only (mapov needs 1.1)"));
    }
    // SAFETY: as above.
    let families = unsafe { i.get_physical_device_queue_family_properties(physical) };
    let queue_family = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && f.queue_count > 0)
        .ok_or_else(|| format!("{name}: no compute queue"))? as u32;
    let use_vk12 =
        props.api_version >= vk::API_VERSION_1_2 && inst.api_version >= vk::API_VERSION_1_2;

    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    // SAFETY: instance and device are Vulkan >= 1.1, so the core 1.1 query is available;
    // the chain contains only core 1.1 structures.
    unsafe { i.get_physical_device_properties2(physical, &mut props2) };

    let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut s16);
    if use_vk12 {
        feats2 = feats2.push_next(&mut v12);
    }
    // SAFETY: as above; the 1.2 structure is chained only when both versions are >= 1.2.
    unsafe { i.get_physical_device_features2(physical, &mut feats2) };
    let base = feats2.features;

    // SAFETY: as above.
    let memory = unsafe { i.get_physical_device_memory_properties(physical) };
    // SAFETY: as above.
    let dev_exts =
        retry_incomplete(|| unsafe { i.enumerate_device_extension_properties(physical) })
            .map_err(|e| format!("{name}: cannot list extensions: {e:?}"))?;
    let portability_subset = dev_exts.iter().any(|e| {
        e.extension_name_as_c_str()
            .is_ok_and(|n| n == PORTABILITY_SUBSET)
    });

    let compute_subgroups = subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    let limits = props.limits;
    let caps = GpuCapabilities {
        name,
        unified_memory: has_unified_memory(&memory),
        subgroup_size: (compute_subgroups && subgroup.subgroup_size > 0)
            .then_some(subgroup.subgroup_size),
        subgroup_arithmetic: compute_subgroups
            && subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC),
        shader_int16: base.shader_int16 == vk::TRUE,
        storage_16bit: s16.storage_buffer16_bit_access == vk::TRUE,
        shader_int8: use_vk12 && v12.shader_int8 == vk::TRUE,
        storage_8bit: use_vk12 && v12.storage_buffer8_bit_access == vk::TRUE,
        max_workgroup_invocations: limits.max_compute_work_group_invocations,
        max_shared_memory: limits.max_compute_shared_memory_size,
        max_storage_buffer_range: u64::from(limits.max_storage_buffer_range),
    };
    Ok(Probe {
        physical,
        info: DeviceInfo {
            index,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            api_version: props.api_version,
            kind: device_kind(props.device_type),
            caps,
        },
        vk_type: props.device_type,
        queue_family,
        use_vk12,
        memory,
        limits,
        portability_subset,
    })
}

fn probe_all(inst: &Instance) -> Result<Vec<Result<Probe, String>>, GpuError> {
    // SAFETY: the instance is valid.
    let physicals = retry_incomplete(|| unsafe { inst.instance.enumerate_physical_devices() })
        .map_err(api_err("vkEnumeratePhysicalDevices"))?;
    Ok(physicals
        .into_iter()
        .enumerate()
        .map(|(n, p)| probe(inst, p, n as u32))
        .collect())
}

/// Every Vulkan device: usable ones with their info, unusable ones with the reason.
pub fn list_devices() -> Result<Vec<Result<DeviceInfo, String>>, GpuError> {
    let inst = Instance::new(false)?;
    Ok(probe_all(&inst)?
        .into_iter()
        .map(|p| p.map(|p| p.info))
        .collect())
}

/// Device-level state shared by the backend, its buffers, kernels and submissions.
/// Field order matters: the device is destroyed (in `Drop`) before `instance` drops.
struct Context {
    device: ash::Device,
    queue: Mutex<vk::Queue>,
    queue_family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    /// Destroyed after the device (fields drop after `Drop::drop`).
    _instance: Instance,
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: `Context` is dropped only when the last `Arc` holder (buffers, kernels,
        // submissions, backend) is gone, so no child object of the device remains. Idle
        // first in case the driver still tracks completed work; errors are moot here.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
        }
        // `_instance` is dropped after this, destroying the Vulkan instance last.
    }
}

impl Context {
    /// Lowest-index memory type allowed by `type_bits` with `required` flags, preferring
    /// one that also has `preferred`.
    fn memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<(u32, vk::MemoryPropertyFlags)> {
        let types = self.memory.memory_types_as_slice();
        let find = |flags: vk::MemoryPropertyFlags| {
            types.iter().enumerate().find_map(|(n, t)| {
                (type_bits & (1 << n) != 0 && t.property_flags.contains(flags))
                    .then_some((n as u32, t.property_flags))
            })
        };
        find(required | preferred).or_else(|| find(required))
    }
}

/// One `VkBuffer` with its own memory, optionally persistently mapped.
struct RawBuffer {
    ctx: Arc<Context>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Mapped pointer to `size` bytes, for host-visible buffers.
    mapped: Option<NonNull<u8>>,
    coherent: bool,
    size: u64,
}

// SAFETY: the mapped pointer is owned exclusively by this value (no other alias is ever
// created outside `&self`/`&mut self` borrows), and Vulkan handles may be used from any
// thread as long as access is externally synchronized, which unique ownership provides.
unsafe impl Send for RawBuffer {}

impl RawBuffer {
    fn new(
        ctx: &Arc<Context>,
        size: u64,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<Self, GpuError> {
        let d = &ctx.device;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let buffer = unsafe { d.create_buffer(&info, None) }.map_err(api_err("vkCreateBuffer"))?;
        // From here on, `raw` owns the buffer and frees whatever was created on error.
        let mut raw = RawBuffer {
            ctx: Arc::clone(ctx),
            buffer,
            memory: vk::DeviceMemory::null(),
            mapped: None,
            coherent: false,
            size,
        };
        // SAFETY: `buffer` is a valid buffer of this device.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let (type_index, flags) = ctx
            .memory_type(req.memory_type_bits, required, preferred)
            .ok_or_else(|| GpuError::Unsupported(format!("no memory type with {required:?}")))?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(type_index);
        // SAFETY: valid device and allocate info.
        raw.memory =
            unsafe { d.allocate_memory(&alloc, None) }.map_err(api_err("vkAllocateMemory"))?;
        // SAFETY: buffer and memory belong to this device; the memory is large enough
        // (`req.size`) and of an allowed type; neither is bound yet.
        unsafe { d.bind_buffer_memory(buffer, raw.memory, 0) }
            .map_err(api_err("vkBindBufferMemory"))?;
        raw.coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            // SAFETY: host-visible memory, not mapped yet, whole range.
            let ptr =
                unsafe { d.map_memory(raw.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                    .map_err(api_err("vkMapMemory"))?;
            let ptr = NonNull::new(ptr.cast::<u8>()).ok_or(GpuError::Api {
                call: "vkMapMemory",
                code: "null pointer".into(),
            })?;
            // SAFETY: the mapping covers at least `size` bytes (`req.size >= size`); no
            // reference to it exists yet. Zeroing makes the bytes initialized before any
            // slice is formed, and makes new buffers deterministic.
            unsafe { ptr.as_ptr().write_bytes(0, size as usize) };
            raw.mapped = Some(ptr);
            raw.flush()?;
        }
        Ok(raw)
    }

    fn flush(&self) -> Result<(), GpuError> {
        if self.mapped.is_some() && !self.coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            // SAFETY: the memory is mapped; WHOLE_SIZE from offset 0 is always valid.
            unsafe { self.ctx.device.flush_mapped_memory_ranges(&[range]) }
                .map_err(api_err("vkFlushMappedMemoryRanges"))?;
        }
        Ok(())
    }

    fn invalidate(&self) -> Result<(), GpuError> {
        if self.mapped.is_some() && !self.coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            // SAFETY: as in `flush`.
            unsafe { self.ctx.device.invalidate_mapped_memory_ranges(&[range]) }
                .map_err(api_err("vkInvalidateMappedMemoryRanges"))?;
        }
        Ok(())
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        // SAFETY: a `RawBuffer` is dropped only while host-owned: submissions own their
        // buffers until the fence has signalled (or block in their own `Drop`). Freeing
        // the memory also unmaps it. Destroying null handles is a no-op.
        unsafe {
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

/// A host-owned Vulkan buffer: mapped host memory plus, in staged mode, a device-local
/// twin.
pub struct VulkanBuffer {
    host: RawBuffer,
    device: Option<RawBuffer>,
    len: usize,
}

impl VulkanBuffer {
    fn bound(&self) -> &RawBuffer {
        self.device.as_ref().unwrap_or(&self.host)
    }

    /// Whether the buffer uses a separate device-local copy (staged mode).
    pub fn is_staged(&self) -> bool {
        self.device.is_some()
    }
}

impl HostBuffer for VulkanBuffer {
    fn len(&self) -> usize {
        self.len
    }

    fn bytes(&self) -> &[u8] {
        match self.host.mapped {
            // SAFETY: the mapping is valid for `host.size >= len` initialized bytes for as
            // long as `self` lives; the buffer is host-owned (the typestate makes in-flight
            // buffers unreachable), so the GPU does not write it during this borrow.
            Some(p) => unsafe { std::slice::from_raw_parts(p.as_ptr(), self.len) },
            None => &[],
        }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        match self.host.mapped {
            // SAFETY: as in `bytes`; `&mut self` makes this the only reference.
            Some(p) => unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), self.len) },
            None => &mut [],
        }
    }
}

struct KernelInner {
    ctx: Arc<Context>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: Vec<Access>,
    push_constant_bytes: u32,
}

impl Drop for KernelInner {
    fn drop(&mut self) {
        // SAFETY: submissions hold an `Arc` to the kernel until their fence signalled, so
        // no pending command buffer uses these objects. Null handles are ignored.
        unsafe {
            let d = &self.ctx.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}

/// A compiled compute pipeline.
pub struct VulkanKernel(Arc<KernelInner>);

/// A submitted dispatch that owns its buffers until it completes.
pub struct VulkanSubmission {
    ctx: Arc<Context>,
    _kernel: Arc<KernelInner>,
    fence: vk::Fence,
    command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    buffers: Vec<VulkanBuffer>,
    /// The fence will be signalled (work reached the queue).
    submitted: bool,
    /// The fence has been observed signalled.
    finished: bool,
}

impl Drop for VulkanSubmission {
    fn drop(&mut self) {
        let d = &self.ctx.device;
        if self.submitted && !self.finished {
            // SAFETY: valid fence. Blocking here keeps the buffers alive until the GPU is
            // done with them (§4.3); after a device loss this returns immediately.
            let _ = unsafe { d.wait_for_fences(&[self.fence], true, u64::MAX) };
        }
        // SAFETY: the work using these objects has completed (or was never submitted, or
        // the device is lost, in which case destruction is still allowed). Null handles
        // are ignored. Command buffers and descriptor sets are freed with their pools.
        unsafe {
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.command_pool, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

impl Submission for VulkanSubmission {
    type Buffer = VulkanBuffer;

    fn is_done(&self) -> Result<bool, GpuError> {
        // SAFETY: valid fence.
        unsafe { self.ctx.device.get_fence_status(self.fence) }.map_err(api_err("vkGetFenceStatus"))
    }

    fn wait(mut self) -> Result<Vec<VulkanBuffer>, GpuError> {
        // SAFETY: valid fence that was submitted (a submission is only returned after a
        // successful vkQueueSubmit).
        unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)
        }
        .map_err(api_err("vkWaitForFences"))?;
        self.finished = true;
        for b in &self.buffers {
            b.host.invalidate()?;
        }
        Ok(std::mem::take(&mut self.buffers))
    }
}

/// A Vulkan device ready to run mapov kernels.
pub struct VulkanBackend {
    ctx: Arc<Context>,
    info: DeviceInfo,
    staged: bool,
}

impl std::fmt::Debug for VulkanBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanBackend")
            .field("info", &self.info)
            .field("staged", &self.staged)
            .finish_non_exhaustive()
    }
}

impl VulkanBackend {
    /// Opens a device. Auto selection prefers discrete over integrated over virtual GPUs
    /// and never picks a software (CPU-type) Vulkan device, which would be slower than
    /// mapov's own CPU path; ties go to the lowest index.
    pub fn new(options: VulkanOptions) -> Result<Self, GpuError> {
        let inst = Instance::new(options.validation)?;
        let probes = probe_all(&inst)?;
        let rank = |t: vk::PhysicalDeviceType| match t {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        };
        let probe = match options.device {
            Some(n) => match probes.into_iter().nth(n as usize) {
                Some(Ok(p)) => p,
                Some(Err(why)) => return Err(GpuError::NoDevice(why)),
                None => return Err(GpuError::NoDevice(format!("no device with index {n}"))),
            },
            None => {
                let mut reasons = Vec::new();
                let mut best: Option<Probe> = None;
                for p in probes {
                    match p {
                        Ok(p) if p.vk_type == vk::PhysicalDeviceType::CPU => {
                            reasons.push(format!("{}: software renderer", p.info.caps.name));
                        }
                        Ok(p) => {
                            if best
                                .as_ref()
                                .is_none_or(|b| rank(p.vk_type) > rank(b.vk_type))
                            {
                                best = Some(p);
                            }
                        }
                        Err(why) => reasons.push(why),
                    }
                }
                best.ok_or_else(|| {
                    GpuError::NoDevice(if reasons.is_empty() {
                        "no Vulkan devices".into()
                    } else {
                        reasons.join("; ")
                    })
                })?
            }
        };
        let staged = match options.memory {
            MemoryMode::Auto => !probe.info.caps.unified_memory,
            MemoryMode::Staged => true,
            MemoryMode::Unified if probe.info.caps.unified_memory => false,
            MemoryMode::Unified => {
                return Err(GpuError::Unsupported(format!(
                    "{} has no host-visible device-local memory",
                    probe.info.caps.name
                )));
            }
        };

        let caps = &probe.info.caps;
        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(probe.queue_family)
            .queue_priorities(&priorities)];
        // Enable every optional feature the device has, so any strategy whose
        // requirements pass the capability check can run.
        let base = vk::PhysicalDeviceFeatures::default().shader_int16(caps.shader_int16);
        let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(caps.storage_16bit);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_int8(caps.shader_int8)
            .storage_buffer8_bit_access(caps.storage_8bit);
        let mut feats2 = vk::PhysicalDeviceFeatures2::default()
            .features(base)
            .push_next(&mut s16);
        if probe.use_vk12 {
            feats2 = feats2.push_next(&mut v12);
        }
        let mut dev_exts: Vec<*const c_char> = Vec::new();
        if probe.portability_subset {
            dev_exts.push(PORTABILITY_SUBSET.as_ptr());
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut feats2);
        // SAFETY: valid physical device; `info` and its chain are alive for the call and
        // enable only features and extensions the device reported.
        let device = unsafe { inst.instance.create_device(probe.physical, &info, None) }
            .map_err(api_err("vkCreateDevice"))?;
        // SAFETY: the family was requested with one queue in `info`.
        let queue = unsafe { device.get_device_queue(probe.queue_family, 0) };
        let ctx = Arc::new(Context {
            device,
            queue: Mutex::new(queue),
            queue_family: probe.queue_family,
            memory: probe.memory,
            limits: probe.limits,
            _instance: inst,
        });
        Ok(Self {
            ctx,
            info: probe.info,
            staged,
        })
    }

    /// Whether buffers are staged (copied) rather than shared in place.
    pub fn is_staged(&self) -> bool {
        self.staged
    }

    /// The device's largest workgroup count in x.
    pub fn max_groups(&self) -> u32 {
        self.ctx.limits.max_compute_work_group_count[0]
    }
}

impl GpuBackend for VulkanBackend {
    type Buffer = VulkanBuffer;
    type Kernel = VulkanKernel;
    type Submission = VulkanSubmission;

    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn alloc(&self, bytes: usize) -> Result<VulkanBuffer, GpuError> {
        if bytes as u64 > u64::from(self.ctx.limits.max_storage_buffer_range) {
            return Err(GpuError::Unsupported(format!(
                "buffer of {bytes} bytes exceeds maxStorageBufferRange {}",
                self.ctx.limits.max_storage_buffer_range
            )));
        }
        // Vulkan forbids zero-sized buffers; keep a small multiple of 4.
        let size = (bytes.max(16) as u64).next_multiple_of(4);
        type F = vk::MemoryPropertyFlags;
        let (host, device) = if self.staged {
            let host = RawBuffer::new(
                &self.ctx,
                size,
                F::HOST_VISIBLE,
                F::HOST_COHERENT | F::HOST_CACHED,
            )?;
            let device = RawBuffer::new(&self.ctx, size, F::DEVICE_LOCAL, F::empty())?;
            (host, Some(device))
        } else {
            let host = RawBuffer::new(
                &self.ctx,
                size,
                F::DEVICE_LOCAL | F::HOST_VISIBLE,
                F::HOST_COHERENT,
            )?;
            (host, None)
        };
        Ok(VulkanBuffer {
            host,
            device,
            len: bytes,
        })
    }

    fn kernel(&self, desc: &KernelDesc<'_>) -> Result<VulkanKernel, GpuError> {
        if desc.push_constant_bytes > MAX_PUSH_CONSTANTS || desc.push_constant_bytes % 4 != 0 {
            return Err(GpuError::Unsupported(format!(
                "push constant block of {} bytes",
                desc.push_constant_bytes
            )));
        }
        let d = &self.ctx.device;
        let words = desc.shader.words()?;
        let mut k = KernelInner {
            ctx: Arc::clone(&self.ctx),
            module: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            bindings: desc.bindings.to_vec(),
            push_constant_bytes: desc.push_constant_bytes,
        };
        // SAFETY: (this and all calls below) valid device; create infos and the data they point
        // to live until the call returns. `k` destroys whatever was created on error.
        k.module = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(api_err("vkCreateShaderModule"))?;
        let bindings: Vec<_> = (0..desc.bindings.len() as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: see above.
        k.set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(api_err("vkCreateDescriptorSetLayout"))?;
        let set_layouts = [k.set_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: desc.push_constant_bytes,
        }];
        let push: &[vk::PushConstantRange] = if desc.push_constant_bytes > 0 {
            &push
        } else {
            &[]
        };
        // SAFETY: see above.
        k.layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(push),
                None,
            )
        }
        .map_err(api_err("vkCreatePipelineLayout"))?;
        let entries: Vec<_> = (0..desc.spec_constants.len() as u32)
            .map(|n| vk::SpecializationMapEntry {
                constant_id: n,
                offset: 4 * n,
                size: 4,
            })
            .collect();
        let data: Vec<u8> = desc
            .spec_constants
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(k.module)
            .name(c"main")
            .specialization_info(&spec);
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(k.layout)];
        // SAFETY: see above.
        let pipelines =
            unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
                .map_err(|(_, e)| api_err("vkCreateComputePipelines")(e))?;
        k.pipeline = pipelines.first().copied().ok_or(GpuError::Api {
            call: "vkCreateComputePipelines",
            code: "no pipeline returned".into(),
        })?;
        Ok(VulkanKernel(Arc::new(k)))
    }

    fn submit(
        &self,
        kernel: &VulkanKernel,
        buffers: Vec<VulkanBuffer>,
        push_constants: &[u8],
        groups: u32,
    ) -> Result<VulkanSubmission, GpuError> {
        let k = &kernel.0;
        if buffers.len() != k.bindings.len() {
            return Err(GpuError::Unsupported(format!(
                "kernel has {} bindings, {} buffers given",
                k.bindings.len(),
                buffers.len()
            )));
        }
        if push_constants.len() != k.push_constant_bytes as usize {
            return Err(GpuError::Unsupported(format!(
                "kernel takes {} push-constant bytes, {} given",
                k.push_constant_bytes,
                push_constants.len()
            )));
        }
        if groups == 0 || groups > self.max_groups() {
            return Err(GpuError::Unsupported(format!(
                "{groups} workgroups (device maximum {})",
                self.max_groups()
            )));
        }
        for b in &buffers {
            b.host.flush()?;
        }
        let d = &self.ctx.device;
        // `sub` owns every object from here on and cleans up on early return.
        let mut sub = VulkanSubmission {
            ctx: Arc::clone(&self.ctx),
            _kernel: Arc::clone(k),
            fence: vk::Fence::null(),
            command_pool: vk::CommandPool::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            buffers,
            submitted: false,
            finished: false,
        };
        // SAFETY: (this and all calls below) valid device and objects created from it; info
        // structures and the slices they reference outlive each call; the command buffer
        // is recorded by this thread only and submitted once.
        sub.command_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(self.ctx.queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .map_err(api_err("vkCreateCommandPool"))?;
        let n = sub.buffers.len() as u32;
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: n.max(1),
        }];
        // SAFETY: see above.
        sub.descriptor_pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(api_err("vkCreateDescriptorPool"))?;
        let set_layouts = [k.set_layout];
        // SAFETY: see above.
        let set = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(sub.descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(api_err("vkAllocateDescriptorSets"))?[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = sub
            .buffers
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo {
                    buffer: b.bound().buffer,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(b, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: see above; descriptors reference live buffers owned by `sub`.
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        // SAFETY: see above.
        let cb = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(sub.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(api_err("vkAllocateCommandBuffers"))?[0];
        let barrier = |src: vk::AccessFlags, dst: vk::AccessFlags| {
            [vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)]
        };
        type S = vk::PipelineStageFlags;
        type A = vk::AccessFlags;
        let reads = |a: Access| matches!(a, Access::Read | Access::ReadWrite);
        let writes_back = |a: Access| matches!(a, Access::Write | Access::ReadWrite);
        // SAFETY: recording into a fresh primary command buffer; every referenced buffer,
        // pipeline, layout and set is alive and owned by `sub` or the kernel `Arc`.
        unsafe {
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(api_err("vkBeginCommandBuffer"))?;
            // Submission order alone orders nothing in Vulkan: make every earlier
            // submission's device writes (to scratch, or to a buffer about to be
            // re-uploaded) visible to, and finished before, this one's copies and shader.
            d.cmd_pipeline_barrier(
                cb,
                S::COMPUTE_SHADER | S::TRANSFER,
                S::TRANSFER | S::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier(
                    A::SHADER_WRITE | A::TRANSFER_WRITE,
                    A::TRANSFER_READ | A::TRANSFER_WRITE | A::SHADER_READ | A::SHADER_WRITE,
                ),
                &[],
                &[],
            );
            let mut uploaded = false;
            for (b, &a) in sub.buffers.iter().zip(&k.bindings) {
                if let (Some(dev), true) = (&b.device, reads(a)) {
                    let region = [vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: b.host.size,
                    }];
                    d.cmd_copy_buffer(cb, b.host.buffer, dev.buffer, &region);
                    uploaded = true;
                }
            }
            if uploaded {
                d.cmd_pipeline_barrier(
                    cb,
                    S::TRANSFER,
                    S::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier(A::TRANSFER_WRITE, A::SHADER_READ | A::SHADER_WRITE),
                    &[],
                    &[],
                );
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                k.layout,
                0,
                &[set],
                &[],
            );
            if !push_constants.is_empty() {
                d.cmd_push_constants(
                    cb,
                    k.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            d.cmd_dispatch(cb, groups, 1, 1);
            let staged_out = sub
                .buffers
                .iter()
                .zip(&k.bindings)
                .any(|(b, &a)| b.device.is_some() && writes_back(a));
            if staged_out {
                d.cmd_pipeline_barrier(
                    cb,
                    S::COMPUTE_SHADER,
                    S::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier(A::SHADER_WRITE, A::TRANSFER_READ),
                    &[],
                    &[],
                );
                for (b, &a) in sub.buffers.iter().zip(&k.bindings) {
                    if let (Some(dev), true) = (&b.device, writes_back(a)) {
                        let region = [vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: b.host.size,
                        }];
                        d.cmd_copy_buffer(cb, dev.buffer, b.host.buffer, &region);
                    }
                }
            }
            // Make all device writes visible to the host once the fence signals.
            d.cmd_pipeline_barrier(
                cb,
                S::COMPUTE_SHADER | S::TRANSFER,
                S::HOST,
                vk::DependencyFlags::empty(),
                &barrier(A::SHADER_WRITE | A::TRANSFER_WRITE, A::HOST_READ),
                &[],
                &[],
            );
            d.end_command_buffer(cb)
                .map_err(api_err("vkEndCommandBuffer"))?;
        }
        // SAFETY: see above.
        sub.fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(api_err("vkCreateFence"))?;
        let cbs = [cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        let queue = self
            .ctx
            .queue
            .lock()
            .map_err(|_| GpuError::Unsupported("queue lock poisoned".into()))?;
        // SAFETY: the queue is externally synchronized by the mutex; the command buffer
        // is fully recorded; the fence is unsignalled and unused. Submission also makes
        // prior host writes (flushed above) visible to the device.
        unsafe { d.queue_submit(*queue, &submit, sub.fence) }.map_err(api_err("vkQueueSubmit"))?;
        sub.submitted = true;
        Ok(sub)
    }
}
