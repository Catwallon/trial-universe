//! Vulkan 1.3 renderer: dynamic rendering + synchronization2, reversed-Z infinite
//! depth (D32F), one multi-draw-indirect call for the whole planet per frame.

use crate::city::{InstGpu, MAX_INSTANCES};
use crate::lod::{FRAMES_IN_FLIGHT, TileGpu};
use crate::mesh::{self, TILE_VERTS, Vertex};
use crate::structure::{LODS, MeshRange, Meshes, SVertex};
use ash::{Device, Entry, Instance, khr, vk};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

pub const MAX_DRAWS: usize = 8192;
pub const ARENA_SLOTS: u32 = 8192; // × 24 KB ≈ 196 MB of vertex memory, split between the planets
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// Indirect buffer layout, in units of MAX_DRAWS commands: all tiles, then water.
const INDIRECT_WATER: usize = 1;
const INDIRECT_LISTS: usize = 2;
const FIF: usize = FRAMES_IN_FLIGHT as usize;
/// Aerial-perspective volume size (screen directions × distance slices, shaders/ap.glsl).
const AP_W: u32 = 192;
const AP_H: u32 = 108;
const AP_D: u32 = 128;
/// Sky-view table size: azimuth × zenith angle (shaders/sky_view.glsl).
const SKY_W: u32 = 384;
const SKY_H: u32 = 192;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Push {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub target: [f32; 4],
    pub params: [f32; 4],
    pub cam_pos: [f32; 4], // xyz camera (planet frame, f32 is enough for colouring), w radius
}

/// Per-frame uniforms (shaders/frame.glsl).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FrameUbo {
    /// x: aerosol extinction at sea level (1/m), y: its scale height (m).
    pub haze: [f32; 4],
    /// Debug lines (`hud::pack`); x: longest line, y: lines.
    pub text: [u32; crate::hud::CHARS * crate::hud::LINES / 4],
    pub text_len: [u32; 4],
}

/// Push constants of the aerial-perspective pass (see shaders/ap.comp).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApPush {
    pub right: [f32; 4],   // xyz camera right, w tan(half fov x)
    pub up: [f32; 4],      // xyz camera up, w tan(half fov y)
    pub fwd: [f32; 4],     // xyz camera forward, w near plane
    pub cam_pos: [f32; 4], // xyz planet frame, w time (s)
    pub sun: [f32; 4],     // xyz sun direction
    pub params: [f32; 4],  // xy viewport, z planet radius, w sea level offset
    pub haze: [f32; 4],    // x aerosol extinction at sea level (1/m), y its scale height (m)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Sky,
    /// Depth prepass of the terrain / the water: depth only (no colour writes).
    Prepass,
    WaterPrepass,
    /// Shading pass of the terrain / the water after the prepass: depth EQUAL, no
    /// depth writes.
    Shade,
    Water,
    /// Depth test and write, shaded at once (no prepass).
    Opaque,
    /// Debug: triangle edges (polygon mode LINE) over what is drawn, no depth writes.
    Wire,
    /// Debug text over everything: no depth test.
    Hud,
}

/// Draw counts per pipeline for one frame.
#[derive(Clone, Copy)]
pub struct Draws {
    pub coarse: u32,
    pub voxel: u32,
    pub water: u32,
    /// Structure instances per level of detail: (first, count).
    pub structs: [(u32, u32); LODS],
}

pub struct Buffer {
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    pub ptr: *mut u8,
}

struct Frame {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    fence: vk::Fence,
    tiles: Buffer,
    indirect: Buffer,
    frame_ubo: Buffer,
    /// Structure instances (vertex binding 1, per instance).
    instances: Buffer,
    desc: vk::DescriptorSet,
    /// GPU timestamps around each pass (profiling).
    queries: vk::QueryPool,
    queried: bool,
}

/// Timestamps per frame: start, after the aerial-perspective volume, the prepass, the
/// terrain, the water + sky.
pub const TIMESTAMPS: u32 = 5;
pub const PASS_NAMES: [&str; 4] = ["ap", "structures+prepass", "terrain", "water+sky"];

struct Swapchain {
    handle: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    render_done: Vec<vk::Semaphore>,
    format: vk::Format,
    extent: vk::Extent2D,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
}

pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    surface_fn: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pdev: vk::PhysicalDevice,
    device: Device,
    queue: vk::Queue,
    swapchain_fn: khr::swapchain::Device,
    sc: Swapchain,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    dsl: vk::DescriptorSetLayout,
    dpool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pipeline_water: vk::Pipeline,
    pipeline_sky: vk::Pipeline,
    /// Depth prepass of the terrain and of the water.
    pre_terrain: vk::Pipeline,
    pre_water: vk::Pipeline,
    /// Voxel structures: depth test + write and shading in one pass.
    pipeline_struct: vk::Pipeline,
    /// Debug: edges of the structures' triangles (null if the GPU lacks fillModeNonSolid).
    pipeline_struct_wire: vk::Pipeline,
    /// Debug text, top left (`FrameUbo::text`).
    pipeline_hud: vk::Pipeline,
    pub hud: bool,
    /// Debug: 0 = off, 1 = edges over the shaded structures, 2 = edges only (G cycles).
    pub struct_wire: u8,
    /// Meshes of every structure level (`set_structures`).
    struct_vb: Option<Buffer>,
    struct_ib: Option<Buffer>,
    /// Voxel materials of every structure level (binding 24, `structure::pack_materials`).
    struct_mats: Option<Buffer>,
    struct_lods: [MeshRange; LODS],
    frames: Vec<Frame>,
    index_buf: Buffer,
    pub arena: Buffer,
    mdi: bool,
    frame_idx: usize,
    pub needs_resize: bool,
    /// No vsync (benchmarks): IMMEDIATE / MAILBOX presentation when available.
    uncapped: bool,
    pub gpu_name: String,
    /// ns per timestamp tick.
    ts_period: f64,
    /// Accumulated GPU ms per pass and frame count.
    pub gpu_ms: [f64; 4],
    pub gpu_frames: u32,
    /// Last frame's total GPU ms.
    pub gpu_last_ms: f64,
    capture_buf: Option<(Buffer, u64)>,
    /// Aerial-perspective volume (shaders/ap.comp): in-scattering, transmittance.
    ap_img: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    ap_sampler: vk::Sampler,
    ap_dsl: vk::DescriptorSetLayout,
    ap_dpool: vk::DescriptorPool,
    ap_desc: vk::DescriptorSet,
    ap_layout: vk::PipelineLayout,
    pipeline_ap: vk::Pipeline,
    /// Sky-view table (shaders/sky_view.comp): stored as `ap_img[2]`, wraps in azimuth.
    pipeline_sky_view: vk::Pipeline,
    sky_sampler: vk::Sampler,
}

fn find_mem(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
}

impl Gpu {
    pub fn new(window: &Window) -> Self {
        unsafe {
            let entry = Entry::load().expect("Vulkan loader not found");
            let display = window.display_handle().unwrap().as_raw();
            let whandle = window.window_handle().unwrap().as_raw();
            let exts = ash_window::enumerate_required_extensions(display).unwrap();
            let app = vk::ApplicationInfo::default()
                .application_name(c"trial-universe")
                .engine_name(c"voxel-planet")
                .api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(exts), None)
                .expect("vkCreateInstance");
            let surface = ash_window::create_surface(&entry, &instance, display, whandle, None).unwrap();
            let surface_fn = khr::surface::Instance::new(&entry, &instance);

            // Physical device: Vulkan 1.3, graphics+present queue; prefer discrete.
            let mut best = None;
            for pdev in instance.enumerate_physical_devices().unwrap() {
                let props = instance.get_physical_device_properties(pdev);
                if props.api_version < vk::API_VERSION_1_3 {
                    continue;
                }
                let qf = instance.get_physical_device_queue_family_properties(pdev);
                let Some(qfi) = (0..qf.len() as u32).find(|&i| {
                    qf[i as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && surface_fn.get_physical_device_surface_support(pdev, i, surface).unwrap_or(false)
                }) else {
                    continue;
                };
                let score = if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU { 2 } else { 1 };
                if best.as_ref().is_none_or(|&(s, _, _)| score > s) {
                    best = Some((score, pdev, qfi));
                }
            }
            let (_, pdev, qfi) = best.expect("no Vulkan 1.3 GPU with presentation support");
            let props = instance.get_physical_device_properties(pdev);
            let gpu_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let feats = instance.get_physical_device_features(pdev);
            let mdi = feats.multi_draw_indirect == vk::TRUE;
            let wire = feats.fill_mode_non_solid == vk::TRUE;

            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
            let base = vk::PhysicalDeviceFeatures::default().multi_draw_indirect(mdi).fill_mode_non_solid(wire);
            let mut f2 = vk::PhysicalDeviceFeatures2::default().features(base).push_next(&mut f13);
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&prio)];
            let dexts = [khr::swapchain::NAME.as_ptr()];
            let device = instance
                .create_device(
                    pdev,
                    &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&dexts).push_next(&mut f2),
                    None,
                )
                .expect("vkCreateDevice");
            let queue = device.get_device_queue(qfi, 0);
            let swapchain_fn = khr::swapchain::Device::new(&instance, &device);
            let mem_props = instance.get_physical_device_memory_properties(pdev);

            // Descriptors / pipeline layout.
            // 0: per-draw tile records; 12: frame uniforms;
            let tex = |b: u32| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            };
            let binding = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(12)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
                // 18-19: aerial-perspective volume (in-scattering, transmittance), 20: sky-view table.
                tex(18),
                tex(19),
                tex(20),
                // 24: voxel materials of the structures.
                vk::DescriptorSetLayoutBinding::default()
                    .binding(24)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let dsl = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None)
                .unwrap();
            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 * FIF as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 3 * FIF as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: FIF as u32 },
            ];
            let dpool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(FIF as u32).pool_sizes(&pool_sizes),
                    None,
                )
                .unwrap();
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::ALL_GRAPHICS,
                offset: 0,
                size: std::mem::size_of::<Push>() as u32,
            }];
            let dsls = [dsl];
            let layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();

            let mut gpu = Gpu {
                _entry: entry,
                instance,
                surface_fn,
                surface,
                pdev,
                device,
                queue,
                swapchain_fn,
                sc: Swapchain {
                    handle: vk::SwapchainKHR::null(),
                    images: vec![],
                    views: vec![],
                    render_done: vec![],
                    format: vk::Format::UNDEFINED,
                    extent: vk::Extent2D::default(),
                    depth_image: vk::Image::null(),
                    depth_mem: vk::DeviceMemory::null(),
                    depth_view: vk::ImageView::null(),
                },
                mem_props,
                dsl,
                dpool,
                layout,
                pipeline: vk::Pipeline::null(),
                pipeline_water: vk::Pipeline::null(),
                pipeline_sky: vk::Pipeline::null(),
                pre_terrain: vk::Pipeline::null(),
                pre_water: vk::Pipeline::null(),
                pipeline_struct: vk::Pipeline::null(),
                pipeline_struct_wire: vk::Pipeline::null(),
                pipeline_hud: vk::Pipeline::null(),
                hud: true,
                struct_wire: 0,
                struct_vb: None,
                struct_ib: None,
                struct_mats: None,
                struct_lods: [MeshRange::default(); LODS],
                frames: vec![],
                index_buf: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                arena: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                mdi,
                frame_idx: 0,
                needs_resize: false,
                uncapped: std::env::var_os("NO_VSYNC").is_some(),
                gpu_name,
                ts_period: props.limits.timestamp_period as f64,
                gpu_ms: [0.0; 4],
                gpu_frames: 0,
                gpu_last_ms: 0.0,
                capture_buf: None,
                ap_img: vec![],
                ap_sampler: vk::Sampler::null(),
                ap_dsl: vk::DescriptorSetLayout::null(),
                ap_dpool: vk::DescriptorPool::null(),
                ap_desc: vk::DescriptorSet::null(),
                ap_layout: vk::PipelineLayout::null(),
                pipeline_ap: vk::Pipeline::null(),
                pipeline_sky_view: vk::Pipeline::null(),
                sky_sampler: vk::Sampler::null(),
            };
            let size = window.inner_size();
            gpu.create_swapchain(size.width, size.height);
            let coarse_attrs = [
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R16G16_SNORM, offset: 12 },
                vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R8G8B8A8_UNORM, offset: 16 },
            ];
            let vs = include_bytes!(concat!(env!("OUT_DIR"), "/terrain.vert.spv"));
            let stride = [vk::VertexInputBindingDescription {
                binding: 0,
                stride: std::mem::size_of::<Vertex>() as u32,
                input_rate: vk::VertexInputRate::VERTEX,
            }];
            gpu.pipeline = gpu.build_pipeline(
                vs,
                include_bytes!(concat!(env!("OUT_DIR"), "/terrain.frag.spv")),
                &stride,
                &coarse_attrs,
                Kind::Shade,
            );
            gpu.pre_terrain = gpu.build_pipeline(vs, &[], &stride, &coarse_attrs, Kind::Prepass);
            // Water: same tiles and vertex shader (specialised), a flat opaque surface; in
            // the depth prepass too, so the terrain under it is never shaded.
            gpu.pre_water = gpu.build_pipeline(vs, &[], &stride, &coarse_attrs, Kind::WaterPrepass);
            gpu.pipeline_water = gpu.build_pipeline(
                vs,
                include_bytes!(concat!(env!("OUT_DIR"), "/water.frag.spv")),
                &stride,
                &coarse_attrs,
                Kind::Water,
            );
            // Voxel structures: mesh per vertex, instance records per instance.
            let svs = include_bytes!(concat!(env!("OUT_DIR"), "/structure.vert.spv"));
            let sbind = [
                vk::VertexInputBindingDescription {
                    binding: 0,
                    stride: std::mem::size_of::<SVertex>() as u32,
                    input_rate: vk::VertexInputRate::VERTEX,
                },
                vk::VertexInputBindingDescription {
                    binding: 1,
                    stride: std::mem::size_of::<InstGpu>() as u32,
                    input_rate: vk::VertexInputRate::INSTANCE,
                },
            ];
            let mut sattrs = vec![
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R16G16B16A16_UINT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R8G8B8A8_UINT, offset: 8 },
            ];
            for i in 0..4 {
                sattrs.push(vk::VertexInputAttributeDescription {
                    location: 2 + i,
                    binding: 1,
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    offset: 16 * i,
                });
            }
            // Shaded in one pass, front to back, before the terrain prepass: a depth
            // prepass would transform their many small triangles twice.
            gpu.pipeline_struct = gpu.build_pipeline(
                svs,
                include_bytes!(concat!(env!("OUT_DIR"), "/structure.frag.spv")),
                &sbind,
                &sattrs,
                Kind::Opaque,
            );
            if wire {
                gpu.pipeline_struct_wire = gpu.build_pipeline(
                    svs,
                    include_bytes!(concat!(env!("OUT_DIR"), "/structure_wire.frag.spv")),
                    &sbind,
                    &sattrs,
                    Kind::Wire,
                );
            }
            gpu.pipeline_hud = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/hud.vert.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/hud.frag.spv")),
                &[],
                &[],
                Kind::Hud,
            );
            // Sky: full-screen triangle under everything (atmosphere, sun, stars).
            gpu.pipeline_sky = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/sky.vert.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/sky.frag.spv")),
                &[],
                &[],
                Kind::Sky,
            );
            // Geometry: shared index buffer + vertex slot arena. Host-visible so mesher
            // threads write straight into it; device-local too when the GPU offers it
            // (UMA / resizable BAR).
            let idx = mesh::tile_indices();
            gpu.index_buf = gpu.host_buffer((idx.len() * 2) as u64, vk::BufferUsageFlags::INDEX_BUFFER);
            std::ptr::copy_nonoverlapping(idx.as_ptr() as *const u8, gpu.index_buf.ptr, idx.len() * 2);
            let arena_size = ARENA_SLOTS as u64 * (TILE_VERTS * std::mem::size_of::<Vertex>()) as u64;
            gpu.arena = gpu.host_buffer(arena_size, vk::BufferUsageFlags::VERTEX_BUFFER);
            gpu.init_ap();

            for _ in 0..FIF {
                let pool = gpu
                    .device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(qfi)
                            .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                        None,
                    )
                    .unwrap();
                let cmd = gpu
                    .device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
                    )
                    .unwrap()[0];
                let image_available = gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();
                let fence = gpu
                    .device
                    .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
                    .unwrap();
                let tiles = gpu.host_buffer(
                    (MAX_DRAWS * std::mem::size_of::<TileGpu>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                );
                let indirect = gpu.host_buffer(
                    (INDIRECT_LISTS * MAX_DRAWS * std::mem::size_of::<vk::DrawIndexedIndirectCommand>()) as u64,
                    vk::BufferUsageFlags::INDIRECT_BUFFER,
                );
                let dsls = [dsl];
                let desc = gpu
                    .device
                    .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls))
                    .unwrap()[0];
                let bi = [vk::DescriptorBufferInfo { buffer: tiles.buf, offset: 0, range: vk::WHOLE_SIZE }];
                let mut writes = vec![vk::WriteDescriptorSet::default()
                    .dst_set(desc)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&bi)];
                let frame_ubo = gpu.host_buffer(std::mem::size_of::<FrameUbo>() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER);
                let instances = gpu.host_buffer(
                    (MAX_INSTANCES * std::mem::size_of::<InstGpu>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                );
                let ub = [vk::DescriptorBufferInfo { buffer: frame_ubo.buf, offset: 0, range: vk::WHOLE_SIZE }];
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc)
                        .dst_binding(12)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&ub),
                );
                let ap: Vec<_> = gpu
                    .ap_img
                    .iter()
                    .enumerate()
                    .map(|(k, i)| {
                        let sampler = if k == 2 { gpu.sky_sampler } else { gpu.ap_sampler };
                        [vk::DescriptorImageInfo { sampler, image_view: i.2, image_layout: vk::ImageLayout::GENERAL }]
                    })
                    .collect();
                for (i, info) in ap.iter().enumerate() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc)
                            .dst_binding(18 + i as u32)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(info),
                    );
                }
                gpu.device.update_descriptor_sets(&writes, &[]);
                let queries = gpu
                    .device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(TIMESTAMPS),
                        None,
                    )
                    .unwrap();
                gpu.frames.push(Frame {
                    pool,
                    cmd,
                    image_available,
                    fence,
                    tiles,
                    indirect,
                    frame_ubo,
                    instances,
                    desc,
                    queries,
                    queried: false,
                });
            }
            gpu
        }
    }

    unsafe fn host_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Buffer {
        unsafe {
            let buf = self
                .device
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(buf);
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mut mem = None;
            for flags in [hv | vk::MemoryPropertyFlags::DEVICE_LOCAL, hv] {
                if let Some(t) = find_mem(&self.mem_props, req.memory_type_bits, flags) {
                    let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t);
                    if let Ok(m) = self.device.allocate_memory(&ai, None) {
                        mem = Some(m);
                        break;
                    }
                }
            }
            let mem = mem.expect("out of host-visible memory");
            self.device.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = self.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
            Buffer { buf, mem, ptr }
        }
    }

    /// Upload the meshes of the voxel structures (once).
    pub fn set_structures(&mut self, m: &Meshes) {
        unsafe {
            self.device.device_wait_idle().unwrap();
            for b in [self.struct_vb.take(), self.struct_ib.take(), self.struct_mats.take()].into_iter().flatten() {
                self.destroy_buffer(&b);
            }
            let vb_size = std::mem::size_of_val(m.verts.as_slice());
            let vb = self.host_buffer(vb_size as u64, vk::BufferUsageFlags::VERTEX_BUFFER);
            std::ptr::copy_nonoverlapping(m.verts.as_ptr() as *const u8, vb.ptr, vb_size);
            let ib = self.host_buffer((m.idx.len() * 4) as u64, vk::BufferUsageFlags::INDEX_BUFFER);
            std::ptr::copy_nonoverlapping(m.idx.as_ptr() as *const u8, ib.ptr, m.idx.len() * 4);
            let mats = self.host_buffer((m.materials.len() * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER);
            std::ptr::copy_nonoverlapping(m.materials.as_ptr() as *const u8, mats.ptr, m.materials.len() * 4);
            let bi = [vk::DescriptorBufferInfo { buffer: mats.buf, offset: 0, range: vk::WHOLE_SIZE }];
            let writes: Vec<_> = self
                .frames
                .iter()
                .map(|f| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.desc)
                        .dst_binding(24)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&bi)
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
            self.struct_mats = Some(mats);
            self.struct_vb = Some(vb);
            self.struct_ib = Some(ib);
            self.struct_lods = m.lods;
        }
    }

    unsafe fn destroy_buffer(&self, b: &Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    fn create_swapchain(&mut self, w: u32, h: u32) {
        unsafe {
            let caps = self.surface_fn.get_physical_device_surface_capabilities(self.pdev, self.surface).unwrap();
            let formats = self.surface_fn.get_physical_device_surface_formats(self.pdev, self.surface).unwrap();
            let fmt = formats
                .iter()
                .find(|f| {
                    matches!(f.format, vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB)
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .copied()
                .unwrap_or(formats[0]);
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count > 0 {
                count = count.min(caps.max_image_count);
            }
            // TRANSFER_SRC: F12 captures copy the image.
            assert!(
                caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC),
                "swapchain images cannot be copied (TRANSFER_SRC unsupported)"
            );
            let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
            let modes = self.surface_fn.get_physical_device_surface_present_modes(self.pdev, self.surface).unwrap_or_default();
            let present = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                .into_iter()
                .find(|m| self.uncapped && modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO);
            let old = self.sc.handle;
            let ci = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(fmt.format)
                .image_color_space(fmt.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(usage)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(present)
                .clipped(true)
                .old_swapchain(old);
            let handle = self.swapchain_fn.create_swapchain(&ci, None).unwrap();
            if old != vk::SwapchainKHR::null() {
                self.swapchain_fn.destroy_swapchain(old, None);
            }
            let images = self.swapchain_fn.get_swapchain_images(handle).unwrap();
            let views = images
                .iter()
                .map(|&img| {
                    self.device
                        .create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(img)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(fmt.format)
                                .subresource_range(color_range()),
                            None,
                        )
                        .unwrap()
                })
                .collect();
            let render_done = images
                .iter()
                .map(|_| self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap())
                .collect();

            let depth_image = self
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
                    None,
                )
                .unwrap();
            let req = self.device.get_image_memory_requirements(depth_image);
            let t = find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
                .unwrap();
            let depth_mem = self
                .device
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t), None)
                .unwrap();
            self.device.bind_image_memory(depth_image, depth_mem, 0).unwrap();
            let depth_view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(depth_image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .subresource_range(depth_range()),
                    None,
                )
                .unwrap();
            self.sc = Swapchain {
                handle,
                images,
                views,
                render_done,
                format: fmt.format,
                extent,
                depth_image,
                depth_mem,
                depth_view,
            };
        }
    }

    unsafe fn destroy_swapchain_resources(&mut self) {
        unsafe {
            for &v in &self.sc.views {
                self.device.destroy_image_view(v, None);
            }
            for &s in &self.sc.render_done {
                self.device.destroy_semaphore(s, None);
            }
            self.device.destroy_image_view(self.sc.depth_view, None);
            self.device.destroy_image(self.sc.depth_image, None);
            self.device.free_memory(self.sc.depth_mem, None);
        }
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        unsafe {
            self.device.device_wait_idle().unwrap();
            self.destroy_swapchain_resources();
        }
        self.create_swapchain(w, h);
        self.needs_resize = false;
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.sc.extent.width, self.sc.extent.height)
    }

    fn build_pipeline(
        &self,
        vs_bytes: &[u8],
        fs_bytes: &[u8],
        bindings: &[vk::VertexInputBindingDescription],
        attrs: &[vk::VertexInputAttributeDescription],
        kind: Kind,
    ) -> vk::Pipeline {
        let water = matches!(kind, Kind::Water | Kind::WaterPrepass);
        let sky = kind == Kind::Sky;
        let prepass = matches!(kind, Kind::Prepass | Kind::WaterPrepass);
        let shade = matches!(kind, Kind::Shade | Kind::Water);
        let wire = kind == Kind::Wire;
        let hud = kind == Kind::Hud;
        unsafe {
            let load = |bytes: &[u8]| {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
                self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap()
            };
            let vs = load(vs_bytes);
            let spec_data = (water as u32).to_ne_bytes();
            let spec_map = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
            let spec = vk::SpecializationInfo::default().map_entries(&spec_map).data(&spec_data);
            let mut modules = vec![vs];
            let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main")
                .specialization_info(&spec)];
            // No fragment shader: depth only (opaque prepass).
            if !fs_bytes.is_empty() {
                let fs = load(fs_bytes);
                modules.push(fs);
                stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"));
            }
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(bindings)
                .vertex_attribute_descriptions(attrs);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(if wire { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
                // Edges pulled toward the camera (reversed Z) so they win over their faces.
                .depth_bias_enable(wire)
                .depth_bias_constant_factor(if wire { 4.0 } else { 0.0 })
                .depth_bias_slope_factor(if wire { 1.5 } else { 0.0 })
                // Water is seen from below too.
                .cull_mode(if water || sky || hud { vk::CullModeFlags::NONE } else { vk::CullModeFlags::BACK })
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                // The sky goes last, only where nothing was drawn (depth still at the
                // cleared 0 = infinity): it is never shaded under the terrain.
                // The shading pass of prepassed geometry only shades the surface the
                // prepass kept.
                .depth_test_enable(!hud)
                .depth_write_enable(!sky && !shade && !wire && !hud)
                .depth_compare_op(if sky || shade {
                    vk::CompareOp::EQUAL
                } else if wire {
                    vk::CompareOp::GREATER_OR_EQUAL
                } else {
                    vk::CompareOp::GREATER
                }); // reversed Z
            let cba = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(if prepass { vk::ColorComponentFlags::empty() } else { vk::ColorComponentFlags::RGBA })
                .blend_enable(false)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let cfmt = [self.sc.format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&cfmt)
                .depth_attachment_format(DEPTH_FORMAT);
            let ci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .depth_stencil_state(&ds)
                .color_blend_state(&cb)
                .dynamic_state(&dy)
                .layout(self.layout)
                .push_next(&mut rendering);
            let pipeline = self
                .device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
                .map_err(|e| e.1)
                .unwrap()[0];
            for m in modules {
                self.device.destroy_shader_module(m, None);
            }
            pipeline
        }
    }

    /// Image in device-local memory (any memory as a fallback).
    unsafe fn device_image_ci(&self, ci: &vk::ImageCreateInfo) -> (vk::Image, vk::DeviceMemory) {
        unsafe {
            let image = self.device.create_image(ci, None).unwrap();
            let req = self.device.get_image_memory_requirements(image);
            let t = find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
                .unwrap();
            let mem = self
                .device
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t), None)
                .unwrap();
            self.device.bind_image_memory(image, mem, 0).unwrap();
            (image, mem)
        }
    }

    /// Aerial-perspective volume: two RGBA16F 3D images written by a compute pass at
    /// the start of every frame, read (linear filtering) by every shaded surface.
    unsafe fn init_ap(&mut self) {
        unsafe {
            let d = &self.device;
            // Volume: in-scattering, transmittance.
            for extent in [(AP_W, AP_H, AP_D); 2] {
                let (image, mem) = self.device_image_ci(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_3D)
                        .format(vk::Format::R16G16B16A16_SFLOAT)
                        .extent(vk::Extent3D { width: extent.0, height: extent.1, depth: extent.2 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED),
                );
                let view = d
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_3D)
                            .format(vk::Format::R16G16B16A16_SFLOAT)
                            .subresource_range(color_range()),
                        None,
                    )
                    .unwrap();
                self.ap_img.push((image, mem, view));
            }
            // Sky-view table (2D).
            let (image, mem) = self.device_image_ci(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R16G16B16A16_SFLOAT)
                    .extent(vk::Extent3D { width: SKY_W, height: SKY_H, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED),
            );
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::R16G16B16A16_SFLOAT)
                        .subresource_range(color_range()),
                    None,
                )
                .unwrap();
            self.ap_img.push((image, mem, view));
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            self.ap_sampler = d.create_sampler(&si, None).unwrap();
            self.sky_sampler = d.create_sampler(&si.address_mode_u(vk::SamplerAddressMode::REPEAT), None).unwrap();
            let bindings: Vec<_> = (0..3)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            self.ap_dsl = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap();
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 3 }];
            self.ap_dpool = d
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
                .unwrap();
            let dsls = [self.ap_dsl];
            self.ap_desc = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.ap_dpool).set_layouts(&dsls))
                .unwrap()[0];
            let infos: Vec<_> = self
                .ap_img
                .iter()
                .map(|i| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: i.2, image_layout: vk::ImageLayout::GENERAL }])
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(b, i)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.ap_desc)
                        .dst_binding(b as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(i)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<ApPush>() as u32,
            }];
            self.ap_layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();
            let compute = |bytes: &[u8]| {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
                let cs = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
                let ci = vk::ComputePipelineCreateInfo::default()
                    .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs).name(c"main"))
                    .layout(self.ap_layout);
                let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1).unwrap()[0];
                d.destroy_shader_module(cs, None);
                p
            };
            self.pipeline_ap = compute(include_bytes!(concat!(env!("OUT_DIR"), "/ap.comp.spv")));
            self.pipeline_sky_view = compute(include_bytes!(concat!(env!("OUT_DIR"), "/sky_view.comp.spv")));
        }
    }

    /// Fill the aerial-perspective volume for this frame's camera.
    unsafe fn record_ap(&self, cmd: vk::CommandBuffer, ap: &ApPush) {
        unsafe {
            let d = &self.device;
            let barrier = |src_stage, src_access, dst_stage, dst_access, old| {
                let b: Vec<_> = self
                    .ap_img
                    .iter()
                    .map(|i| {
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access)
                            .old_layout(old)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .image(i.0)
                            .subresource_range(color_range())
                    })
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            };
            // The previous frame's shaders may still read it.
            barrier(
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::ImageLayout::UNDEFINED,
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_ap);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.ap_layout, 0, &[self.ap_desc], &[]);
            let bytes = std::slice::from_raw_parts(ap as *const ApPush as *const u8, std::mem::size_of::<ApPush>());
            d.cmd_push_constants(cmd, self.ap_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(cmd, AP_W.div_ceil(8), AP_H.div_ceil(8), 1);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_sky_view);
            d.cmd_dispatch(cmd, SKY_W.div_ceil(8), SKY_H.div_ceil(8), 1);
            barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::ImageLayout::GENERAL,
            );
        }
    }

    /// Wait until this frame's resources are free again. Must precede `upload`.
    pub fn begin_frame(&mut self) {
        let f = &self.frames[self.frame_idx];
        unsafe { self.device.wait_for_fences(&[f.fence], true, u64::MAX).unwrap() };
        if f.queried {
            let mut ts = [0u64; TIMESTAMPS as usize];
            let ok = unsafe {
                self.device.get_query_pool_results(f.queries, 0, &mut ts, vk::QueryResultFlags::TYPE_64)
            };
            if ok.is_ok() {
                let ms = |a: usize, b: usize| ts[b].wrapping_sub(ts[a]) as f64 * self.ts_period * 1e-6;
                for i in 0..PASS_NAMES.len() {
                    self.gpu_ms[i] += ms(i, i + 1);
                }
                self.gpu_last_ms = ms(0, PASS_NAMES.len());
                self.gpu_frames += 1;
            }
        }
    }

    /// Per-draw records + indirect commands: coarse tiles, voxel tiles, then the water
    /// draws (a subset of the same tiles); and the frame uniforms.
    pub fn upload(
        &mut self,
        tiles: &[TileGpu],
        slots: &[u32],
        water: &[u32],
        n_coarse: usize,
        ubo: &FrameUbo,
        instances: &[InstGpu],
        structs: [(u32, u32); LODS],
    ) -> Draws {
        let n = tiles.len().min(MAX_DRAWS);
        let n_coarse = n_coarse.min(n);
        let f = &self.frames[self.frame_idx];
        let cmd = |i: usize| vk::DrawIndexedIndirectCommand {
            index_count: mesh::tile_indices_len(),
            instance_count: 1,
            first_index: 0,
            vertex_offset: (slots[i] as usize * TILE_VERTS) as i32,
            first_instance: i as u32, // -> gl_InstanceIndex = per-draw tile record
        };
        let mut w = 0;
        unsafe {
            std::ptr::copy_nonoverlapping(ubo, f.frame_ubo.ptr as *mut FrameUbo, 1);
            std::ptr::copy_nonoverlapping(tiles.as_ptr(), f.tiles.ptr as *mut TileGpu, n);
            let ni = instances.len().min(MAX_INSTANCES);
            std::ptr::copy_nonoverlapping(instances.as_ptr(), f.instances.ptr as *mut InstGpu, ni);
            let cmds =
                std::slice::from_raw_parts_mut(f.indirect.ptr as *mut vk::DrawIndexedIndirectCommand, INDIRECT_LISTS * MAX_DRAWS);
            for i in 0..n {
                cmds[i] = cmd(i);
            }
            for &i in water.iter().filter(|&&i| (i as usize) < n) {
                cmds[INDIRECT_WATER * MAX_DRAWS + w] = cmd(i as usize);
                w += 1;
            }
        }
        Draws { coarse: n_coarse as u32, voxel: (n - n_coarse) as u32, water: w as u32, structs }
    }

    /// Record, submit and present. Returns the path written if a capture was taken.
    pub fn end_frame(&mut self, push: &Push, ap: &ApPush, draws: Draws, capture: Option<&Path>) -> Option<PathBuf> {
        if self.needs_resize {
            return None;
        }
        let fi = self.frame_idx;
        let (cmd, sem, fence, desc, indirect, qp, inst_buf) = {
            let f = &self.frames[fi];
            (f.cmd, f.image_available, f.fence, f.desc, f.indirect.buf, f.queries, f.instances.buf)
        };
        unsafe {
            let image_index = match self.swapchain_fn.acquire_next_image(self.sc.handle, u64::MAX, sem, vk::Fence::null()) {
                Ok((i, sub)) => {
                    self.needs_resize |= sub;
                    i
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.needs_resize = true;
                    return None;
                }
                Err(e) => panic!("acquire: {e:?}"),
            };
            let image = self.sc.images[image_index as usize];
            self.device.reset_fences(&[fence]).unwrap();
            self.device
                .reset_command_pool(self.frames[fi].pool, vk::CommandPoolResetFlags::empty())
                .unwrap();
            let d = &self.device;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .unwrap();
            d.cmd_reset_query_pool(cmd, qp, 0, TIMESTAMPS);
            let ts = |i: u32| d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qp, i);
            ts(0);
            self.record_ap(cmd, ap);
            ts(1);

            let pre = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(image)
                    .subresource_range(color_range()),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                    .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    )
                    .dst_access_mask(
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    )
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .image(self.sc.depth_image)
                    .subresource_range(depth_range()),
            ];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&pre));

            let color = [vk::RenderingAttachmentInfo::default()
                .image_view(self.sc.views[image_index as usize])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.002, 0.003, 0.008, 1.0] } })];
            let depth = vk::RenderingAttachmentInfo::default()
                .image_view(self.sc.depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.sc.extent };
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color).depth_attachment(&depth),
            );
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.sc.extent.width as f32,
                    height: self.sc.extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            d.cmd_set_scissor(cmd, 0, &[area]);
            let stride = std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32;
            let bytes = std::slice::from_raw_parts(push as *const Push as *const u8, std::mem::size_of::<Push>());
            // Terrain (coarse + voxel tiles) in two indirect draws, the water, then the sky
            // where nothing was drawn.
            let draw = |pipe, first: u32, count: u32| {
                if count == 0 {
                    return;
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[self.arena.buf], &[0]);
                d.cmd_bind_index_buffer(cmd, self.index_buf.buf, 0, vk::IndexType::UINT16);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                let base = (first * stride) as u64;
                if self.mdi {
                    d.cmd_draw_indexed_indirect(cmd, indirect, base, count, stride);
                } else {
                    for i in 0..count {
                        d.cmd_draw_indexed_indirect(cmd, indirect, base + (i * stride) as u64, 1, stride);
                    }
                }
            };
            // Structures: one instanced draw per level of detail.
            let draw_structs = |pipe| {
                let (Some(vb), Some(ib)) = (&self.struct_vb, &self.struct_ib) else { return };
                if draws.structs.iter().all(|s| s.1 == 0) {
                    return;
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[vb.buf, inst_buf], &[0, 0]);
                d.cmd_bind_index_buffer(cmd, ib.buf, 0, vk::IndexType::UINT32);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                // params.z: the level, whose voxels hold the materials.
                let level_offset = std::mem::offset_of!(Push, params) as u32 + 8;
                for (l, &(first, count)) in draws.structs.iter().enumerate() {
                    let r = self.struct_lods[l];
                    if count > 0 && r.index_count > 0 {
                        d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, level_offset, &(l as f32).to_ne_bytes());
                        d.cmd_draw_indexed(cmd, r.index_count, count, r.first_index, r.vertex_offset, first);
                    }
                }
            };
            // Structures first, shaded at once (front to back): they hide the terrain.
            // Then the depth prepass of the visible terrain and sea surface, depth only;
            // their shading passes then run each pixel's shader exactly once.
            if self.struct_wire != 2 || self.pipeline_struct_wire == vk::Pipeline::null() {
                draw_structs(self.pipeline_struct);
            }
            draw(self.pre_terrain, 0, draws.coarse);
            draw(self.pre_terrain, draws.coarse, draws.voxel);
            draw(self.pre_water, (INDIRECT_WATER * MAX_DRAWS) as u32, draws.water);
            ts(2);
            draw(self.pipeline, 0, draws.coarse);
            draw(self.pipeline, draws.coarse, draws.voxel);
            ts(3);
            draw(self.pipeline_water, (INDIRECT_WATER * MAX_DRAWS) as u32, draws.water);
            // Sky last, where nothing was drawn (depth test EQUAL to the cleared value).
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_sky);
            // The sky reads the haze from the frame uniforms.
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            // Debug: the structures' triangle edges, over everything drawn.
            if self.struct_wire != 0 && self.pipeline_struct_wire != vk::Pipeline::null() {
                draw_structs(self.pipeline_struct_wire);
            }
            if self.hud {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_hud);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                d.cmd_draw(cmd, 6, 1, 0, 0);
            }
            d.cmd_end_rendering(cmd);
            ts(4);

            if capture.is_some() {
                self.record_capture(cmd, image);
            } else {
                let post = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .image(image)
                    .subresource_range(color_range())];
                self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&post));
            }
            self.device.end_command_buffer(cmd).unwrap();

            let render_done = self.sc.render_done[image_index as usize];
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(render_done)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signals);
            self.device.queue_submit2(self.queue, &[submit], fence).unwrap();
            self.frames[fi].queried = true;

            let swapchains = [self.sc.handle];
            let indices = [image_index];
            let wait = [render_done];
            match self.swapchain_fn.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default().wait_semaphores(&wait).swapchains(&swapchains).image_indices(&indices),
            ) {
                Ok(sub) => self.needs_resize |= sub,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.needs_resize = true,
                Err(e) => panic!("present: {e:?}"),
            }
            self.frame_idx = (self.frame_idx + 1) % FIF;

            if let Some(path) = capture {
                self.device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                self.write_capture(path);
                return Some(path.to_path_buf());
            }
        }
        None
    }

    unsafe fn record_capture(&mut self, cmd: vk::CommandBuffer, image: vk::Image) {
        unsafe {
            let size = self.sc.extent.width as u64 * self.sc.extent.height as u64 * 4;
            if self.capture_buf.as_ref().is_none_or(|b| b.1 < size) {
                if let Some((b, _)) = self.capture_buf.take() {
                    self.destroy_buffer(&b);
                }
                self.capture_buf = Some((self.host_buffer(size, vk::BufferUsageFlags::TRANSFER_DST), size));
            }
            let buf = self.capture_buf.as_ref().unwrap().0.buf;
            let d = &self.device;
            let b1 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(color_range())];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b1));
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: self.sc.extent.width, height: self.sc.extent.height, depth: 1 });
            d.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
            let b2 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(image)
                .subresource_range(color_range())];
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b2).memory_barriers(&mb));
        }
    }

    fn write_capture(&self, path: &Path) {
        let (w, h) = (self.sc.extent.width as usize, self.sc.extent.height as usize);
        let src = unsafe { std::slice::from_raw_parts(self.capture_buf.as_ref().unwrap().0.ptr, w * h * 4) };
        let bgr = matches!(self.sc.format, vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM);
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.reserve(w * h * 3);
        for px in src.chunks_exact(4) {
            if bgr {
                out.extend_from_slice(&[px[2], px[1], px[0]]);
            } else {
                out.extend_from_slice(&px[..3]);
            }
        }
        std::fs::write(path, out).expect("write capture");
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}
fn depth_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, ..color_range() }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for f in &self.frames {
                self.device.destroy_command_pool(f.pool, None);
                self.device.destroy_semaphore(f.image_available, None);
                self.device.destroy_fence(f.fence, None);
                self.destroy_buffer(&f.tiles);
                self.destroy_buffer(&f.indirect);
                self.destroy_buffer(&f.frame_ubo);
                self.destroy_buffer(&f.instances);
            }
            if let Some((b, _)) = &self.capture_buf {
                self.destroy_buffer(b);
            }
            self.destroy_buffer(&self.index_buf);
            self.destroy_buffer(&self.arena);
            self.device.destroy_pipeline(self.pre_terrain, None);
            self.device.destroy_pipeline(self.pre_water, None);
            self.device.destroy_pipeline(self.pipeline_struct, None);
            self.device.destroy_pipeline(self.pipeline_struct_wire, None);
            self.device.destroy_pipeline(self.pipeline_hud, None);
            for b in [&self.struct_vb, &self.struct_ib, &self.struct_mats].into_iter().flatten() {
                self.destroy_buffer(b);
            }
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline(self.pipeline_water, None);
            self.device.destroy_pipeline(self.pipeline_sky, None);
            self.device.destroy_pipeline(self.pipeline_ap, None);
            self.device.destroy_pipeline(self.pipeline_sky_view, None);
            self.device.destroy_sampler(self.sky_sampler, None);
            self.device.destroy_pipeline_layout(self.ap_layout, None);
            self.device.destroy_descriptor_pool(self.ap_dpool, None);
            self.device.destroy_descriptor_set_layout(self.ap_dsl, None);
            for &(img, mem, view) in &self.ap_img {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(img, None);
                self.device.free_memory(mem, None);
            }
            self.device.destroy_sampler(self.ap_sampler, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.dpool, None);
            self.device.destroy_descriptor_set_layout(self.dsl, None);
            self.destroy_swapchain_resources();
            self.swapchain_fn.destroy_swapchain(self.sc.handle, None);
            self.device.destroy_device(None);
            self.surface_fn.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}
