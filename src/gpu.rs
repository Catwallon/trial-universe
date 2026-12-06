//! Vulkan 1.3 renderer: dynamic rendering + synchronization2, reversed-Z infinite
//! depth (D32F), one multi-draw-indirect call for the whole planet per frame.

use crate::clouds::{self, CloudNoise};
use crate::lod::{FRAMES_IN_FLIGHT, TileGpu};
use crate::materials::Materials;
use crate::mesh::{self, TILE_VERTS, Vertex};
use crate::shadow::{CASCADES, MAP_SIZE, ShadowUbo};
use crate::rocks::{self, RockAssets, RockInstance, RockVertex};
use crate::trees::{self, Bucket, TreeAssets, TreeInstance, TreeVertex};
use ash::{Device, Entry, Instance, khr, vk};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

pub const MAX_DRAWS: usize = 8192;
pub const ARENA_SLOTS: u32 = 8192; // × 24 KB ≈ 196 MB of vertex memory, split between the planets
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// Indirect buffer layout, in units of MAX_DRAWS commands: all tiles, water, then one
/// list per shadow cascade.
const INDIRECT_WATER: usize = 1;
const INDIRECT_SHADOW: usize = 2;
const FIF: usize = FRAMES_IN_FLIGHT as usize;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Push {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub target: [f32; 4],
    pub params: [f32; 4],
    pub cam_pos: [f32; 4], // xyz camera (planet frame, f32 is enough for colouring), w radius
}

/// Push constants of the volumetric clouds pass (see shaders/clouds.frag).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CloudPush {
    pub right: [f32; 4],   // xyz camera right, w tan(half fov x)
    pub up: [f32; 4],      // xyz camera up, w tan(half fov y)
    pub fwd: [f32; 4],     // xyz camera forward, w near plane
    pub cam_pos: [f32; 4], // xyz planet frame, w time (s)
    pub sun: [f32; 4],     // xyz sun direction, w cloud coverage offset
    pub params: [f32; 4],  // xy viewport, z planet radius, w sea level offset
    pub haze: [f32; 4],    // x aerosol extinction at sea level (1/m), y its scale height (m)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Terrain,
    Water,
    Sky,
}

/// Draw counts per pipeline for one frame.
#[derive(Clone, Copy)]
pub struct Draws {
    pub coarse: u32,
    pub voxel: u32,
    pub water: u32,
    /// Tiles drawn into each shadow cascade.
    pub shadow: [u32; CASCADES],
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
    trees: Buffer,
    shadow_ubo: Buffer,
    rocks: Buffer,
    desc: vk::DescriptorSet,
}

/// Sun shadow map: one D32 layer per cascade, rendered then sampled every frame.
struct ShadowMap {
    image: vk::Image,
    mem: vk::DeviceMemory,
    /// One single-layer view per cascade (render targets) + the array view (sampling).
    layers: Vec<vk::ImageView>,
    array: vk::ImageView,
    /// Hardware depth comparison (bilinear PCF) and raw depth (blocker search).
    cmp_sampler: vk::Sampler,
    raw_sampler: vk::Sampler,
    terrain: vk::Pipeline,
    tree: vk::Pipeline,
    rock: vk::Pipeline,
}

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
    /// Copies of the terrain colour and depth, read by the water (refraction,
    /// reflections) while it writes its own depth over the original.
    scene_image: vk::Image,
    scene_mem: vk::DeviceMemory,
    scene_view: vk::ImageView,
    scene_depth: vk::Image,
    scene_depth_mem: vk::DeviceMemory,
    scene_depth_view: vk::ImageView,
}

pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    surface_fn: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pdev: vk::PhysicalDevice,
    device: Device,
    queue: vk::Queue,
    qfi: u32,
    swapchain_fn: khr::swapchain::Device,
    sc: Swapchain,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    dsl: vk::DescriptorSetLayout,
    dpool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pipeline_water: vk::Pipeline,
    pipeline_sky: vk::Pipeline,
    /// Voxel tiles near the camera: tessellated + displaced (None without the feature).
    pipeline_tess: Option<vk::Pipeline>,
    pipeline_tree: vk::Pipeline,
    shadow: ShadowMap,
    /// This frame's cascade matrices (camera-relative -> light clip); None: no shadows.
    shadow_vp: Option<[[[f32; 4]; 4]; CASCADES]>,
    tree_vb: Buffer,
    tree_ib: Buffer,
    /// (first index, index count, vertex offset) per species × LOD.
    tree_meshes: Vec<[(u32, u32, i32); trees::LODS]>,
    tree_draws: Vec<Bucket>,
    pipeline_rock: vk::Pipeline,
    rock_vb: Buffer,
    rock_ib: Buffer,
    rock_lods: [(u32, u32, i32); rocks::LODS],
    rock_draws: Vec<rocks::Bucket>,
    frames: Vec<Frame>,
    index_buf: Buffer,
    pub arena: Buffer,
    mdi: bool,
    anisotropy: Option<f32>,
    textures: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    sampler: vk::Sampler,
    /// Clamped, unfiltered-mip sampler for the scene colour / depth copies.
    scene_sampler: vk::Sampler,
    frame_idx: usize,
    pub needs_resize: bool,
    /// No vsync (benchmarks): IMMEDIATE / MAILBOX presentation when available.
    uncapped: bool,
    pub gpu_name: String,
    capture_buf: Option<(Buffer, u64)>,
    // Volumetric clouds pass.
    cloud_dsl: vk::DescriptorSetLayout,
    cloud_dpool: vk::DescriptorPool,
    cloud_desc: vk::DescriptorSet,
    cloud_layout: vk::PipelineLayout,
    pipeline_clouds: vk::Pipeline,
    /// Cloud noise volumes: shape, detail, weather.
    cloud_tex: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    noise_sampler: vk::Sampler,
    point_sampler: vk::Sampler,
}

fn find_mem(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
}

impl Gpu {
    pub fn new(
        window: &Window,
        materials: &Materials,
        tree_assets: Option<&TreeAssets>,
        rock_assets: Option<&RockAssets>,
        cloud_noise: &CloudNoise,
    ) -> Self {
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

            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
            let aniso = feats.sampler_anisotropy == vk::TRUE;
            let tess = feats.tessellation_shader == vk::TRUE;
            let wire = feats.fill_mode_non_solid == vk::TRUE && std::env::var_os("TESS_WIRE").is_some();
            let base = vk::PhysicalDeviceFeatures::default()
                .multi_draw_indirect(mdi)
                .sampler_anisotropy(aniso)
                .tessellation_shader(tess)
                .fill_mode_non_solid(wire);
            let anisotropy = aniso.then(|| props.limits.max_sampler_anisotropy.min(16.0));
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
            // 0: per-draw tile records; 1-3: material arrays (albedo, normal, AO/rough/height);
            let tex = |b: u32| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::TESSELLATION_EVALUATION)
            };
            let binding = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                tex(1),
                tex(2),
                tex(3),
                tex(4),
                tex(5),
                tex(6),
                tex(7),
                tex(8),
                tex(9),
                // 10-11: shadow map (comparison / raw depth), 12: cascade data.
                tex(10),
                tex(11),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(12)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                // 13-15: rock textures.
                tex(13),
                tex(14),
                tex(15),
                // 16-17: scene colour and depth behind the water.
                tex(16),
                tex(17),
            ];
            let dsl = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None)
                .unwrap();
            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: FIF as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 16 * FIF as u32 },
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
                qfi,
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
                    scene_image: vk::Image::null(),
                    scene_mem: vk::DeviceMemory::null(),
                    scene_view: vk::ImageView::null(),
                    scene_depth: vk::Image::null(),
                    scene_depth_mem: vk::DeviceMemory::null(),
                    scene_depth_view: vk::ImageView::null(),
                },
                mem_props,
                dsl,
                dpool,
                layout,
                pipeline: vk::Pipeline::null(),
                pipeline_water: vk::Pipeline::null(),
                pipeline_sky: vk::Pipeline::null(),
                pipeline_tess: None,
                pipeline_tree: vk::Pipeline::null(),
                shadow: ShadowMap {
                    image: vk::Image::null(),
                    mem: vk::DeviceMemory::null(),
                    layers: vec![],
                    array: vk::ImageView::null(),
                    cmp_sampler: vk::Sampler::null(),
                    raw_sampler: vk::Sampler::null(),
                    terrain: vk::Pipeline::null(),
                    tree: vk::Pipeline::null(),
                    rock: vk::Pipeline::null(),
                },
                shadow_vp: None,
                tree_vb: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                tree_ib: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                tree_meshes: vec![],
                tree_draws: vec![],
                pipeline_rock: vk::Pipeline::null(),
                rock_vb: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                rock_ib: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                rock_lods: [(0, 0, 0); rocks::LODS],
                rock_draws: vec![],
                frames: vec![],
                index_buf: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                arena: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut() },
                mdi,
                anisotropy,
                textures: vec![],
                sampler: vk::Sampler::null(),
                scene_sampler: vk::Sampler::null(),
                frame_idx: 0,
                needs_resize: false,
                uncapped: std::env::var_os("NO_VSYNC").is_some(),
                gpu_name,
                capture_buf: None,
                cloud_dsl: vk::DescriptorSetLayout::null(),
                cloud_dpool: vk::DescriptorPool::null(),
                cloud_desc: vk::DescriptorSet::null(),
                cloud_layout: vk::PipelineLayout::null(),
                pipeline_clouds: vk::Pipeline::null(),
                cloud_tex: vec![],
                noise_sampler: vk::Sampler::null(),
                point_sampler: vk::Sampler::null(),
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
                None,
                &stride,
                &coarse_attrs,
                Kind::Terrain,
                false,
            );
            // Real displacement on voxel tiles: tessellation control + evaluation stages.
            if tess {
                gpu.pipeline_tess = Some(gpu.build_pipeline(
                    vs,
                    include_bytes!(concat!(env!("OUT_DIR"), "/terrain.frag.spv")),
                    Some((
                        include_bytes!(concat!(env!("OUT_DIR"), "/terrain.tesc.spv")),
                        include_bytes!(concat!(env!("OUT_DIR"), "/terrain.tese.spv")),
                    )),
                    &stride,
                    &coarse_attrs,
                    Kind::Terrain,
                    wire,
                ));
            }
            // Water: same tiles and vertex shader (specialised); opaque, it composites the
            // terrain behind it itself (refraction, absorption) from copies of the terrain
            // colour and depth, and writes depth so its surface hides its own skirts.
            gpu.pipeline_water = gpu.build_pipeline(
                vs,
                include_bytes!(concat!(env!("OUT_DIR"), "/water.frag.spv")),
                None,
                &stride,
                &coarse_attrs,
                Kind::Water,
                false,
            );
            // Sky: full-screen triangle under everything (atmosphere, sun, stars).
            gpu.pipeline_sky = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/sky.vert.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/sky.frag.spv")),
                None,
                &[],
                &[],
                Kind::Sky,
                false,
            );
            // Geometry: shared index buffer + vertex slot arena. Host-visible so mesher
            // threads write straight into it; device-local too when the GPU offers it
            // (UMA / resizable BAR).
            let idx = mesh::tile_indices();
            gpu.index_buf = gpu.host_buffer((idx.len() * 2) as u64, vk::BufferUsageFlags::INDEX_BUFFER);
            std::ptr::copy_nonoverlapping(idx.as_ptr() as *const u8, gpu.index_buf.ptr, idx.len() * 2);
            let arena_size = ARENA_SLOTS as u64 * (TILE_VERTS * std::mem::size_of::<Vertex>()) as u64;
            gpu.arena = gpu.host_buffer(arena_size, vk::BufferUsageFlags::VERTEX_BUFFER);
            gpu.upload_materials(materials);
            gpu.upload_trees(tree_assets);
            gpu.upload_rocks(rock_assets);
            let rock_bindings = [
                vk::VertexInputBindingDescription {
                    binding: 0,
                    stride: std::mem::size_of::<RockVertex>() as u32,
                    input_rate: vk::VertexInputRate::VERTEX,
                },
                vk::VertexInputBindingDescription {
                    binding: 1,
                    stride: std::mem::size_of::<RockInstance>() as u32,
                    input_rate: vk::VertexInputRate::INSTANCE,
                },
            ];
            let rock_attrs = [
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R16G16_SNORM, offset: 12 },
                vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 16 },
                vk::VertexInputAttributeDescription { location: 3, binding: 1, format: vk::Format::R32G32B32A32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 4, binding: 1, format: vk::Format::R32G32B32A32_SFLOAT, offset: 16 },
                vk::VertexInputAttributeDescription { location: 5, binding: 1, format: vk::Format::R32G32B32A32_SFLOAT, offset: 32 },
            ];
            gpu.pipeline_rock = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/rock.vert.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/rock.frag.spv")),
                None,
                &rock_bindings,
                &rock_attrs,
                Kind::Terrain,
                false,
            );
            // Trees: per-vertex mesh (binding 0) + per-instance transform (binding 1).
            let tree_bindings = [
                vk::VertexInputBindingDescription {
                    binding: 0,
                    stride: std::mem::size_of::<TreeVertex>() as u32,
                    input_rate: vk::VertexInputRate::VERTEX,
                },
                vk::VertexInputBindingDescription {
                    binding: 1,
                    stride: std::mem::size_of::<TreeInstance>() as u32,
                    input_rate: vk::VertexInputRate::INSTANCE,
                },
            ];
            let tree_attrs = [
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R16G16_SNORM, offset: 12 },
                vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 16 },
                vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R8G8B8A8_UNORM, offset: 24 },
                vk::VertexInputAttributeDescription { location: 4, binding: 1, format: vk::Format::R32G32B32A32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 5, binding: 1, format: vk::Format::R32G32B32A32_SFLOAT, offset: 16 },
            ];
            gpu.pipeline_tree = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/tree.vert.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/tree.frag.spv")),
                None,
                &tree_bindings,
                &tree_attrs,
                Kind::Terrain,
                false,
            );
            // Shadow casters: same vertex shaders, depth only (alpha-tested needles).
            gpu.create_shadow_map();
            // Rocks are opaque: depth only, no fragment shader.
            gpu.shadow.rock =
                gpu.build_shadow_pipeline(include_bytes!(concat!(env!("OUT_DIR"), "/rock.vert.spv")), None, &rock_bindings, &rock_attrs);
            gpu.shadow.terrain = gpu.build_shadow_pipeline(vs, None, &stride, &coarse_attrs);
            gpu.shadow.tree = gpu.build_shadow_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/tree.vert.spv")),
                Some(include_bytes!(concat!(env!("OUT_DIR"), "/tree_shadow.frag.spv"))),
                &tree_bindings,
                &tree_attrs,
            );

            gpu.init_clouds(cloud_noise);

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
                    ((INDIRECT_SHADOW + CASCADES) * MAX_DRAWS * std::mem::size_of::<vk::DrawIndexedIndirectCommand>()) as u64,
                    vk::BufferUsageFlags::INDIRECT_BUFFER,
                );
                let dsls = [dsl];
                let desc = gpu
                    .device
                    .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls))
                    .unwrap()[0];
                let bi = [vk::DescriptorBufferInfo { buffer: tiles.buf, offset: 0, range: vk::WHOLE_SIZE }];
                let ii: Vec<[vk::DescriptorImageInfo; 1]> = gpu
                    .textures
                    .iter()
                    .map(|t| {
                        [vk::DescriptorImageInfo {
                            sampler: gpu.sampler,
                            image_view: t.2,
                            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        }]
                    })
                    .collect();
                let mut writes = vec![vk::WriteDescriptorSet::default()
                    .dst_set(desc)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&bi)];
                for (i, info) in ii.iter().enumerate() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc)
                            // Terrain (3) and tree (6) arrays at 1-9, rock arrays at 13-15
                            // (10-12 are the shadow maps).
                            .dst_binding(if i < 9 { 1 + i as u32 } else { 13 + (i - 9) as u32 })
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(info),
                    );
                }
                let shadow_ubo = gpu.host_buffer(std::mem::size_of::<ShadowUbo>() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER);
                let si = [gpu.shadow.cmp_sampler, gpu.shadow.raw_sampler].map(|sampler| {
                    [vk::DescriptorImageInfo {
                        sampler,
                        image_view: gpu.shadow.array,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }]
                });
                for (i, info) in si.iter().enumerate() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(desc)
                            .dst_binding(10 + i as u32)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(info),
                    );
                }
                let ub = [vk::DescriptorBufferInfo { buffer: shadow_ubo.buf, offset: 0, range: vk::WHOLE_SIZE }];
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc)
                        .dst_binding(12)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&ub),
                );
                gpu.device.update_descriptor_sets(&writes, &[]);
                let trees = gpu.host_buffer(
                    (trees::MAX_INSTANCES * std::mem::size_of::<TreeInstance>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                );
                let rocks = gpu.host_buffer(
                    (rocks::MAX_INSTANCES * std::mem::size_of::<RockInstance>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                );
                gpu.frames.push(Frame { pool, cmd, image_available, fence, tiles, indirect, trees, rocks, shadow_ubo, desc });
            }
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            gpu.scene_sampler = gpu.device.create_sampler(&si, None).unwrap();
            gpu.write_scene_descriptors();
            gpu
        }
    }

    /// Upload texture arrays (`layers` × size² RGBA8 each): staging copy of all layers,
    /// then the full mip chain generated on the GPU by successive linear blits.
    unsafe fn upload_arrays(
        &self,
        size: u32,
        layers: u32,
        maps: &[(&[u8], vk::Format)],
    ) -> Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
        unsafe {
            let d = &self.device;
            let mut out = Vec::new();
            let mips = 32 - size.leading_zeros();
            let layer_bytes = (size * size * 4) as usize;
            let total = layer_bytes * layers as usize;
            let staging = self.host_buffer(total as u64, vk::BufferUsageFlags::TRANSFER_SRC);
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(self.qfi)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .unwrap();
            for &(data, format) in maps {
                let image = d
                    .create_image(
                        &vk::ImageCreateInfo::default()
                            .image_type(vk::ImageType::TYPE_2D)
                            .format(format)
                            .extent(vk::Extent3D { width: size, height: size, depth: 1 })
                            .mip_levels(mips)
                            .array_layers(layers)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .tiling(vk::ImageTiling::OPTIMAL)
                            .usage(
                                vk::ImageUsageFlags::TRANSFER_SRC
                                    | vk::ImageUsageFlags::TRANSFER_DST
                                    | vk::ImageUsageFlags::SAMPLED,
                            ),
                        None,
                    )
                    .unwrap();
                let req = d.get_image_memory_requirements(image);
                let t = find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .or_else(|| find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
                    .unwrap();
                let mem = d
                    .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t), None)
                    .unwrap();
                d.bind_image_memory(image, mem, 0).unwrap();
                std::ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr, total);

                let cmd = d
                    .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                    .unwrap()[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                    .unwrap();
                let range = |mip: u32, count: u32| vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip,
                    level_count: count,
                    base_array_layer: 0,
                    layer_count: layers,
                };
                let barrier = |mip: u32, count: u32, old, new, ss, sa, ds, da| {
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da)
                        .old_layout(old)
                        .new_layout(new)
                        .image(image)
                        .subresource_range(range(mip, count))];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                };
                use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
                barrier(0, mips, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL, S::NONE, A::NONE, S::COPY, A::TRANSFER_WRITE);
                let regions: Vec<_> = (0..layers)
                    .map(|l| {
                        vk::BufferImageCopy::default()
                            .buffer_offset((l as usize * layer_bytes) as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: l,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D { width: size, height: size, depth: 1 })
                    })
                    .collect();
                d.cmd_copy_buffer_to_image(cmd, staging.buf, image, L::TRANSFER_DST_OPTIMAL, &regions);
                for mip in 1..mips {
                    barrier(mip - 1, 1, L::TRANSFER_DST_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, S::BLIT | S::COPY, A::TRANSFER_WRITE, S::BLIT, A::TRANSFER_READ);
                    let (s0, s1) = ((size >> (mip - 1)).max(1) as i32, (size >> mip).max(1) as i32);
                    let layers = |mip| vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    };
                    let blit = vk::ImageBlit::default()
                        .src_subresource(layers(mip - 1))
                        .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: s0, y: s0, z: 1 }])
                        .dst_subresource(layers(mip))
                        .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: s1, y: s1, z: 1 }]);
                    d.cmd_blit_image(cmd, image, L::TRANSFER_SRC_OPTIMAL, image, L::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR);
                }
                barrier(mips - 1, 1, L::TRANSFER_DST_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, S::BLIT | S::COPY, A::TRANSFER_WRITE, S::FRAGMENT_SHADER, A::SHADER_READ);
                barrier(0, mips, L::TRANSFER_SRC_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, S::BLIT, A::TRANSFER_READ, S::FRAGMENT_SHADER, A::SHADER_READ);
                d.end_command_buffer(cmd).unwrap();
                let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(self.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)], vk::Fence::null()).unwrap();
                d.queue_wait_idle(self.queue).unwrap();
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).unwrap();

                let view = d
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                            .format(format)
                            .subresource_range(range(0, mips)),
                        None,
                    )
                    .unwrap();
                out.push((image, mem, view));
            }
            d.destroy_command_pool(pool, None);
            self.destroy_buffer(&staging);
            out
        }
    }

    /// Tree meshes (host-visible vertex / index buffers) and the 6 tree texture arrays
    /// (bark + needles at 2K, one billboard layer per species at 512). Without the pack,
    /// tiny transparent arrays keep the descriptors valid and nothing is drawn.
    unsafe fn upload_trees(&mut self, a: Option<&TreeAssets>) {
        unsafe {
            let srgb = vk::Format::R8G8B8A8_SRGB;
            let unorm = vk::Format::R8G8B8A8_UNORM;
            match a {
                Some(a) => {
                    let t = &a.textures;
                    let det = self.upload_arrays(
                        t.detail_size,
                        2,
                        &[(&t.detail[0], srgb), (&t.detail[1], unorm), (&t.detail[2], unorm)],
                    );
                    let bb = self.upload_arrays(
                        t.bb_size,
                        a.species.len() as u32,
                        &[(&t.billboard[0], srgb), (&t.billboard[1], unorm), (&t.billboard[2], unorm)],
                    );
                    self.textures.extend(det);
                    self.textures.extend(bb);
                    let vb = (a.vertices.len() * std::mem::size_of::<TreeVertex>()) as u64;
                    self.tree_vb = self.host_buffer(vb, vk::BufferUsageFlags::VERTEX_BUFFER);
                    std::ptr::copy_nonoverlapping(a.vertices.as_ptr() as *const u8, self.tree_vb.ptr, vb as usize);
                    let ib = (a.indices.len() * 4) as u64;
                    self.tree_ib = self.host_buffer(ib, vk::BufferUsageFlags::INDEX_BUFFER);
                    std::ptr::copy_nonoverlapping(a.indices.as_ptr() as *const u8, self.tree_ib.ptr, ib as usize);
                    self.tree_meshes = a.species.iter().map(|s| s.lods).collect();
                }
                None => {
                    let empty = vec![0u8; 4 * 4 * 4 * 2];
                    for layers in [2u32, 1] {
                        let n = (4 * 4 * 4 * layers) as usize;
                        let arr = self.upload_arrays(4, layers, &[(&empty[..n], srgb), (&empty[..n], unorm), (&empty[..n], unorm)]);
                        self.textures.extend(arr);
                    }
                    self.tree_vb = self.host_buffer(64, vk::BufferUsageFlags::VERTEX_BUFFER);
                    self.tree_ib = self.host_buffer(64, vk::BufferUsageFlags::INDEX_BUFFER);
                }
            }
        }
    }

    /// Rock mesh (4 LODs) and its 3 texture maps (one-layer arrays). Without the pack,
    /// tiny arrays keep the descriptors valid and nothing is drawn.
    unsafe fn upload_rocks(&mut self, a: Option<&RockAssets>) {
        unsafe {
            let (srgb, unorm) = (vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM);
            match a {
                Some(a) => {
                    let t = &a.textures;
                    let arr = self.upload_arrays(a.tex_size, 1, &[(&t[0], srgb), (&t[1], unorm), (&t[2], unorm)]);
                    self.textures.extend(arr);
                    let vb = (a.vertices.len() * std::mem::size_of::<RockVertex>()) as u64;
                    self.rock_vb = self.host_buffer(vb, vk::BufferUsageFlags::VERTEX_BUFFER);
                    std::ptr::copy_nonoverlapping(a.vertices.as_ptr() as *const u8, self.rock_vb.ptr, vb as usize);
                    let ib = (a.indices.len() * 4) as u64;
                    self.rock_ib = self.host_buffer(ib, vk::BufferUsageFlags::INDEX_BUFFER);
                    std::ptr::copy_nonoverlapping(a.indices.as_ptr() as *const u8, self.rock_ib.ptr, ib as usize);
                    self.rock_lods = a.lods;
                }
                None => {
                    let empty = vec![0u8; 4 * 4 * 4];
                    let arr = self.upload_arrays(4, 1, &[(&empty, srgb), (&empty, unorm), (&empty, unorm)]);
                    self.textures.extend(arr);
                    self.rock_vb = self.host_buffer(64, vk::BufferUsageFlags::VERTEX_BUFFER);
                    self.rock_ib = self.host_buffer(64, vk::BufferUsageFlags::INDEX_BUFFER);
                }
            }
        }
    }

    /// This frame's rock instances, grouped per LOD.
    pub fn upload_rock_instances(&mut self, inst: &[RockInstance], buckets: &[rocks::Bucket]) {
        let n = inst.len().min(rocks::MAX_INSTANCES);
        let f = &self.frames[self.frame_idx];
        unsafe { std::ptr::copy_nonoverlapping(inst.as_ptr(), f.rocks.ptr as *mut RockInstance, n) };
        self.rock_draws.clear();
        let has_mesh = self.rock_lods.iter().any(|l| l.1 > 0);
        self.rock_draws.extend(buckets.iter().filter(|b| has_mesh && (b.first + b.count) as usize <= n));
    }

    /// This frame's tree instances, grouped in per-(species, LOD) buckets.
    pub fn upload_tree_instances(&mut self, inst: &[TreeInstance], buckets: &[Bucket]) {
        let n = inst.len().min(trees::MAX_INSTANCES);
        let f = &self.frames[self.frame_idx];
        unsafe { std::ptr::copy_nonoverlapping(inst.as_ptr(), f.trees.ptr as *mut TreeInstance, n) };
        self.tree_draws.clear();
        self.tree_draws.extend(buckets.iter().filter(|b| (b.first + b.count) as usize <= n && (b.species as usize) < self.tree_meshes.len()));
    }

    unsafe fn upload_materials(&mut self, m: &Materials) {
        unsafe {
            let arrays = self.upload_arrays(
                m.size,
                m.layers,
                &[
                    (&m.albedo, vk::Format::R8G8B8A8_SRGB),
                    (&m.normal, vk::Format::R8G8B8A8_UNORM),
                    (&m.orh, vk::Format::R8G8B8A8_UNORM),
                ],
            );
            self.textures.extend(arrays);
            let mut si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::REPEAT)
                .max_lod(vk::LOD_CLAMP_NONE);
            if let Some(a) = self.anisotropy {
                si = si.anisotropy_enable(true).max_anisotropy(a);
            }
            self.sampler = self.device.create_sampler(&si, None).unwrap();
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
            // TRANSFER_SRC: the water pass copies the terrain image (and F12 captures).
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
                        .usage(
                            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                                | vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::SAMPLED, // read by the clouds pass
                        ),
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
            let (scene_image, scene_mem) = self.device_image(
                fmt.format,
                extent,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            );
            let scene_view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(scene_image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt.format)
                        .subresource_range(color_range()),
                    None,
                )
                .unwrap();
            let (scene_depth, scene_depth_mem) = self.device_image(
                DEPTH_FORMAT,
                extent,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            );
            let scene_depth_view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(scene_depth)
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
                scene_image,
                scene_mem,
                scene_view,
                scene_depth,
                scene_depth_mem,
                scene_depth_view,
            };
            if self.cloud_desc != vk::DescriptorSet::null() {
                self.write_cloud_descriptors();
            }
        }
    }

    unsafe fn device_image(&self, format: vk::Format, extent: vk::Extent2D, usage: vk::ImageUsageFlags) -> (vk::Image, vk::DeviceMemory) {
        unsafe {
            let image = self
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage),
                    None,
                )
                .unwrap();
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

    /// Point every frame's bindings 16-17 at the (resolution-dependent) scene copies.
    fn write_scene_descriptors(&self) {
        let info = |view| {
            [vk::DescriptorImageInfo {
                sampler: self.scene_sampler,
                image_view: view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }]
        };
        let color = info(self.sc.scene_view);
        let depth = info(self.sc.scene_depth_view);
        for f in &self.frames {
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.desc)
                    .dst_binding(16)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&color),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.desc)
                    .dst_binding(17)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth),
            ];
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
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
            self.device.destroy_image_view(self.sc.scene_view, None);
            self.device.destroy_image(self.sc.scene_image, None);
            self.device.free_memory(self.sc.scene_mem, None);
            self.device.destroy_image_view(self.sc.scene_depth_view, None);
            self.device.destroy_image(self.sc.scene_depth, None);
            self.device.free_memory(self.sc.scene_depth_mem, None);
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
        self.write_scene_descriptors();
        self.needs_resize = false;
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.sc.extent.width, self.sc.extent.height)
    }

    /// Shadow map array (D32, MAP_SIZE², one layer per cascade) and its two samplers.
    fn create_shadow_map(&mut self) {
        unsafe {
            let d = &self.device;
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .extent(vk::Extent3D { width: MAP_SIZE, height: MAP_SIZE, depth: 1 })
                        .mip_levels(1)
                        .array_layers(CASCADES as u32)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED),
                    None,
                )
                .unwrap();
            let req = d.get_image_memory_requirements(image);
            let t = find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| find_mem(&self.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
                .unwrap();
            let mem = d
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t), None)
                .unwrap();
            d.bind_image_memory(image, mem, 0).unwrap();
            let view = |ty, base: u32, count: u32| {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(image).view_type(ty).format(DEPTH_FORMAT).subresource_range(
                        vk::ImageSubresourceRange { base_array_layer: base, layer_count: count, ..depth_range() },
                    ),
                    None,
                )
                .unwrap()
            };
            let layers = (0..CASCADES as u32).map(|l| view(vk::ImageViewType::TYPE_2D, l, 1)).collect();
            let array = view(vk::ImageViewType::TYPE_2D_ARRAY, 0, CASCADES as u32);
            let base = vk::SamplerCreateInfo::default()
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE) // outside: depth 1 = lit
                .max_lod(0.0);
            let cmp_sampler = d
                .create_sampler(
                    &base
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .compare_enable(true)
                        .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                    None,
                )
                .unwrap();
            let raw_sampler = d.create_sampler(&base.mag_filter(vk::Filter::NEAREST).min_filter(vk::Filter::NEAREST), None).unwrap();
            self.shadow = ShadowMap { image, mem, layers, array, cmp_sampler, raw_sampler, ..self.shadow };
        }
    }

    /// Depth-only pipeline rendering into a shadow cascade (no culling: the terrain is
    /// a height field and foliage is two-sided; slope-scaled depth bias).
    fn build_shadow_pipeline(
        &self,
        vs_bytes: &[u8],
        fs_bytes: Option<&[u8]>,
        bindings: &[vk::VertexInputBindingDescription],
        attrs: &[vk::VertexInputAttributeDescription],
    ) -> vk::Pipeline {
        unsafe {
            let load = |bytes: &[u8]| {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
                self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap()
            };
            let spec_data = 0u32.to_ne_bytes();
            let spec_map = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
            let spec = vk::SpecializationInfo::default().map_entries(&spec_map).data(&spec_data);
            let vs = load(vs_bytes);
            let mut modules = vec![vs];
            let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main")
                .specialization_info(&spec)];
            if let Some(fs) = fs_bytes {
                let fs = load(fs);
                modules.push(fs);
                stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"));
            }
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(bindings)
                .vertex_attribute_descriptions(attrs);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .depth_bias_enable(true)
                .depth_bias_constant_factor(0.0)
                .depth_bias_slope_factor(1.5)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS);
            let cb = vk::PipelineColorBlendStateCreateInfo::default();
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(DEPTH_FORMAT);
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

    fn build_pipeline(
        &self,
        vs_bytes: &[u8],
        fs_bytes: &[u8],
        tess: Option<(&[u8], &[u8])>,
        bindings: &[vk::VertexInputBindingDescription],
        attrs: &[vk::VertexInputAttributeDescription],
        kind: Kind,
        wire: bool,
    ) -> vk::Pipeline {
        let water = kind == Kind::Water;
        let sky = kind == Kind::Sky;
        unsafe {
            let load = |bytes: &[u8]| {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
                self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap()
            };
            let vs = load(vs_bytes);
            let fs = load(fs_bytes);
            let spec_data = (water as u32).to_ne_bytes();
            let spec_map = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
            let spec = vk::SpecializationInfo::default().map_entries(&spec_map).data(&spec_data);
            let mut modules = vec![vs, fs];
            let mut stages = vec![
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs)
                    .name(c"main")
                    .specialization_info(&spec),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
            ];
            if let Some((tc, te)) = tess {
                let (tc, te) = (load(tc), load(te));
                modules.extend([tc, te]);
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::TESSELLATION_CONTROL)
                        .module(tc)
                        .name(c"main"),
                );
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::TESSELLATION_EVALUATION)
                        .module(te)
                        .name(c"main"),
                );
            }
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(bindings)
                .vertex_attribute_descriptions(attrs);
            // The shared triangle index buffer doubles as 3-point patches.
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(if tess.is_some() {
                vk::PrimitiveTopology::PATCH_LIST
            } else {
                vk::PrimitiveTopology::TRIANGLE_LIST
            });
            let ts = vk::PipelineTessellationStateCreateInfo::default().patch_control_points(3);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(if wire { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
                // Water is seen from below too; displaced micro-triangles can face away.
                .cull_mode(if water || sky || tess.is_some() || bindings.len() > 1 { vk::CullModeFlags::NONE } else { vk::CullModeFlags::BACK })
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(!sky)
                .depth_write_enable(!sky)
                .depth_compare_op(vk::CompareOp::GREATER); // reversed Z
            let cba = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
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
            let mut ci = vk::GraphicsPipelineCreateInfo::default()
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
            if tess.is_some() {
                ci = ci.tessellation_state(&ts);
            }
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

    /// One `n³` RGBA8 volume with its full mip chain (GPU blits).
    unsafe fn upload_volume(&self, n: u32, data: &[u8]) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
        unsafe {
            let d = &self.device;
            let format = vk::Format::R8G8B8A8_UNORM;
            let mips = 32 - n.leading_zeros();
            let (image, mem) = self.device_image_ci(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_3D)
                    .format(format)
                    .extent(vk::Extent3D { width: n, height: n, depth: n })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED),
            );
            let staging = self.host_buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
            std::ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr, data.len());
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.qfi).flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .unwrap();
            let range = |mip: u32, count: u32| vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: mip,
                level_count: count,
                base_array_layer: 0,
                layer_count: 1,
            };
            let barrier = |mip: u32, count: u32, old, new, ss, sa, ds, da| {
                let b = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da)
                    .old_layout(old)
                    .new_layout(new)
                    .image(image)
                    .subresource_range(range(mip, count))];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            };
            use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
            let layers = |mip| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 };
            barrier(0, mips, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL, S::NONE, A::NONE, S::COPY, A::TRANSFER_WRITE);
            let region = vk::BufferImageCopy::default()
                .image_subresource(layers(0))
                .image_extent(vk::Extent3D { width: n, height: n, depth: n });
            d.cmd_copy_buffer_to_image(cmd, staging.buf, image, L::TRANSFER_DST_OPTIMAL, &[region]);
            for mip in 1..mips {
                barrier(mip - 1, 1, L::TRANSFER_DST_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, S::BLIT | S::COPY, A::TRANSFER_WRITE, S::BLIT, A::TRANSFER_READ);
                let (s0, s1) = ((n >> (mip - 1)).max(1) as i32, (n >> mip).max(1) as i32);
                let blit = vk::ImageBlit::default()
                    .src_subresource(layers(mip - 1))
                    .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: s0, y: s0, z: s0 }])
                    .dst_subresource(layers(mip))
                    .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: s1, y: s1, z: s1 }]);
                d.cmd_blit_image(cmd, image, L::TRANSFER_SRC_OPTIMAL, image, L::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR);
            }
            barrier(mips - 1, 1, L::TRANSFER_DST_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, S::BLIT | S::COPY, A::TRANSFER_WRITE, S::FRAGMENT_SHADER, A::SHADER_READ);
            barrier(0, mips, L::TRANSFER_SRC_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, S::BLIT, A::TRANSFER_READ, S::FRAGMENT_SHADER, A::SHADER_READ);
            d.end_command_buffer(cmd).unwrap();
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(self.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)], vk::Fence::null()).unwrap();
            d.queue_wait_idle(self.queue).unwrap();
            d.destroy_command_pool(pool, None);
            self.destroy_buffer(&staging);
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_3D)
                        .format(format)
                        .subresource_range(range(0, mips)),
                    None,
                )
                .unwrap();
            (image, mem, view)
        }
    }

    /// Volumetric clouds pass: noise volumes, samplers, descriptors, pipeline.
    unsafe fn init_clouds(&mut self, noise: &CloudNoise) {
        unsafe {
            let d = &self.device;
            self.cloud_tex = vec![
                self.upload_volume(clouds::SHAPE as u32, &noise.shape),
                self.upload_volume(clouds::DETAIL as u32, &noise.detail),
                self.upload_volume(clouds::WEATHER as u32, &noise.weather),
            ];
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::REPEAT)
                .max_lod(vk::LOD_CLAMP_NONE);
            self.noise_sampler = d.create_sampler(&si, None).unwrap();
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            self.point_sampler = d.create_sampler(&si, None).unwrap();

            let bindings: Vec<_> = (0..4)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                })
                .collect();
            self.cloud_dsl = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap();
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 4 }];
            self.cloud_dpool = d
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
                .unwrap();
            let dsls = [self.cloud_dsl];
            self.cloud_desc = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.cloud_dpool).set_layouts(&dsls))
                .unwrap()[0];
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                size: std::mem::size_of::<CloudPush>() as u32,
            }];
            self.cloud_layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();
            self.write_cloud_descriptors();

            // Full-screen triangle, no vertex input, no depth, blended over the frame
            // (premultiplied alpha: the shader also dims what is behind, for the shadows).
            let load = |bytes: &[u8]| {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap()
            };
            let vs = load(include_bytes!(concat!(env!("OUT_DIR"), "/clouds.vert.spv")));
            let fs = load(include_bytes!(concat!(env!("OUT_DIR"), "/clouds.frag.spv")));
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default();
            let cba = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let cfmt = [self.sc.format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&cfmt);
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
                .layout(self.cloud_layout)
                .push_next(&mut rendering);
            self.pipeline_clouds = d
                .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
                .map_err(|e| e.1)
                .unwrap()[0];
            d.destroy_shader_module(vs, None);
            d.destroy_shader_module(fs, None);
        }
    }

    /// Point the clouds pass at the current depth image (again after a resize).
    unsafe fn write_cloud_descriptors(&self) {
        unsafe {
            let info = |sampler, view, layout| [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: layout }];
            let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let infos = [
                info(self.point_sampler, self.sc.depth_view, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                info(self.noise_sampler, self.cloud_tex[0].2, ro),
                info(self.noise_sampler, self.cloud_tex[1].2, ro),
                info(self.noise_sampler, self.cloud_tex[2].2, ro),
            ];
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(b, i)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.cloud_desc)
                        .dst_binding(b as u32)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(i)
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
        }
    }

    /// Wait until this frame's resources are free again. Must precede `upload`.
    pub fn begin_frame(&mut self) {
        let f = &self.frames[self.frame_idx];
        unsafe { self.device.wait_for_fences(&[f.fence], true, u64::MAX).unwrap() };
    }

    /// Per-draw records + indirect commands: coarse tiles, voxel tiles (tessellated),
    /// shadow-only tiles, then the water draws and the per-cascade shadow draws (subsets
    /// of the same tiles).
    pub fn upload(
        &mut self,
        tiles: &[TileGpu],
        slots: &[u32],
        water: &[u32],
        (n_coarse, n_screen): (usize, usize),
        shadow: &[Vec<u32>; CASCADES],
    ) -> Draws {
        let n = tiles.len().min(MAX_DRAWS);
        let n_coarse = n_coarse.min(n);
        let n_screen = n_screen.min(n);
        let f = &self.frames[self.frame_idx];
        let cmd = |i: usize| vk::DrawIndexedIndirectCommand {
            index_count: mesh::tile_indices_len(),
            instance_count: 1,
            first_index: 0,
            vertex_offset: (slots[i] as usize * TILE_VERTS) as i32,
            first_instance: i as u32, // -> gl_InstanceIndex = per-draw tile record
        };
        let mut w = 0;
        let mut sh = [0u32; CASCADES];
        unsafe {
            std::ptr::copy_nonoverlapping(tiles.as_ptr(), f.tiles.ptr as *mut TileGpu, n);
            let cmds = std::slice::from_raw_parts_mut(
                f.indirect.ptr as *mut vk::DrawIndexedIndirectCommand,
                (INDIRECT_SHADOW + CASCADES) * MAX_DRAWS,
            );
            for i in 0..n {
                cmds[i] = cmd(i);
            }
            for &i in water.iter().filter(|&&i| (i as usize) < n_screen) {
                cmds[INDIRECT_WATER * MAX_DRAWS + w] = cmd(i as usize);
                w += 1;
            }
            for (c, list) in shadow.iter().enumerate() {
                for &i in list.iter().filter(|&&i| (i as usize) < n) {
                    cmds[(INDIRECT_SHADOW + c) * MAX_DRAWS + sh[c] as usize] = cmd(i as usize);
                    sh[c] += 1;
                }
            }
        }
        Draws { coarse: n_coarse as u32, voxel: (n_screen - n_coarse) as u32, water: w as u32, shadow: sh }
    }

    /// This frame's shadow cascades (None: shadows off; the shaders then skip them).
    pub fn upload_shadows(&mut self, ubo: &ShadowUbo) {
        let f = &self.frames[self.frame_idx];
        unsafe { std::ptr::copy_nonoverlapping(ubo, f.shadow_ubo.ptr as *mut ShadowUbo, 1) };
        self.shadow_vp = (ubo.params[3] > 0.5).then_some(ubo.light_vp);
    }

    /// Record, submit and present. Returns the path written if a capture was taken.
    pub fn end_frame(&mut self, push: &Push, cloud: &CloudPush, draws: Draws, capture: Option<&Path>) -> Option<PathBuf> {
        if self.needs_resize {
            return None;
        }
        let fi = self.frame_idx;
        let (cmd, sem, fence, desc, indirect, tree_inst, rock_inst) = {
            let f = &self.frames[fi];
            (f.cmd, f.image_available, f.fence, f.desc, f.indirect.buf, f.trees.buf, f.rocks.buf)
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

            self.record_shadows(cmd, desc, indirect, tree_inst, rock_inst, push, &draws);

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
                    .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS | vk::PipelineStageFlags2::FRAGMENT_SHADER) // + last frame's clouds pass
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
                .store_op(vk::AttachmentStoreOp::STORE) // read by the clouds pass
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
            // Sky first (covers the whole screen, no depth), then the terrain (plain +
            // tessellated) in two indirect draws, trees and rocks (one instanced draw per
            // kind × LOD); then the water, in a second pass that reads copies of all that.
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_sky);
            // The sky reads the haze from the frame uniforms.
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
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
            draw(self.pipeline, 0, draws.coarse);
            draw(self.pipeline_tess.unwrap_or(self.pipeline), draws.coarse, draws.voxel);
            if !self.tree_draws.is_empty() {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_tree);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[self.tree_vb.buf, tree_inst], &[0, 0]);
                d.cmd_bind_index_buffer(cmd, self.tree_ib.buf, 0, vk::IndexType::UINT32);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                for b in self.tree_draws.iter().filter(|b| b.screen) {
                    let (first_index, index_count, vertex_offset) = self.tree_meshes[b.species as usize][b.lod as usize];
                    d.cmd_draw_indexed(cmd, index_count, b.count, first_index, vertex_offset, b.first);
                }
            }
            if !self.rock_draws.is_empty() {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_rock);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[self.rock_vb.buf, rock_inst], &[0, 0]);
                d.cmd_bind_index_buffer(cmd, self.rock_ib.buf, 0, vk::IndexType::UINT32);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                for b in self.rock_draws.iter().filter(|b| b.screen) {
                    let (first_index, index_count, vertex_offset) = self.rock_lods[b.lod as usize];
                    d.cmd_draw_indexed(cmd, index_count, b.count, first_index, vertex_offset, b.first);
                }
            }
            d.cmd_end_rendering(cmd);

            if draws.water > 0 {
                // Water: copy the terrain colour and depth, then shade the sea on top with
                // both copies as inputs.
                use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
                let to_copy = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
                        .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
                        .dst_stage_mask(S::COPY)
                        .dst_access_mask(A::TRANSFER_READ)
                        .old_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(L::TRANSFER_SRC_OPTIMAL)
                        .image(image)
                        .subresource_range(color_range()),
                    // Previous frame's water pass may still be reading it.
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::FRAGMENT_SHADER)
                        .dst_stage_mask(S::COPY)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .old_layout(L::UNDEFINED)
                        .new_layout(L::TRANSFER_DST_OPTIMAL)
                        .image(self.sc.scene_image)
                        .subresource_range(color_range()),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::LATE_FRAGMENT_TESTS)
                        .src_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .dst_stage_mask(S::COPY)
                        .dst_access_mask(A::TRANSFER_READ)
                        .old_layout(L::DEPTH_ATTACHMENT_OPTIMAL)
                        .new_layout(L::TRANSFER_SRC_OPTIMAL)
                        .image(self.sc.depth_image)
                        .subresource_range(depth_range()),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::FRAGMENT_SHADER)
                        .dst_stage_mask(S::COPY)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .old_layout(L::UNDEFINED)
                        .new_layout(L::TRANSFER_DST_OPTIMAL)
                        .image(self.sc.scene_depth)
                        .subresource_range(depth_range()),
                ];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_copy));
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let region = vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D { width: self.sc.extent.width, height: self.sc.extent.height, depth: 1 });
                d.cmd_copy_image(cmd, image, L::TRANSFER_SRC_OPTIMAL, self.sc.scene_image, L::TRANSFER_DST_OPTIMAL, &[region]);
                let depth_layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, ..layers };
                let depth_region = region.src_subresource(depth_layers).dst_subresource(depth_layers);
                d.cmd_copy_image(
                    cmd,
                    self.sc.depth_image,
                    L::TRANSFER_SRC_OPTIMAL,
                    self.sc.scene_depth,
                    L::TRANSFER_DST_OPTIMAL,
                    &[depth_region],
                );
                let after_copy = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::COPY)
                        .src_access_mask(A::TRANSFER_READ)
                        .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(A::COLOR_ATTACHMENT_WRITE)
                        .old_layout(L::TRANSFER_SRC_OPTIMAL)
                        .new_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                        .image(image)
                        .subresource_range(color_range()),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::COPY)
                        .src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::FRAGMENT_SHADER)
                        .dst_access_mask(A::SHADER_SAMPLED_READ)
                        .old_layout(L::TRANSFER_DST_OPTIMAL)
                        .new_layout(L::SHADER_READ_ONLY_OPTIMAL)
                        .image(self.sc.scene_image)
                        .subresource_range(color_range()),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::COPY)
                        .src_access_mask(A::TRANSFER_READ)
                        .dst_stage_mask(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS)
                        .dst_access_mask(A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .old_layout(L::TRANSFER_SRC_OPTIMAL)
                        .new_layout(L::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(self.sc.depth_image)
                        .subresource_range(depth_range()),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::COPY)
                        .src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::FRAGMENT_SHADER)
                        .dst_access_mask(A::SHADER_SAMPLED_READ)
                        .old_layout(L::TRANSFER_DST_OPTIMAL)
                        .new_layout(L::SHADER_READ_ONLY_OPTIMAL)
                        .image(self.sc.scene_depth)
                        .subresource_range(depth_range()),
                ];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&after_copy));
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(self.sc.views[image_index as usize])
                    .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let depth = vk::RenderingAttachmentInfo::default()
                    .image_view(self.sc.depth_view)
                    .image_layout(L::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE); // read by the clouds pass
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color).depth_attachment(&depth),
                );
                draw(self.pipeline_water, (INDIRECT_WATER * MAX_DRAWS) as u32, draws.water);
                d.cmd_end_rendering(cmd);
            }

            // Volumetric clouds over the finished frame: reads the depth (terrain, trees,
            // rocks, water), blends the clouds and their shadows into the swapchain image.
            {
                let to_read = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                    .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                    .image(self.sc.depth_image)
                    .subresource_range(depth_range())];
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read).memory_barriers(&mb));
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(self.sc.views[image_index as usize])
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_clouds);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.cloud_layout, 0, &[self.cloud_desc], &[]);
                let cbytes = std::slice::from_raw_parts(cloud as *const CloudPush as *const u8, std::mem::size_of::<CloudPush>());
                d.cmd_push_constants(cmd, self.cloud_layout, vk::ShaderStageFlags::FRAGMENT, 0, cbytes);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
            }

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

    /// Render the shadow cascades (terrain tiles culled per cascade, trees up to each
    /// cascade's reach), then make the map readable by the fragment shaders.
    unsafe fn record_shadows(
        &self,
        cmd: vk::CommandBuffer,
        desc: vk::DescriptorSet,
        indirect: vk::Buffer,
        tree_inst: vk::Buffer,
        rock_inst: vk::Buffer,
        push: &Push,
        draws: &Draws,
    ) {
        unsafe {
            let d = &self.device;
            let all = vk::ImageSubresourceRange { layer_count: CASCADES as u32, ..depth_range() };
            // Previous frames may still sample the map: wait for their fragment shaders.
            let pre = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .image(self.shadow.image)
                .subresource_range(all)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&pre));
            let extent = vk::Extent2D { width: MAP_SIZE, height: MAP_SIZE };
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
            let stride = std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32;
            for c in 0..CASCADES {
                let depth = vk::RenderingAttachmentInfo::default()
                    .image_view(self.shadow.layers[c])
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&depth));
                let Some(vp) = &self.shadow_vp else {
                    d.cmd_end_rendering(cmd);
                    continue;
                };
                d.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport { x: 0.0, y: 0.0, width: MAP_SIZE as f32, height: MAP_SIZE as f32, min_depth: 0.0, max_depth: 1.0 }],
                );
                d.cmd_set_scissor(cmd, 0, &[area]);
                let p = Push { view_proj: vp[c], ..*push };
                let bytes = std::slice::from_raw_parts(&p as *const Push as *const u8, std::mem::size_of::<Push>());
                let count = draws.shadow[c];
                if count > 0 {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow.terrain);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                    d.cmd_bind_vertex_buffers(cmd, 0, &[self.arena.buf], &[0]);
                    d.cmd_bind_index_buffer(cmd, self.index_buf.buf, 0, vk::IndexType::UINT16);
                    d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                    let base = ((INDIRECT_SHADOW + c) * MAX_DRAWS) as u64 * stride as u64;
                    if self.mdi {
                        d.cmd_draw_indexed_indirect(cmd, indirect, base, count, stride);
                    } else {
                        for i in 0..count {
                            d.cmd_draw_indexed_indirect(cmd, indirect, base + (i * stride) as u64, 1, stride);
                        }
                    }
                }
                if self.tree_draws.iter().any(|b| b.cascade[c] > 0) {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow.tree);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                    d.cmd_bind_vertex_buffers(cmd, 0, &[self.tree_vb.buf, tree_inst], &[0, 0]);
                    d.cmd_bind_index_buffer(cmd, self.tree_ib.buf, 0, vk::IndexType::UINT32);
                    d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                    for b in self.tree_draws.iter().filter(|b| b.cascade[c] > 0) {
                        let (first_index, index_count, vertex_offset) = self.tree_meshes[b.species as usize][b.lod as usize];
                        d.cmd_draw_indexed(cmd, index_count, b.cascade[c], first_index, vertex_offset, b.first);
                    }
                }
                if self.rock_draws.iter().any(|b| b.cascade[c] > 0) {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow.rock);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                    d.cmd_bind_vertex_buffers(cmd, 0, &[self.rock_vb.buf, rock_inst], &[0, 0]);
                    d.cmd_bind_index_buffer(cmd, self.rock_ib.buf, 0, vk::IndexType::UINT32);
                    d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                    for b in self.rock_draws.iter().filter(|b| b.cascade[c] > 0) {
                        let (first_index, index_count, vertex_offset) = self.rock_lods[b.lod as usize];
                        d.cmd_draw_indexed(cmd, index_count, b.cascade[c], first_index, vertex_offset, b.first);
                    }
                }
                d.cmd_end_rendering(cmd);
            }
            let post = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(self.shadow.image)
                .subresource_range(all)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&post));
        }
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
                self.destroy_buffer(&f.trees);
                self.destroy_buffer(&f.shadow_ubo);
                self.destroy_buffer(&f.rocks);
            }
            let s = &self.shadow;
            for &v in s.layers.iter().chain([&s.array]) {
                self.device.destroy_image_view(v, None);
            }
            self.device.destroy_image(s.image, None);
            self.device.free_memory(s.mem, None);
            self.device.destroy_sampler(s.cmp_sampler, None);
            self.device.destroy_sampler(s.raw_sampler, None);
            self.device.destroy_pipeline(s.terrain, None);
            self.device.destroy_pipeline(s.tree, None);
            self.device.destroy_pipeline(s.rock, None);
            for &(img, mem, view) in &self.textures {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(img, None);
                self.device.free_memory(mem, None);
            }
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_sampler(self.scene_sampler, None);
            if let Some((b, _)) = &self.capture_buf {
                self.destroy_buffer(b);
            }
            self.destroy_buffer(&self.index_buf);
            self.destroy_buffer(&self.arena);
            self.destroy_buffer(&self.tree_vb);
            self.destroy_buffer(&self.tree_ib);
            self.device.destroy_pipeline(self.pipeline_tree, None);
            self.destroy_buffer(&self.rock_vb);
            self.destroy_buffer(&self.rock_ib);
            self.device.destroy_pipeline(self.pipeline_rock, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline(self.pipeline_water, None);
            self.device.destroy_pipeline(self.pipeline_sky, None);
            if let Some(p) = self.pipeline_tess {
                self.device.destroy_pipeline(p, None);
            }

            self.device.destroy_pipeline(self.pipeline_clouds, None);
            self.device.destroy_pipeline_layout(self.cloud_layout, None);
            self.device.destroy_descriptor_pool(self.cloud_dpool, None);
            self.device.destroy_descriptor_set_layout(self.cloud_dsl, None);
            for &(img, mem, view) in &self.cloud_tex {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(img, None);
                self.device.free_memory(mem, None);
            }
            self.device.destroy_sampler(self.noise_sampler, None);
            self.device.destroy_sampler(self.point_sampler, None);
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
