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
/// Aerial-perspective volume size (screen directions × distance slices, shaders/ap.glsl).
const AP_W: u32 = 192;
const AP_H: u32 = 108;
const AP_D: u32 = 128;
/// Sea-level sky radiance table (shaders/sky_lut.glsl).
const SKY_LUT: (u32, u32, u32) = (32, 64, 64);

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
    pub temporal: [f32; 4], // x frame index of the clouds' 1-in-16 march (set by `end_frame`)
}

/// Push constants of the cloud reconstruction (shaders/clouds_resolve.comp).
#[repr(C)]
#[derive(Clone, Copy)]
struct ResolvePush {
    right: [f32; 4],
    up: [f32; 4],
    fwd: [f32; 4],
    mv: [f32; 4], // xyz camera motion since the previous frame, w wind time step
    prev_right: [f32; 4], // w frame index
    prev_up: [f32; 4],    // w history usable
    prev_fwd: [f32; 4],
    wind: [f32; 4],
}
/// Cloud wind (m/s, planet frame), as in shaders/clouds_lib.glsl.
const WIND: [f32; 3] = [11.0, 1.5, 5.0];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Terrain,
    Water,
    Sky,
    /// Depth prepass of opaque geometry: depth only (no colour writes).
    Prepass,
    /// Shading pass after the prepass: depth EQUAL, no depth writes.
    Shade,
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
    /// GPU timestamps around each pass (profiling).
    queries: vk::QueryPool,
    queried: bool,
}

/// Timestamps per frame: start, shadows, sky, terrain, tessellated terrain, trees, rocks, water, clouds.
pub const TIMESTAMPS: u32 = 13;
pub const PASS_NAMES: [&str; 8] = ["shadows", "-", "prepass", "terrain", "trees", "rocks+sky", "water", "clouds"];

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
    /// Min / max depth pyramid per cascade (shaders/shadow_minmax.comp): image, the
    /// sampled view (all levels) and one storage view per level, and its build pass.
    minmax: (vk::Image, vk::DeviceMemory, vk::ImageView),
    minmax_levels: Vec<vk::ImageView>,
    mm_dsl: vk::DescriptorSetLayout,
    mm_pool: vk::DescriptorPool,
    mm_set: vk::DescriptorSet,
    mm_layout: vk::PipelineLayout,
    mm_pipeline: vk::Pipeline,
}
/// Levels of the shadow min / max pyramid (512² down to 1²).
const MINMAX_LEVELS: u32 = 10;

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
    /// Clouds: this frame's 1-in-16 samples (light + opacity, distance) and the
    /// full-resolution layer, twice (previous / current, alternating).
    cloud_cur: [(vk::Image, vk::DeviceMemory, vk::ImageView); 2],
    cloud_hist: [(vk::Image, vk::DeviceMemory, vk::ImageView); 4],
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
    /// Depth prepass pipelines: terrain (plain, tessellated), trees, rocks.
    pre_terrain: vk::Pipeline,
    pre_tess: Option<vk::Pipeline>,
    pre_tree: vk::Pipeline,
    pre_rock: vk::Pipeline,
    shadow: ShadowMap,
    /// This frame's cascade matrices (camera-relative -> light clip); None: no shadows.
    shadow_vp: Option<[[[f32; 4]; 4]; CASCADES]>,
    shadow_refresh: u8,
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
    /// ns per timestamp tick.
    ts_period: f64,
    /// Accumulated GPU ms per pass (shadows, opaque, water, clouds) and frame count.
    pub gpu_ms: [f64; 13],
    pub gpu_frames: u32,
    /// Last frame's total GPU ms.
    pub gpu_last_ms: f64,
    capture_buf: Option<(Buffer, u64)>,
    // Volumetric clouds pass.
    cloud_dsl: vk::DescriptorSetLayout,
    cloud_dpool: vk::DescriptorPool,
    /// One per history parity (which full-resolution layer is read, which written).
    cloud_desc: [vk::DescriptorSet; 2],
    cloud_layout: vk::PipelineLayout,
    cloud_resolve_layout: vk::PipelineLayout,
    pipeline_clouds: vk::Pipeline,
    pipeline_cloud_march: vk::Pipeline,
    pipeline_cloud_resolve: vk::Pipeline,
    /// Frames rendered since the cloud history was (re)created; previous camera.
    cloud_frame: u32,
    cloud_hist_fresh: bool,
    cloud_prev: Option<CloudPush>,
    /// Cloud noise volumes: shape, detail, weather.
    cloud_tex: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    /// Aerial-perspective volume (shaders/ap.comp): in-scattering, transmittance.
    ap_img: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    ap_sampler: vk::Sampler,
    ap_dsl: vk::DescriptorSetLayout,
    ap_dpool: vk::DescriptorPool,
    ap_desc: vk::DescriptorSet,
    ap_layout: vk::PipelineLayout,
    pipeline_ap: vk::Pipeline,
    pipeline_sky_lut: vk::Pipeline,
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
                // 18-19: aerial-perspective volume (in-scattering, transmittance), 20: sky
                // radiance table at sea level (water reflections).
                tex(18),
                tex(19),
                tex(20),
                // 21: shadow min / max pyramid.
                tex(21),
            ];
            let dsl = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None)
                .unwrap();
            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: FIF as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 20 * FIF as u32 },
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
                    cloud_cur: [(vk::Image::null(), vk::DeviceMemory::null(), vk::ImageView::null()); 2],
                    cloud_hist: [(vk::Image::null(), vk::DeviceMemory::null(), vk::ImageView::null()); 4],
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
                pre_terrain: vk::Pipeline::null(),
                pre_tess: None,
                pre_tree: vk::Pipeline::null(),
                pre_rock: vk::Pipeline::null(),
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
                    minmax: (vk::Image::null(), vk::DeviceMemory::null(), vk::ImageView::null()),
                    minmax_levels: vec![],
                    mm_dsl: vk::DescriptorSetLayout::null(),
                    mm_pool: vk::DescriptorPool::null(),
                    mm_set: vk::DescriptorSet::null(),
                    mm_layout: vk::PipelineLayout::null(),
                    mm_pipeline: vk::Pipeline::null(),
                },
                shadow_vp: None,
                shadow_refresh: (1 << CASCADES) - 1,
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
                ts_period: props.limits.timestamp_period as f64,
                gpu_ms: [0.0; 13],
                gpu_frames: 0,
                gpu_last_ms: 0.0,
                capture_buf: None,
                cloud_dsl: vk::DescriptorSetLayout::null(),
                cloud_dpool: vk::DescriptorPool::null(),
                cloud_desc: [vk::DescriptorSet::null(); 2],
                cloud_layout: vk::PipelineLayout::null(),
                cloud_resolve_layout: vk::PipelineLayout::null(),
                pipeline_clouds: vk::Pipeline::null(),
                pipeline_cloud_march: vk::Pipeline::null(),
                pipeline_cloud_resolve: vk::Pipeline::null(),
                cloud_frame: 0,
                cloud_hist_fresh: true,
                cloud_prev: None,
                cloud_tex: vec![],
                ap_img: vec![],
                ap_sampler: vk::Sampler::null(),
                ap_dsl: vk::DescriptorSetLayout::null(),
                ap_dpool: vk::DescriptorPool::null(),
                ap_desc: vk::DescriptorSet::null(),
                ap_layout: vk::PipelineLayout::null(),
                pipeline_ap: vk::Pipeline::null(),
                pipeline_sky_lut: vk::Pipeline::null(),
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
                Kind::Shade,
                false,
            );
            gpu.pre_terrain = gpu.build_pipeline(vs, &[], None, &stride, &coarse_attrs, Kind::Prepass, false);
            // Real displacement on voxel tiles: tessellation control + evaluation stages.
            if tess {
                let tcs = (
                    &include_bytes!(concat!(env!("OUT_DIR"), "/terrain.tesc.spv"))[..],
                    &include_bytes!(concat!(env!("OUT_DIR"), "/terrain.tese.spv"))[..],
                );
                gpu.pipeline_tess = Some(gpu.build_pipeline(
                    vs,
                    include_bytes!(concat!(env!("OUT_DIR"), "/terrain.frag.spv")),
                    Some(tcs),
                    &stride,
                    &coarse_attrs,
                    if wire { Kind::Terrain } else { Kind::Shade },
                    wire,
                ));
                if !wire {
                    gpu.pre_tess = Some(gpu.build_pipeline(vs, &[], Some(tcs), &stride, &coarse_attrs, Kind::Prepass, false));
                }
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
                Kind::Shade,
                false,
            );
            gpu.pre_rock = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/rock.vert.spv")),
                &[],
                None,
                &rock_bindings,
                &rock_attrs,
                Kind::Prepass,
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
                Kind::Shade,
                false,
            );
            gpu.pre_tree = gpu.build_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/tree.vert.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/tree_depth.frag.spv")),
                None,
                &tree_bindings,
                &tree_attrs,
                Kind::Prepass,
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

            gpu.init_ap();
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
                let mm = [vk::DescriptorImageInfo {
                    sampler: gpu.shadow.raw_sampler,
                    image_view: gpu.shadow.minmax.2,
                    image_layout: vk::ImageLayout::GENERAL,
                }];
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc)
                        .dst_binding(21)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&mm),
                );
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
                let ap: Vec<_> = gpu
                    .ap_img
                    .iter()
                    .map(|i| [vk::DescriptorImageInfo { sampler: gpu.ap_sampler, image_view: i.2, image_layout: vk::ImageLayout::GENERAL }])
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
                let trees = gpu.host_buffer(
                    (trees::MAX_INSTANCES * std::mem::size_of::<TreeInstance>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                );
                let rocks = gpu.host_buffer(
                    (rocks::MAX_INSTANCES * std::mem::size_of::<RockInstance>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                );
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
                    trees,
                    rocks,
                    shadow_ubo,
                    desc,
                    queries,
                    queried: false,
                });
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
            // Cloud layers: 1-in-16 samples (one per 4×4 block) and full resolution.
            let blocks = vk::Extent2D { width: extent.width.div_ceil(4), height: extent.height.div_ceil(4) };
            let storage = |format, ext| {
                let (img, mem) = self.device_image(format, ext, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED);
                let view = self
                    .device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(color_range()),
                        None,
                    )
                    .unwrap();
                (img, mem, view)
            };
            let (rgba, r) = (vk::Format::R16G16B16A16_SFLOAT, vk::Format::R32_SFLOAT);
            let cloud_cur = [storage(rgba, blocks), storage(vk::Format::R32G32_SFLOAT, blocks)];
            let cloud_hist = [storage(rgba, extent), storage(r, extent), storage(rgba, extent), storage(r, extent)];
            self.cloud_hist_fresh = true;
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
                cloud_cur,
                cloud_hist,
            };
            if self.cloud_desc[0] != vk::DescriptorSet::null() {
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
            for &(img, mem, view) in self.sc.cloud_cur.iter().chain(self.sc.cloud_hist.iter()) {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(img, None);
                self.device.free_memory(mem, None);
            }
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
            // Min / max pyramid: RG32F, 512² × cascades, 10 levels, kept in GENERAL.
            let (mm_img, mm_mem) = self.device_image_ci(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R32G32_SFLOAT)
                    .extent(vk::Extent3D { width: MAP_SIZE / 4, height: MAP_SIZE / 4, depth: 1 })
                    .mip_levels(MINMAX_LEVELS)
                    .array_layers(CASCADES as u32)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED),
            );
            let mm_view = |base: u32, count: u32| {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(mm_img)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(vk::Format::R32G32_SFLOAT)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: base,
                            level_count: count,
                            base_array_layer: 0,
                            layer_count: CASCADES as u32,
                        }),
                    None,
                )
                .unwrap()
            };
            let minmax = (mm_img, mm_mem, mm_view(0, MINMAX_LEVELS));
            let minmax_levels: Vec<_> = (0..MINMAX_LEVELS).map(|l| mm_view(l, 1)).collect();
            let mm_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(MINMAX_LEVELS)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let mm_dsl = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&mm_bindings), None).unwrap();
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 1 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: MINMAX_LEVELS },
            ];
            let mm_pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).unwrap();
            let dsls = [mm_dsl];
            let mm_set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(mm_pool).set_layouts(&dsls)).unwrap()[0];
            let depth_info = [vk::DescriptorImageInfo { sampler: raw_sampler, image_view: array, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
            let level_info: Vec<_> = minmax_levels
                .iter()
                .map(|&v| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: vk::ImageLayout::GENERAL })
                .collect();
            d.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(mm_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&depth_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(mm_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&level_info),
                ],
                &[],
            );
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 8 }];
            let mm_layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();
            let code = ash::util::read_spv(&mut std::io::Cursor::new(&include_bytes!(concat!(env!("OUT_DIR"), "/shadow_minmax.comp.spv"))[..])).unwrap();
            let cs = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let ci = vk::ComputePipelineCreateInfo::default()
                .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs).name(c"main"))
                .layout(mm_layout);
            let mm_pipeline = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1).unwrap()[0];
            d.destroy_shader_module(cs, None);
            self.shadow = ShadowMap {
                image,
                mem,
                layers,
                array,
                cmp_sampler,
                raw_sampler,
                minmax,
                minmax_levels,
                mm_dsl,
                mm_pool,
                mm_set,
                mm_layout,
                mm_pipeline,
                ..self.shadow
            };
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
        let prepass = kind == Kind::Prepass;
        let shade = kind == Kind::Shade;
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
                // The sky goes last, only where nothing was drawn (depth still at the
                // cleared 0 = infinity): it is never shaded under the terrain.
                // The shading pass of prepassed geometry only shades the surface the
                // prepass kept.
                .depth_test_enable(true)
                .depth_write_enable(!sky && !shade)
                .depth_compare_op(if sky || shade { vk::CompareOp::EQUAL } else { vk::CompareOp::GREATER }); // reversed Z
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
    /// Aerial-perspective volume: two RGBA16F 3D images written by a compute pass at
    /// the start of every frame, read (linear filtering) by every shaded surface.
    unsafe fn init_ap(&mut self) {
        unsafe {
            let d = &self.device;
            // Volume (in-scattering, transmittance), then the sea-level sky table.
            for extent in [(AP_W, AP_H, AP_D), (AP_W, AP_H, AP_D), SKY_LUT] {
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
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            self.ap_sampler = d.create_sampler(&si, None).unwrap();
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
                size: std::mem::size_of::<CloudPush>() as u32,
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
            self.pipeline_sky_lut = compute(include_bytes!(concat!(env!("OUT_DIR"), "/sky_lut.comp.spv")));
        }
    }

    /// Fill the aerial-perspective volume for this frame's camera.
    unsafe fn record_ap(&self, cmd: vk::CommandBuffer, cloud: &CloudPush) {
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
            let bytes = std::slice::from_raw_parts(cloud as *const CloudPush as *const u8, std::mem::size_of::<CloudPush>());
            d.cmd_push_constants(cmd, self.ap_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(cmd, AP_W.div_ceil(8), AP_H.div_ceil(8), 1);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_sky_lut);
            d.cmd_dispatch(cmd, SKY_LUT.0.div_ceil(4), SKY_LUT.1.div_ceil(4), SKY_LUT.2.div_ceil(4));
            barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::ImageLayout::GENERAL,
            );
        }
    }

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

            // 0 depth, 1-3 noise, 4-5 aerial perspective, 6/9 previous layer (light,
            // distance), 7/8 this frame's samples, 10/11 samples (storage), 12/13 layer
            // being written (storage), 14 this frame's layer (composite).
            let storage_b = [10u32, 11, 12, 13];
            let bindings: Vec<_> = (0..15)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(if storage_b.contains(&b) {
                            vk::DescriptorType::STORAGE_IMAGE
                        } else {
                            vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        })
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            self.cloud_dsl = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap();
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 22 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 8 },
            ];
            self.cloud_dpool = d
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None)
                .unwrap();
            let dsls = [self.cloud_dsl, self.cloud_dsl];
            let sets = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.cloud_dpool).set_layouts(&dsls))
                .unwrap();
            self.cloud_desc = [sets[0], sets[1]];
            let dsls = [self.cloud_dsl];
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<CloudPush>() as u32,
            }];
            self.cloud_layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<ResolvePush>() as u32,
            }];
            self.cloud_resolve_layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();
            let compute = |bytes: &[u8], layout| {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
                let cs = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
                let ci = vk::ComputePipelineCreateInfo::default()
                    .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs).name(c"main"))
                    .layout(layout);
                let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1).unwrap()[0];
                d.destroy_shader_module(cs, None);
                p
            };
            self.pipeline_cloud_march = compute(include_bytes!(concat!(env!("OUT_DIR"), "/clouds_march.comp.spv")), self.cloud_layout);
            self.pipeline_cloud_resolve =
                compute(include_bytes!(concat!(env!("OUT_DIR"), "/clouds_resolve.comp.spv")), self.cloud_resolve_layout);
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
            let g = vk::ImageLayout::GENERAL;
            let (cur, hist) = (&self.sc.cloud_cur, &self.sc.cloud_hist);
            for (k, &set) in self.cloud_desc.iter().enumerate() {
                // Parity k reads layer k (hist[2k], hist[2k+1]) and writes the other one.
                let (rd, wr) = (2 * k, 2 * (1 - k));
                let infos = [
                    (0, info(self.point_sampler, self.sc.depth_view, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)),
                    (1, info(self.noise_sampler, self.cloud_tex[0].2, ro)),
                    (2, info(self.noise_sampler, self.cloud_tex[1].2, ro)),
                    (3, info(self.noise_sampler, self.cloud_tex[2].2, ro)),
                    (4, info(self.ap_sampler, self.ap_img[0].2, g)),
                    (5, info(self.ap_sampler, self.ap_img[1].2, g)),
                    (6, info(self.ap_sampler, hist[rd].2, g)),
                    (7, info(self.point_sampler, cur[0].2, g)),
                    (8, info(self.point_sampler, cur[1].2, g)),
                    (9, info(self.point_sampler, hist[rd + 1].2, g)),
                    (10, info(vk::Sampler::null(), cur[0].2, g)),
                    (11, info(vk::Sampler::null(), cur[1].2, g)),
                    (12, info(vk::Sampler::null(), hist[wr].2, g)),
                    (13, info(vk::Sampler::null(), hist[wr + 1].2, g)),
                    (14, info(self.point_sampler, hist[wr].2, g)),
                ];
                let writes: Vec<_> = infos
                    .iter()
                    .map(|(b, i)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(*b)
                            .descriptor_type(if (10..=13).contains(b) {
                                vk::DescriptorType::STORAGE_IMAGE
                            } else {
                                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                            })
                            .image_info(i)
                    })
                    .collect();
                self.device.update_descriptor_sets(&writes, &[]);
            }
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
                for i in 0..8 {
                    self.gpu_ms[i] += ms(i, i + 1);
                }
                // Shadow cascades: 9 = after the aerial-perspective volume, 10.. after each cascade.
                self.gpu_ms[8] += ms(0, 9);
                for c in 0..3 {
                    self.gpu_ms[9 + c] += ms(9 + c, 10 + c);
                }
                self.gpu_ms[12] += ms(12, 1);
                self.gpu_last_ms = ms(0, 8);
                self.gpu_frames += 1;
            }
        }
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
    /// `refresh`: bit mask of the cascades rendered this frame (the others keep their
    /// content from an earlier frame; `ubo` holds the matrices they were rendered with).
    pub fn upload_shadows(&mut self, ubo: &ShadowUbo, refresh: u8) {
        let f = &self.frames[self.frame_idx];
        unsafe { std::ptr::copy_nonoverlapping(ubo, f.shadow_ubo.ptr as *mut ShadowUbo, 1) };
        self.shadow_vp = (ubo.params[3] > 0.5).then_some(ubo.light_vp);
        self.shadow_refresh = refresh;
    }

    /// Record, submit and present. Returns the path written if a capture was taken.
    pub fn end_frame(&mut self, push: &Push, cloud: &CloudPush, draws: Draws, capture: Option<&Path>) -> Option<PathBuf> {
        if self.needs_resize {
            return None;
        }
        let fi = self.frame_idx;
        let (cmd, sem, fence, desc, indirect, tree_inst, rock_inst, qp) = {
            let f = &self.frames[fi];
            (f.cmd, f.image_available, f.fence, f.desc, f.indirect.buf, f.trees.buf, f.rocks.buf, f.queries)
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
            self.record_ap(cmd, cloud);
            ts(9);

            self.record_shadows(cmd, desc, indirect, tree_inst, rock_inst, push, &draws, qp);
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
            ts(2);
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
            let trees = |pipe| {
                if self.tree_draws.is_empty() {
                    return;
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[self.tree_vb.buf, tree_inst], &[0, 0]);
                d.cmd_bind_index_buffer(cmd, self.tree_ib.buf, 0, vk::IndexType::UINT32);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                for b in self.tree_draws.iter().filter(|b| b.screen) {
                    let (first_index, index_count, vertex_offset) = self.tree_meshes[b.species as usize][b.lod as usize];
                    d.cmd_draw_indexed(cmd, index_count, b.count, first_index, vertex_offset, b.first);
                }
            };
            let rocks = |pipe| {
                if self.rock_draws.is_empty() {
                    return;
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[self.rock_vb.buf, rock_inst], &[0, 0]);
                d.cmd_bind_index_buffer(cmd, self.rock_ib.buf, 0, vk::IndexType::UINT32);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
                for b in self.rock_draws.iter().filter(|b| b.screen) {
                    let (first_index, index_count, vertex_offset) = self.rock_lods[b.lod as usize];
                    d.cmd_draw_indexed(cmd, index_count, b.count, first_index, vertex_offset, b.first);
                }
            };
            // Depth prepass: the visible surface of every opaque thing, depth only; the
            // shading pass then runs each pixel's (expensive) shader exactly once.
            draw(self.pre_terrain, 0, draws.coarse);
            draw(self.pre_tess.unwrap_or(self.pre_terrain), draws.coarse, draws.voxel);
            trees(self.pre_tree);
            rocks(self.pre_rock);
            ts(3);
            draw(self.pipeline, 0, draws.coarse);
            draw(self.pipeline_tess.unwrap_or(self.pipeline), draws.coarse, draws.voxel);
            ts(4);
            trees(self.pipeline_tree);
            ts(5);
            rocks(self.pipeline_rock);
            // Sky last, where nothing was drawn (depth test EQUAL to the cleared value).
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_sky);
            // The sky reads the haze from the frame uniforms.
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[desc], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL_GRAPHICS, 0, bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
            ts(6);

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
            ts(7);

            // Volumetric clouds over the finished frame: reads the depth (terrain, trees,
            // rocks, water), blends the clouds and their shadows into the swapchain image.
            {
                use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                let k = self.cloud_frame as usize & 1;
                let desc_c = self.cloud_desc[k];
                let mut to_read = vec![vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(S::LATE_FRAGMENT_TESTS)
                    .src_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(S::FRAGMENT_SHADER | S::COMPUTE_SHADER)
                    .dst_access_mask(A::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                    .image(self.sc.depth_image)
                    .subresource_range(depth_range())];
                // Cloud layers live in GENERAL; the samples are rewritten every frame, the
                // full-resolution layers start undefined once after (re)creation.
                let to_general = |img, keep: bool| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER)
                        .src_access_mask(A::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(S::COMPUTE_SHADER)
                        .dst_access_mask(A::SHADER_STORAGE_WRITE | A::SHADER_SAMPLED_READ)
                        .old_layout(if keep { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED })
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(img)
                        .subresource_range(color_range())
                };
                let fresh = self.cloud_hist_fresh;
                for c in &self.sc.cloud_cur {
                    to_read.push(to_general(c.0, false));
                }
                for h in &self.sc.cloud_hist {
                    to_read.push(to_general(h.0, !fresh));
                }
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read).memory_barriers(&mb));

                // March 1 pixel in 16, then rebuild the full-resolution layer.
                let mut cp = *cloud;
                cp.temporal = [(self.cloud_frame & 15) as f32, 0.0, 0.0, 0.0];
                let cbytes = std::slice::from_raw_parts(&cp as *const CloudPush as *const u8, std::mem::size_of::<CloudPush>());
                let stages = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_cloud_march);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.cloud_layout, 0, &[desc_c], &[]);
                d.cmd_push_constants(cmd, self.cloud_layout, stages, 0, cbytes);
                let (w, h) = (self.sc.extent.width, self.sc.extent.height);
                d.cmd_dispatch(cmd, w.div_ceil(4).div_ceil(8), h.div_ceil(4).div_ceil(8), 1);
                let compute_to = |dst: S| {
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(S::COMPUTE_SHADER)
                        .src_access_mask(A::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(dst)
                        .dst_access_mask(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                };
                compute_to(S::COMPUTE_SHADER);
                let prev = self.cloud_prev.unwrap_or(cp);
                let valid = !fresh && self.cloud_prev.is_some();
                let mv = [
                    cp.cam_pos[0] - prev.cam_pos[0],
                    cp.cam_pos[1] - prev.cam_pos[1],
                    cp.cam_pos[2] - prev.cam_pos[2],
                    cp.cam_pos[3] - prev.cam_pos[3],
                ];
                // A jump (preset, other planet): start over.
                let valid = valid && (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]) < 500.0 * 500.0;
                let rp = ResolvePush {
                    right: cp.right,
                    up: cp.up,
                    fwd: cp.fwd,
                    mv,
                    prev_right: [prev.right[0], prev.right[1], prev.right[2], (self.cloud_frame & 15) as f32],
                    prev_up: [prev.up[0], prev.up[1], prev.up[2], valid as u32 as f32],
                    prev_fwd: prev.fwd,
                    wind: [WIND[0], WIND[1], WIND[2], 0.0],
                };
                let rbytes = std::slice::from_raw_parts(&rp as *const ResolvePush as *const u8, std::mem::size_of::<ResolvePush>());
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_cloud_resolve);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.cloud_resolve_layout, 0, &[desc_c], &[]);
                d.cmd_push_constants(cmd, self.cloud_resolve_layout, vk::ShaderStageFlags::COMPUTE, 0, rbytes);
                d.cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), 1);
                compute_to(S::FRAGMENT_SHADER);
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(self.sc.views[image_index as usize])
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_clouds);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.cloud_layout, 0, &[desc_c], &[]);
                d.cmd_push_constants(cmd, self.cloud_layout, stages, 0, cbytes);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
            }
            ts(8);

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
            self.cloud_prev = Some(CloudPush { temporal: [0.0; 4], ..*cloud });
            self.cloud_hist_fresh = false;
            self.cloud_frame = self.cloud_frame.wrapping_add(1);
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
        qp: vk::QueryPool,
    ) {
        unsafe {
            let d = &self.device;
            // Only the cascades due this frame are rendered; the others stay readable.
            let layers: Vec<u32> = (0..CASCADES as u32).filter(|&c| self.shadow_refresh & (1 << c) != 0).collect();
            if layers.is_empty() {
                for c in 0..3 {
                    d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 10 + c);
                }
                return;
            }
            let layer = |c: u32| vk::ImageSubresourceRange { base_array_layer: c, layer_count: 1, ..depth_range() };
            // Previous frames may still sample the map: wait for their fragment shaders.
            let pre: Vec<_> = layers
                .iter()
                .map(|&c| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                        .dst_access_mask(
                            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                        )
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(self.shadow.image)
                        .subresource_range(layer(c))
                })
                .collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&pre));
            let extent = vk::Extent2D { width: MAP_SIZE, height: MAP_SIZE };
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
            let stride = std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32;
            for c in 0..CASCADES {
                if self.shadow_refresh & (1 << c) == 0 {
                    if c < 3 {
                        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 10 + c as u32);
                    }
                    continue;
                }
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
                if c < 3 {
                    d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 10 + c as u32);
                }
            }
            let post: Vec<_> = layers
                .iter()
                .map(|&c| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                        .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(self.shadow.image)
                        .subresource_range(layer(c))
                })
                .collect();
            // The rendered cascades' min / max pyramids (the others keep theirs).
            let mm_all = |c: u32| vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: MINMAX_LEVELS,
                base_array_layer: c,
                layer_count: 1,
            };
            let mm_pre: Vec<_> = layers
                .iter()
                .map(|&c| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(self.shadow.minmax.0)
                        .subresource_range(mm_all(c))
                })
                .collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&post).image_memory_barriers(&mm_pre));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.shadow.mm_pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.shadow.mm_layout, 0, &[self.shadow.mm_set], &[]);
            let step = |dst| {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(dst)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_SAMPLED_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            };
            for lv in 0..MINMAX_LEVELS {
                for &c in &layers {
                    let pc = [c as i32, lv as i32];
                    d.cmd_push_constants(cmd, self.shadow.mm_layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8));
                    let n = (MAP_SIZE / 4) >> lv;
                    d.cmd_dispatch(cmd, n.div_ceil(8), n.div_ceil(8), 1);
                }
                step(if lv + 1 < MINMAX_LEVELS { vk::PipelineStageFlags2::COMPUTE_SHADER } else { vk::PipelineStageFlags2::FRAGMENT_SHADER });
            }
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
            for &v in s.minmax_levels.iter().chain([&s.minmax.2]) {
                self.device.destroy_image_view(v, None);
            }
            self.device.destroy_image(s.minmax.0, None);
            self.device.free_memory(s.minmax.1, None);
            self.device.destroy_pipeline(s.mm_pipeline, None);
            self.device.destroy_pipeline_layout(s.mm_layout, None);
            self.device.destroy_descriptor_pool(s.mm_pool, None);
            self.device.destroy_descriptor_set_layout(s.mm_dsl, None);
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
            for p in [self.pre_terrain, self.pre_tree, self.pre_rock].into_iter().chain(self.pre_tess) {
                self.device.destroy_pipeline(p, None);
            }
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
            self.device.destroy_pipeline(self.pipeline_cloud_march, None);
            self.device.destroy_pipeline(self.pipeline_cloud_resolve, None);
            self.device.destroy_pipeline_layout(self.cloud_layout, None);
            self.device.destroy_pipeline_layout(self.cloud_resolve_layout, None);
            self.device.destroy_descriptor_pool(self.cloud_dpool, None);
            self.device.destroy_descriptor_set_layout(self.cloud_dsl, None);
            for &(img, mem, view) in &self.cloud_tex {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(img, None);
                self.device.free_memory(mem, None);
            }
            self.device.destroy_sampler(self.noise_sampler, None);
            self.device.destroy_pipeline(self.pipeline_ap, None);
            self.device.destroy_pipeline(self.pipeline_sky_lut, None);
            self.device.destroy_pipeline_layout(self.ap_layout, None);
            self.device.destroy_descriptor_pool(self.ap_dpool, None);
            self.device.destroy_descriptor_set_layout(self.ap_dsl, None);
            for &(img, mem, view) in &self.ap_img {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(img, None);
                self.device.free_memory(mem, None);
            }
            self.device.destroy_sampler(self.ap_sampler, None);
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
