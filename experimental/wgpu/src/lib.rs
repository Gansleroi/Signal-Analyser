//! Offscreen RGBA8 renderer. The owner calls all functions on the Qt GUI thread.
use std::{panic::catch_unwind, ptr};
use wgpu::*;

struct Target {
    size: Extent3d,
    color: Texture,
    read: Buffer,
}
struct Renderer {
    device: Device,
    queue: Queue,
    vertices: Buffer,
    fill: RenderPipeline,
    line: RenderPipeline,
    target: Option<Target>,
}
const MAX_POINTS: u32 = 16384;
impl Renderer {
    async fn new() -> Option<Self> {
        let adapter = Instance::default()
            .request_adapter(&RequestAdapterOptions::default())
            .await?;
        eprintln!("wgpu: {:?}", adapter.get_info());
        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    required_limits: Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                    ..Default::default()
                },
                None,
            )
            .await
            .ok()?;
        let vertices = device.create_buffer(&BufferDescriptor {
            label: None,
            size: MAX_POINTS as u64 * 4 * 12,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(include_wgsl!("spectrum.wgsl"));
        let pipeline = |topology| {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: VertexState {
                    module: &module,
                    entry_point: "vs",
                    buffers: &[VertexBufferLayout {
                        array_stride: 12,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attr_array![0=>Float32x2,1=>Unorm8x4],
                    }],
                },
                fragment: Some(FragmentState {
                    module: &module,
                    entry_point: "fs",
                    targets: &[Some(ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: Some(BlendState::ALPHA_BLENDING),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                primitive: PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
            })
        };
        let fill = pipeline(PrimitiveTopology::TriangleStrip);
        let line = pipeline(PrimitiveTopology::LineStrip);
        Some(Self {
            device,
            queue,
            vertices,
            fill,
            line,
            target: None,
        })
    }
    fn draw(&mut self, w: u32, h: u32, n: u32, peak: bool, data: &[u8], out: &mut [u8]) -> bool {
        let size = Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        if self.target.as_ref().map(|t| t.size) != Some(size) {
            let color = self.device.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let read = self.device.create_buffer(&BufferDescriptor {
                label: None,
                size: out.len() as u64,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.target = Some(Target { size, color, read });
        }
        let t = self.target.as_ref().unwrap();
        self.queue.write_buffer(&self.vertices, 0, data);
        let view = t.color.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.set_pipeline(&self.fill);
            pass.draw(0..2 * n, 0..1);
            pass.set_pipeline(&self.line);
            pass.draw(2 * n..3 * n, 0..1);
            if peak {
                pass.draw(3 * n..4 * n, 0..1);
            }
        }
        enc.copy_texture_to_buffer(
            t.color.as_image_copy(),
            ImageCopyBuffer {
                buffer: &t.read,
                layout: ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: None,
                },
            },
            size,
        );
        self.queue.submit([enc.finish()]);
        let slice = t.read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(Maintain::Wait);
        if !matches!(rx.recv(), Ok(Ok(()))) {
            return false;
        }
        out.copy_from_slice(&slice.get_mapped_range());
        t.read.unmap();
        true
    }
}
#[no_mangle]
pub extern "C" fn renderer_create() -> *mut std::ffi::c_void {
    catch_unwind(|| pollster::block_on(Renderer::new()).map(|r| Box::into_raw(Box::new(r)).cast()))
        .ok()
        .flatten()
        .unwrap_or(ptr::null_mut())
}
/// # Safety
/// Live exclusive handle, non-overlapping buffers of 4*n*12 and w*h*4 bytes.
#[no_mangle]
pub unsafe extern "C" fn renderer_draw(
    handle: *mut std::ffi::c_void,
    w: u32,
    h: u32,
    n: u32,
    peak: bool,
    data: *const u8,
    out: *mut u8,
) -> bool {
    if handle.is_null()
        || data.is_null()
        || out.is_null()
        || !(2..=MAX_POINTS).contains(&n)
        || w == 0
        || w % 64 != 0
        || h == 0
        || w > 8192
        || h > 8192
    {
        return false;
    }
    catch_unwind(|| {
        let r = &mut *handle.cast::<Renderer>();
        r.draw(
            w,
            h,
            n,
            peak,
            std::slice::from_raw_parts(data, n as usize * 48),
            std::slice::from_raw_parts_mut(out, w as usize * h as usize * 4),
        )
    })
    .unwrap_or(false)
}
/// # Safety
/// Pass a live renderer handle once, with no pending draws.
#[no_mangle]
pub unsafe extern "C" fn renderer_free(handle: *mut std::ffi::c_void) {
    let _ = catch_unwind(|| drop(Box::from_raw(handle.cast::<Renderer>())));
}
