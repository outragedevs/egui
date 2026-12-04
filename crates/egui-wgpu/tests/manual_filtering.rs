//! Manual texture filtering (`predictable_texture_filtering`), which `RenderState::create`
//! turns on for CPU adapters, must draw what the hardware sampler draws.

use core::{iter, time::Duration};
use std::sync::mpsc::channel;

use egui_wgpu::{Renderer, RendererOptions, ScreenDescriptor, wgpu};
use epaint::{
    ClippedPrimitive, Color32, ColorImage, ImageDelta, Mesh, Primitive, TextureId,
    emath::{Rect, pos2},
    textures::TextureOptions,
};

const TEXTURE_SIZE: usize = 64;
const TARGET_SIZE: u32 = 96;
const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const WAIT_TIMEOUT: Duration = Duration::from_secs(30);

#[test]
fn cpu_adapters_filter_textures_by_hand() {
    use wgpu::DeviceType::*;
    assert!(egui_wgpu::filters_textures_by_hand(Cpu), "Cpu");
    for other in [IntegratedGpu, DiscreteGpu, VirtualGpu, Other] {
        assert!(!egui_wgpu::filters_textures_by_hand(other), "{other:?}");
    }
}

/// The pipeline compiled with `MANUAL_FILTERING` on has no sampler access at all, which is what
/// spares a CPU adapter the sampler's emulation: the switch is a pipeline-overridable constant,
/// and every `textureSample` sits in the branch taken only while that constant is off. With a
/// uniform switch instead, the pixels would be the same, but the sample instruction would stay
/// in the pipeline WARP compiles.
#[test]
fn only_a_pipeline_constant_lets_the_shader_sample() {
    use naga::{Block, Expression, Handle, Statement, UnaryOperator};

    /// Counts the `textureSample`s in `block`: those in a branch the switch turns off, and the
    /// others.
    fn count(
        block: &Block,
        expressions: &naga::Arena<Expression>,
        switch: Handle<naga::Override>,
        off: bool,
        counts: &mut (usize, usize),
    ) {
        for statement in block {
            match statement {
                Statement::Emit(range) => {
                    for handle in range.clone() {
                        if matches!(expressions[handle], Expression::ImageSample { .. }) {
                            if off {
                                counts.0 += 1;
                            } else {
                                counts.1 += 1;
                            }
                        }
                    }
                }
                Statement::Block(inner) => count(inner, expressions, switch, off, counts),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let is_switch = |e: Handle<Expression>| matches!(expressions[e], Expression::Override(o) if o == switch);
                    let (accept_off, reject_off) = match expressions[*condition] {
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr,
                        } if is_switch(expr) => (true, false),
                        _ if is_switch(*condition) => (false, true),
                        _ => (false, false),
                    };
                    count(accept, expressions, switch, off || accept_off, counts);
                    count(reject, expressions, switch, off || reject_off, counts);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        count(&case.body, expressions, switch, off, counts);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    count(body, expressions, switch, off, counts);
                    count(continuing, expressions, switch, off, counts);
                }
                _ => {}
            }
        }
    }

    let module = naga::front::wgsl::parse_str(include_str!("../src/egui.wgsl")).unwrap();
    let (switch, constant) = module
        .overrides
        .iter()
        .find(|(_, o)| o.name.as_deref() == Some("MANUAL_FILTERING"))
        .expect("MANUAL_FILTERING is a pipeline-overridable constant");
    assert_eq!(
        module.types[constant.ty].inner,
        naga::TypeInner::Scalar(naga::Scalar::BOOL),
        "MANUAL_FILTERING is a bool"
    );
    let functions = module
        .functions
        .iter()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter().map(|e| &e.function));
    let mut counts = (0, 0);
    for function in functions {
        count(
            &function.body,
            &function.expressions,
            switch,
            false,
            &mut counts,
        );
    }
    assert!(
        counts.0 > 0,
        "the shader samples while MANUAL_FILTERING is off"
    );
    assert_eq!(
        counts.1, 0,
        "textureSample outside the branch MANUAL_FILTERING turns off"
    );
}

#[test]
fn manual_filtering_matches_hardware_within_one_level() {
    let Some((_, _, device, queue)) = gpu() else {
        return;
    };
    let hardware = render(&device, &queue, false);
    let manual = render(&device, &queue, true);
    assert_eq!(hardware.len(), manual.len(), "image sizes");
    // Something was drawn: the same channel differs between some pixel and the next one.
    assert!(hardware.windows(8).any(|w| w[0] != w[4]), "nothing drawn");
    let max = iter::zip(&hardware, &manual)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(max <= 1, "largest channel difference {max}");
}

#[test]
fn render_state_filters_by_hand_exactly_on_cpu_adapters() {
    let Some((instance, adapter, device, queue)) = gpu() else {
        return;
    };
    let device_type = adapter.get_info().device_type;
    let config = egui_wgpu::WgpuConfiguration {
        wgpu_setup: egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting {
            instance: instance.clone(),
            adapter,
            device,
            queue,
        }),
        ..Default::default()
    };
    let state = pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        &instance,
        None,
        RendererOptions::default(),
    ))
    .unwrap();
    assert_eq!(
        state
            .renderer
            .read()
            .options()
            .predictable_texture_filtering,
        egui_wgpu::filters_textures_by_hand(device_type),
        "{device_type:?}"
    );
}

/// The first adapter wgpu offers (`WGPU_ADAPTER_NAME` picks one by name), or `None` with a
/// message when the machine has none, so the GPU tests skip instead of failing.
#[expect(clippy::print_stderr, reason = "says why the test is skipped")]
#[expect(
    clippy::unwrap_used,
    reason = "test helper: a failure is the test failing"
)]
fn gpu() -> Option<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = match pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
        &instance, None,
    )) {
        Ok(adapter) => adapter,
        Err(err) => {
            eprintln!("skipped: no wgpu adapter on this machine ({err})");
            return None;
        }
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    Some((instance, adapter, device, queue))
}

/// A 64x64 gradient with linear filtering, drawn at 1.5x over a 96x96 target; returns its
/// RGBA bytes.
#[expect(
    clippy::unwrap_used,
    reason = "test helper: a failure is the test failing"
)]
fn render(device: &wgpu::Device, queue: &wgpu::Queue, by_hand: bool) -> Vec<u8> {
    let options = RendererOptions {
        predictable_texture_filtering: by_hand,
        ..RendererOptions::PREDICTABLE
    };
    let mut renderer = Renderer::new(device, TARGET_FORMAT, options);
    assert_eq!(
        renderer.options().predictable_texture_filtering,
        by_hand,
        "options kept"
    );

    let pixels = (0..TEXTURE_SIZE * TEXTURE_SIZE)
        .map(|i| {
            let (x, y) = ((i % TEXTURE_SIZE) as u8, (i / TEXTURE_SIZE) as u8);
            Color32::from_rgba_premultiplied(x * 4, y * 4, (x + y) * 2, 255)
        })
        .collect();
    let image = ColorImage::new([TEXTURE_SIZE, TEXTURE_SIZE], pixels);
    let id = TextureId::Managed(1);
    renderer.update_texture(
        device,
        queue,
        id,
        &ImageDelta::full(image, TextureOptions::LINEAR),
    );

    let rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(TARGET_SIZE as f32, TARGET_SIZE as f32));
    let mut mesh = Mesh::with_texture(id);
    mesh.add_rect_with_uv(
        rect,
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    let jobs = [ClippedPrimitive {
        clip_rect: rect,
        primitive: Primitive::Mesh(mesh),
    }];
    let screen = ScreenDescriptor {
        size_in_pixels: [TARGET_SIZE, TARGET_SIZE],
        pixels_per_point: 1.0,
    };

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("manual_filtering target"),
        size: wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let user_buffers = renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
    {
        let mut pass = encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            })
            .forget_lifetime();
        renderer.render(&mut pass, &jobs, &screen);
    }

    let row_bytes = TARGET_SIZE * 4;
    let bytes_per_row = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("manual_filtering readback"),
        size: u64::from(bytes_per_row * TARGET_SIZE),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    let submission = queue.submit(iter::chain(user_buffers, [encoder.finish()]));

    let (sender, receiver) = channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| drop(sender.send(result)));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(WAIT_TIMEOUT),
        })
        .unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    mapped
        .chunks_exact(bytes_per_row as usize)
        .flat_map(|row| &row[..row_bytes as usize])
        .copied()
        .collect()
}
