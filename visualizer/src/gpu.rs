use anyhow::{Result, bail};
use windows::{
    Win32::{
        Foundation::HWND,
        Graphics::{
            Direct3D::{Fxc::D3DCompile, *},
            Direct3D11::*,
            Dxgi::{Common::*, *},
        },
        UI::WindowsAndMessaging::*,
    },
    core::{PCSTR, s, w},
};

#[repr(C)]
#[derive(Default)]
pub struct Uniforms {
    pub width: f32,
    pub height: f32,
    pub time: f32,
    pub pulse: f32,
    pub bands: [f32; 32],
    pub brightness: f32,
    pub intensity: f32,
    pub beat: f32,
    pub phase: f32,
    pub spark_time: f32,
    pub surge: f32,
    pub buildup: f32,
    pub impact: f32,
    pub gradient: [[f32; 4]; 2],
    pub low: [f32; 4],
}
const _: () = assert!(size_of::<Uniforms>() == 14 * 16);

impl Uniforms {
    /// Integrate the exponential speed envelope, keeping the path continuous
    /// across beats and independent of the number of rendered frames.
    pub fn advance_sparks(&mut self, dt: f32, beat: bool, decay: f32) {
        if beat {
            self.surge = self.impact;
        }
        let next = self.surge * (-dt / decay).exp();
        self.spark_time += (0.32 + 0.32 * self.intensity) * (1. - 0.75 * self.buildup) * dt
            + 3.6 * decay * (self.surge - next);
        self.surge = next;
    }
}

pub fn motion_enabled() -> bool {
    let mut enabled = 1_i32;
    // SAFETY: SPI_GETCLIENTAREAANIMATION writes a single Win32 BOOL.
    unsafe {
        let _ = SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            Some(std::ptr::from_mut(&mut enabled).cast()),
            Default::default(),
        );
    }
    enabled != 0
}

fn compile(entry: PCSTR, target: PCSTR) -> Result<Vec<u8>> {
    let source = concat!(
        include_str!("spectrum.hlsl"),
        "\n",
        include_str!("orbs.hlsl"),
        "\n",
        include_str!("sparks.hlsl")
    )
    .as_bytes();
    let (mut code, mut errors) = (None, None);
    // SAFETY: source is static and both returned blobs own their data until copied.
    unsafe {
        let result = D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            None,
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        );
        let bytes = |blob: ID3DBlob| {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                .to_vec()
        };
        if result.is_err()
            && let Some(log) = errors
        {
            bail!("{}", String::from_utf8_lossy(&bytes(log)));
        }
        result?;
        Ok(bytes(code.unwrap()))
    }
}

// The GPUI parent owns the lifetime of this child window.
pub struct Surface {
    hwnd: HWND,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    chain: IDXGISwapChain,
    constants: ID3D11Buffer,
    fullscreen: ID3D11VertexShader,
    spectrum: ID3D11PixelShader,
    backdrop: ID3D11PixelShader,
    particles: ID3D11VertexShader,
    glow: ID3D11PixelShader,
    streaks: ID3D11VertexShader,
    fire: ID3D11PixelShader,
    composite: ID3D11BlendState,
    view: Option<ID3D11RenderTargetView>,
    rect: [i32; 4],
}

impl Surface {
    pub fn new(parent: HWND) -> Result<Self> {
        let vs = compile(s!("vertex"), s!("vs_5_0"))?;
        let ps = compile(s!("pixel"), s!("ps_5_0"))?;
        // SAFETY: parent is the live GPUI window on this UI thread. All descriptors
        // and bytecode remain alive through their respective creation calls.
        unsafe {
            let hwnd = CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                None,
                WS_CHILD | WS_DISABLED,
                0,
                0,
                1,
                1,
                Some(parent),
                None,
                None,
                None,
            )?;
            let desc = DXGI_SWAP_CHAIN_DESC {
                BufferDesc: DXGI_MODE_DESC {
                    Width: 1,
                    Height: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ..Default::default()
                },
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                OutputWindow: hwnd,
                Windowed: true.into(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let (mut dev, mut ctx, mut swap) = (None, None, None);
            D3D11CreateDeviceAndSwapChain(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                Default::default(),
                Default::default(),
                Some(&[D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION,
                Some(&desc),
                Some(&mut swap),
                Some(&mut dev),
                None,
                Some(&mut ctx),
            )?;
            let (device, context, chain) = (dev.unwrap(), ctx.unwrap(), swap.unwrap());
            let (mut vertex, mut pixel, mut buffer) = (None, None, None);
            device.CreateVertexShader(&vs, None, Some(&mut vertex))?;
            device.CreatePixelShader(&ps, None, Some(&mut pixel))?;
            device.CreateBuffer(
                &D3D11_BUFFER_DESC {
                    ByteWidth: size_of::<Uniforms>() as u32,
                    BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                    ..Default::default()
                },
                None,
                Some(&mut buffer),
            )?;
            let (mut backdrop, mut particles, mut glow, mut composite) = (None, None, None, None);
            let (mut streaks, mut fire) = (None, None);
            device.CreateVertexShader(
                &compile(s!("streaks"), s!("vs_5_0"))?,
                None,
                Some(&mut streaks),
            )?;
            device.CreatePixelShader(&compile(s!("fire"), s!("ps_5_0"))?, None, Some(&mut fire))?;
            device.CreatePixelShader(
                &compile(s!("backdrop"), s!("ps_5_0"))?,
                None,
                Some(&mut backdrop),
            )?;
            device.CreateVertexShader(
                &compile(s!("particles"), s!("vs_5_0"))?,
                None,
                Some(&mut particles),
            )?;
            device.CreatePixelShader(&compile(s!("glow"), s!("ps_5_0"))?, None, Some(&mut glow))?;
            let mut blend = D3D11_BLEND_DESC::default();
            blend.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D11_BLEND_ONE,
                // Particle shaders output zero alpha for additive light.
                // Spectrum bars occlude that light with their coverage.
                DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D11_BLEND_OP_ADD,
                SrcBlendAlpha: D3D11_BLEND_ZERO,
                DestBlendAlpha: D3D11_BLEND_ONE,
                BlendOpAlpha: D3D11_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            device.CreateBlendState(&blend, Some(&mut composite))?;
            context.VSSetConstantBuffers(0, Some(std::slice::from_ref(&buffer)));
            context.PSSetConstantBuffers(0, Some(std::slice::from_ref(&buffer)));
            Ok(Self {
                fullscreen: vertex.unwrap(),
                spectrum: pixel.unwrap(),
                backdrop: backdrop.unwrap(),
                particles: particles.unwrap(),
                glow: glow.unwrap(),
                composite: composite.unwrap(),
                streaks: streaks.unwrap(),
                fire: fire.unwrap(),
                hwnd,
                device,
                context,
                chain,
                constants: buffer.unwrap(),
                view: None,
                rect: [0; 4],
            })
        }
    }

    pub fn draw(&mut self, rect: [i32; 4], data: &mut Uniforms, effects: bool) -> Result<()> {
        let [x, y, width, height] = rect;
        if width <= 0 || height <= 0 {
            return Ok(());
        }
        data.width = width as f32;
        data.height = height as f32;
        // SAFETY: serialized on the UI thread. Release all back buffer references
        // before resizing. Uniforms matches the HLSL constant buffer byte-for-byte.
        unsafe {
            if self.rect != rect {
                SetWindowPos(
                    self.hwnd,
                    None,
                    x,
                    y,
                    width,
                    height,
                    SWP_NOACTIVATE | SWP_NOZORDER | SWP_SHOWWINDOW,
                )?;
                self.context.OMSetRenderTargets(None, None);
                self.view = None;
                self.chain.ResizeBuffers(
                    0,
                    width as u32,
                    height as u32,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_SWAP_CHAIN_FLAG(0),
                )?;
                let texture: ID3D11Texture2D = self.chain.GetBuffer(0)?;
                self.device
                    .CreateRenderTargetView(&texture, None, Some(&mut self.view))?;
                self.context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    Width: data.width,
                    Height: data.height,
                    MaxDepth: 1.,
                    ..Default::default()
                }]));
                self.rect = rect;
            }
            self.context.UpdateSubresource(
                &self.constants,
                0,
                None,
                std::ptr::from_ref(data).cast(),
                0,
                0,
            );
            self.context
                .OMSetRenderTargets(Some(std::slice::from_ref(&self.view)), None);
            let ctx = &self.context;
            ctx.OMSetBlendState(None, None, u32::MAX);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx.VSSetShader(&self.fullscreen, None);
            ctx.PSSetShader(&self.backdrop, None);
            ctx.Draw(3, 0);
            ctx.OMSetBlendState(&self.composite, None, u32::MAX);
            if effects {
                ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                ctx.VSSetShader(&self.particles, None);
                ctx.PSSetShader(&self.glow, None);
                ctx.DrawInstanced(4, 1250, 0, 0);
                ctx.VSSetShader(&self.streaks, None);
                ctx.PSSetShader(&self.fire, None);
                // 24 segments per ribbon, 36 sparks per depth layer.
                ctx.DrawInstanced(50, 108, 0, 0);
                ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx.VSSetShader(&self.fullscreen, None);
            }
            ctx.PSSetShader(&self.spectrum, None);
            ctx.Draw(3, 0);
            self.chain.Present(0, DXGI_PRESENT(0)).ok()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spark_ramp_is_continuous_and_frame_rate_independent() {
        fn run(fps: usize) -> Uniforms {
            let mut data = Uniforms {
                spark_time: 5.,
                impact: 1.,
                ..Default::default()
            };
            data.advance_sparks(0., true, 0.105);
            assert_eq!(data.spark_time, 5.);
            let dt = 1. / fps as f32;
            let mut previous_speed = f32::INFINITY;
            for _ in 0..fps / 2 {
                let old = data.spark_time;
                data.advance_sparks(dt, false, 0.105);
                let speed = (data.spark_time - old) / dt;
                assert!(speed > 0. && speed <= previous_speed + 0.0001);
                previous_speed = speed;
            }
            assert!(data.surge < 0.01);
            data
        }
        assert!((run(30).spark_time - run(144).spark_time).abs() < 1e-5);
    }

    #[test]
    fn compile_all_shader_passes() {
        for entry in [s!("vertex"), s!("particles"), s!("streaks")] {
            compile(entry, s!("vs_5_0")).unwrap();
        }
        for entry in [s!("backdrop"), s!("glow"), s!("fire"), s!("pixel")] {
            compile(entry, s!("ps_5_0")).unwrap();
        }
    }
}
