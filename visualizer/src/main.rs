mod audio;
mod capture;
mod gpu;
mod monitor;
mod player;
mod system_cache;

use audio::Source;
use gpu::{Surface, Uniforms};
use gpui::{prelude::*, *};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::time::Instant;
use windows::Win32::Foundation::HWND;

const HEADER: f32 = 64.;
const FOOTER: f32 = 44.;

struct Visualizer {
    source: Source,
    monitor: monitor::Monitor,
    gpu: Surface,
    data: Uniforms,
    last: Instant,
    unavailable: bool,
    last_beat: (u64, u64),
    effects: bool,
    motion: bool,
}

impl Visualizer {
    fn input(demo: bool) -> (Source, bool) {
        if demo {
            return (Source::demo(), false);
        }
        match Source::system() {
            Ok(source) => (source, false),
            Err(error) => {
                eprintln!("System output unavailable: {error}");
                (Source::demo(), true)
            }
        }
    }

    fn switch(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if let Some(player) = self.source.player() {
            player.replay();
        } else {
            (self.source, self.unavailable) =
                Self::input(!self.source.is_demo() && !self.source.failed());
        }
        self.data = Uniforms {
            time: self.data.time,
            spark_time: self.data.spark_time,
            ..Default::default()
        };
        self.last_beat = (0, 0);
        self.monitor = monitor::Monitor::new();
        cx.notify();
    }
}

impl Render for Visualizer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        window.request_animation_frame();
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.08);
        self.last = now;
        let snap = self.source.sample(dt, &mut self.monitor);
        if snap.end_frame.is_none() || self.last_beat.0 != snap.generation {
            self.data.beat = 0.;
            self.data.surge = 0.;
            self.data.buildup = 0.;
            self.data.pulse = 0.;
        }
        let key = (snap.generation, snap.beat_count);
        // A cache miss between the beat and this render can clear rhythm
        // while the cumulative counter still contains a valid fresh pulse.
        let new_beat = key != self.last_beat
            && snap
                .last_beat_frame
                .zip(snap.end_frame)
                .is_some_and(|(beat, end)| end.saturating_sub(beat) <= self.source.rate as u64 / 8);
        if snap.end_frame.is_some() {
            self.last_beat = key;
        }
        let (brightness, intensity) = snap.mood.map_or((0., 0.), |m| (m.brightness, m.intensity));
        let mix = 1. - (-dt * 3.).exp();
        self.data.brightness += (brightness - self.data.brightness) * mix;
        self.data.intensity += (intensity - self.data.intensity) * mix;
        if self.motion {
            let target = self.source.buildup();
            self.data.buildup += (target - self.data.buildup) * (1. - (-dt * 18.).exp());
            self.data.time += dt * (0.45 + 1.35 * self.data.intensity);
            self.data.advance_sparks(dt, new_beat);
        }
        if new_beat {
            // Hold the strength of this hit throughout its release.
            self.data.impact = 0.52
                + 0.48
                    * ((snap.bass + 0.5 * snap.rms + snap.attack) * 2.)
                        .clamp(0., 1.)
                        .sqrt();
        }
        self.data.phase = snap.rhythm.map_or(0., |r| r.phase);
        self.data.beat = if new_beat {
            1.
        } else {
            self.data.beat * (-dt * 4.).exp()
        };
        self.data.pulse = if new_beat {
            1.
        } else {
            self.data.pulse * (-7. * dt).exp()
        };
        for (level, amp) in self.data.bands.iter_mut().zip(snap.spectrum) {
            let target = ((amp.max(1e-5).log10() + 3.6) / 3.6).clamp(0., 1.);
            let speed = if target > *level { 35. } else { 7. };
            *level += (target - *level) * (1. - (-dt * speed).exp());
        }
        let size = window.viewport_size();
        let px_to_device = |v: f32| (v * window.scale_factor()).round() as i32;
        let top = px_to_device(HEADER);
        let bottom = px_to_device(f32::from(size.height) - FOOTER);
        let rect = [0, top, px_to_device(size.width.into()), bottom - top];
        if !self.motion {
            self.data.phase = 0.;
            self.data.pulse = 0.;
            self.data.beat = 0.;
        }
        if let Err(err) = self.gpu.draw(rect, &mut self.data, self.effects) {
            eprintln!("Direct3D: {err}");
            cx.quit();
        }

        let width = f32::from(size.width);
        let tiles = self.monitor.view(
            now,
            width,
            self.source.player().is_some(),
            snap.rhythm.map(|r| r.confidence),
            self.motion,
        );
        let demo = self.source.is_demo();
        let bpm = snap
            .rhythm
            .map_or_else(|| "-- BPM".to_string(), |r| format!("{:.0} BPM", r.bpm));
        let (mood, color) = match snap.mood {
            None => ("—", 0x70829c),
            Some(m) => match (m.brightness >= 0.48, m.intensity >= 0.54) {
                (false, false) => ("Deep", 0x849cff),
                (false, true) => ("Driving", 0xbb8aff),
                (true, false) => ("Airy", 0x63ebdc),
                (true, true) => ("Radiant", 0xffbc78),
            },
        };
        let failed = self.source.failed();
        let (status, button) = if let Some(player) = self.source.player() {
            (
                if failed {
                    "Device lost"
                } else if player.hit {
                    "Cached"
                } else {
                    "Analyzed"
                },
                "Replay",
            )
        } else if failed {
            ("Device lost", "Reconnect")
        } else if self.unavailable {
            ("Demo · output unavailable", "Retry system")
        } else if demo {
            ("Demo", "Use system audio")
        } else if self.source.cached() {
            ("System · cached", "Play demo")
        } else {
            ("System audio", "Play demo")
        };
        let meter = if snap.rms < 0.0001 {
            "−∞".to_string()
        } else {
            format!("{:.1}", 20. * snap.rms.log10())
        };
        let logo = div().flex().gap(px(3.)).items_center().children(
            [10., 21., 15., 26., 12.]
                .into_iter()
                .map(|h| div().w(px(3.)).h(px(h)).rounded_full().bg(rgb(0x50efd2))),
        );
        div()
            .size_full()
            .flex()
            .flex_col()
            .justify_between()
            .bg(rgb(0x090d16))
            .text_color(rgb(0x98a9c4))
            .text_size(px(13.))
            .font_family("Segoe UI")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(if width < 705. { 12. } else { 24. }))
                    .h(px(HEADER))
                    .border_b_1()
                    .border_color(rgb(0x20293a))
                    .child(div().flex().items_center().gap_3().child(logo).when(
                        width >= 640.,
                        |d| {
                            d.child(
                                div()
                                    .text_color(rgb(0xf5f8ff))
                                    .text_size(px(21.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("Metil"),
                            )
                        },
                    ))
                    .child(tiles)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(if width < 640. { 7. } else { 12. }))
                            .child(
                                div()
                                    .id("scene")
                                    .cursor_pointer()
                                    .rounded_md()
                                    .text_color(rgb(0x88e8e1))
                                    .px_2()
                                    .py_2()
                                    .hover(|s| s.bg(rgb(0x192638)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.effects = !this.effects;
                                        cx.notify();
                                    }))
                                    .child(if self.effects { "FX on" } else { "FX off" }),
                            )
                            .child(div().size(px(7.)).rounded_full().bg(rgb(
                                if demo || self.source.failed() {
                                    0xffbc78
                                } else {
                                    0x50efd2
                                },
                            )))
                            .child(status)
                            .child(
                                div()
                                    .id("source")
                                    .cursor_pointer()
                                    .bg(rgb(0x172032))
                                    .rounded_md()
                                    .px_3()
                                    .py_2()
                                    .text_color(rgb(0xdde8fc))
                                    .hover(|s| s.bg(rgb(0x29364f)))
                                    .on_click(cx.listener(Self::switch))
                                    .child(button),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_6()
                    .h(px(FOOTER))
                    .border_t_1()
                    .border_color(rgb(0x20293a))
                    .font_family("Consolas")
                    .text_size(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .size(px(8. + self.data.beat * 5.))
                                    .rounded_full()
                                    .bg(rgb(if self.data.beat > 0.55 {
                                        0xffffff
                                    } else {
                                        color
                                    })),
                            )
                            .child(bpm),
                    )
                    .child(div().text_color(rgb(color)).child(format!("MOOD ~ {mood}")))
                    .child(format!("{} Hz", self.source.rate))
                    .child(format!("RMS  {meter} dBFS")),
            )
    }
}

fn main() -> anyhow::Result<()> {
    // GPUI's topmost DirectComposition visual would cover our child HWND.
    // SAFETY: Windows only, before GPUI and CPAL start their worker threads.
    unsafe { std::env::set_var("GPUI_DISABLE_DIRECT_COMPOSITION", "1") };
    let mut args = std::env::args_os().skip(1);
    let mode = args.next();
    let path = match mode.as_ref().and_then(|s| s.to_str()) {
        Some("--play" | "--cache-only") => Some(std::path::PathBuf::from(
            args.next()
                .ok_or_else(|| anyhow::anyhow!("Expected audio file"))?,
        )),
        None | Some("--demo") => None,
        _ => anyhow::bail!("Expected --demo, --play FILE or --cache-only FILE"),
    };
    if mode.as_deref() == Some(std::ffi::OsStr::new("--cache-only")) {
        player::prepare(path.as_deref().unwrap(), 48000, 2, false)?;
        return Ok(());
    }
    let local = path.as_deref().map(player::Player::open).transpose()?;
    let title = local
        .as_ref()
        .map_or_else(|| "Metil".to_string(), |p| format!("Metil — {}", p.name));
    Application::new().run(move |cx| {
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit()
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(960.), px(540.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(540.), px(320.))),
                titlebar: Some(TitlebarOptions {
                    title: Some(title.into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            |window, cx| {
                let RawWindowHandle::Win32(handle) =
                    HasWindowHandle::window_handle(window).unwrap().as_raw()
                else {
                    unreachable!()
                };
                let gpu =
                    Surface::new(HWND(handle.hwnd.get() as _)).expect("Direct3D 11 initialization");
                let (source, unavailable) = if let Some(player) = local {
                    (Source::local(player), false)
                } else {
                    Visualizer::input(mode.is_some())
                };
                cx.new(|_| Visualizer {
                    source,
                    monitor: monitor::Monitor::new(),
                    gpu,
                    data: Uniforms::default(),
                    last: Instant::now(),
                    unavailable,
                    last_beat: (0, 0),
                    effects: true,
                    motion: gpu::motion_enabled(),
                })
            },
        )
        .unwrap();
        cx.activate(true);
    });
    Ok(())
}
