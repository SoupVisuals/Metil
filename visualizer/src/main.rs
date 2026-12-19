mod audio;
mod bass;
mod capture;
mod gpu;
#[cfg(test)]
mod loopback;
mod manifest;
mod meter;
mod monitor;
mod mood;
mod panel;
mod player;
mod radar;
mod sync;
mod system_cache;

use audio::Source;
use gpu::{Surface, Uniforms};
use gpui::{prelude::*, *};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::time::Instant;
use windows::Win32::Foundation::HWND;

const HEADER: f32 = 64.;

#[derive(Default)]
struct Hit {
    period: f32,
    peak: f32,
    age: f32,
}

impl Hit {
    // A short transient releases as its energy falls. Sustained bass can
    // extend the flash up to a fraction of the current musical beat.
    fn decay(&mut self, dt: f32, new: bool, bpm: Option<f32>, level: f32) -> f32 {
        if new {
            self.period = 60. / bpm.unwrap_or(120.).clamp(55., 200.);
            self.age = 0.;
            self.peak = level.max(0.001);
        } else {
            self.age += dt;
            self.peak = self.peak.max(level);
        }
        let sustain = (level / self.peak.max(0.001)).clamp(0., 1.);
        let gate = (1. - self.age / self.period.max(0.3) * 1.65).clamp(0., 1.);
        (self.period * (0.105 + 0.29 * sustain * gate)).clamp(0.04, 0.30)
    }
}

// Paint the pulse inside a fixed box so it never participates in flex sizing.
fn beat_indicator(color: u32, beat: f32, pulse: f32, impact: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            let center = bounds.center();
            let mut disc = |radius: f32, tint: Hsla| {
                let r = px(radius);
                window.paint_quad(
                    fill(
                        Bounds::new(center - point(r, r), size(r * 2., r * 2.)),
                        tint,
                    )
                    .corner_radii(r),
                );
            };
            let tint = Hsla::from(rgb(color));
            let strength = beat * impact;
            let core = 4. + 2.5 * strength;
            disc(11. - 3. * pulse, tint.opacity(0.32 * strength));
            disc(core, tint);
            disc(core, Hsla::from(rgb(0xffffff)).opacity(pulse * impact));
        },
    )
    .size(px(22.))
    .flex_none()
}

struct Visualizer {
    sync: sync::SyncView,
    meter: meter::Meter,
    hit: Hit,
    bass: bass::Bass,
    moods: radar::Tracker,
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
        self.sync.reset();
        self.meter = Default::default();
        self.data.low = [0.; 4];
        self.last_beat = (0, 0);
        self.moods = radar::Tracker::default();
        self.hit = Hit::default();
        self.bass = bass::Bass::default();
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
            self.sync.reset();
            self.meter = Default::default();
            self.data.low = [0.; 4];
            self.moods = radar::Tracker::default();
            self.bass = bass::Bass::default();
            self.data.beat = 0.;
            self.data.surge = 0.;
            self.data.buildup = 0.;
            self.data.pulse = 0.;
        }
        self.bass.update(&snap.spectrum, dt);
        self.data.low = if self.motion {
            [
                self.bass.level,
                self.bass.attack,
                self.data.low[2],
                self.data.low[3],
            ]
        } else {
            [0.; 4]
        };
        let key = (snap.generation, snap.beat_count);
        let actual = sync::fresh_beat(&snap, self.source.rate, self.last_beat);
        let (position, hint) = self
            .source
            .player()
            .map_or((snap.end_frame, None), |player| {
                (
                    snap.end_frame.map(|_| player.position),
                    player.bars.at(snap.beat_count),
                )
            });
        let new_beat =
            position.is_some_and(|pos| self.sync.update(&snap, self.source.rate, pos, actual));
        let wave = self
            .meter
            .with_context(&snap, new_beat, self.sync.impact, hint);
        if self.motion {
            if wave > 0. {
                self.data.low[2] = wave;
                self.data.low[3] = 0.;
            } else {
                self.data.low[3] = (self.data.low[3] + dt * 1.9).min(1.);
            }
        }
        if snap.end_frame.is_some() {
            self.last_beat = key;
        }
        let emotion = self.source.emotion();
        let estimate = emotion.or_else(|| {
            snap.mood.map(|m| mood::Emotion {
                valence: m.brightness,
                arousal: m.intensity,
                detached: false,
            })
        });
        let profile = self.moods.update(estimate, emotion.is_some(), dt);
        let emotion = self.moods.neural_estimate();
        let (mut brightness, mut intensity) =
            snap.mood.map_or((0., 0.), |m| (m.brightness, m.intensity));
        if let Some(e) = emotion {
            brightness = 0.75 * e.valence + 0.25 * brightness;
            intensity = 0.70 * e.arousal + 0.30 * intensity;
        }
        let colors = profile.as_ref().map_or([0x789adc, 0x72e7ea], |p| p.colors);

        for (current, target) in self
            .data
            .gradient
            .iter_mut()
            .zip(colors.map(radar::channels))
        {
            let k = if *current == [0.; 4] {
                1.
            } else {
                1. - (-dt * 3.).exp()
            };
            for (a, b) in current.iter_mut().zip(target) {
                *a += (b - *a) * k;
            }
        }
        let mix = 1. - (-dt * 3.).exp();
        self.data.brightness += (brightness - self.data.brightness) * mix;
        self.data.intensity += (intensity - self.data.intensity) * mix;
        if self.motion {
            let target = self.source.buildup();
            self.data.buildup += (target - self.data.buildup) * (1. - (-dt * 18.).exp());
            self.data.time += dt * (0.45 + 1.35 * self.data.intensity);
        }
        if new_beat {
            // Hold the strength of this hit throughout its release.
            self.data.impact = self.sync.impact;
        }
        let decay = self.hit.decay(
            dt,
            new_beat,
            snap.rhythm.map(|r| r.bpm),
            snap.bass + 0.35 * snap.rms,
        );
        if self.motion {
            self.data.advance_sparks(dt, new_beat, decay);
        }
        self.data.phase = snap.rhythm.map_or(0., |r| r.phase);
        self.data.beat = if new_beat {
            1.
        } else {
            self.data.beat * (-dt / (1.65 * decay)).exp()
        };
        self.data.pulse = if new_beat {
            1.
        } else {
            self.data.pulse * (-dt / decay).exp()
        };
        for (level, amp) in self.data.bands.iter_mut().zip(snap.spectrum) {
            let target = ((amp.max(1e-5).log10() + 3.6) / 3.6).clamp(0., 1.);
            let speed = if target > *level { 35. } else { 7. };
            *level += (target - *level) * (1. - (-dt * speed).exp());
        }
        if let Some(f) = self.sync.trace.frames.back_mut() {
            f.meter = self.meter.label;
            f.decay = decay;
            f.wave = wave;
        }
        let size = window.viewport_size();
        let layout = panel::Layout::new(size.width.into(), size.height.into());
        let px_to_device = |v: f32| (v * window.scale_factor()).round() as i32;
        let top = px_to_device(HEADER);
        let bottom = px_to_device(layout.bottom);
        let rect = [0, top, px_to_device(layout.right), bottom - top];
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
            width - 48.,
            self.source.player().is_some(),
            snap.rhythm.map(|r| r.confidence),
            self.motion,
        );
        let demo = self.source.is_demo();
        let diagnostics = self.panel(layout, profile, emotion, cx);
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
                                    .id("sync")
                                    .cursor_pointer()
                                    .text_color(rgb(if self.sync.visible {
                                        0x50efd2
                                    } else {
                                        0x98a9c4
                                    }))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.sync.visible = !this.sync.visible;
                                        cx.notify();
                                    }))
                                    .child("Sync"),
                            )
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
            .child(diagnostics)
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
    let reference = path
        .as_deref()
        .and_then(sync::reference)
        .unwrap_or_default();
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
        let bounds = Bounds::centered(None, size(px(960.), px(636.)), cx);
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
                    sync: sync::SyncView::new(reference),
                    meter: Default::default(),
                    moods: radar::Tracker::default(),
                    hit: Hit::default(),
                    bass: bass::Bass::default(),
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

#[cfg(test)]
mod tests {
    use super::Hit;
    #[test]
    fn beat_release_tracks_duration_and_tempo() {
        fn response(bpm: f32, tail: f32) -> f32 {
            let mut hit = Hit::default();
            hit.decay(0., true, Some(bpm), 1.);
            let mut pulse = 1.;
            for _ in 0..15 {
                pulse *= (-0.01 / hit.decay(0.01, false, None, tail)).exp();
            }
            pulse
        }
        assert!(response(120., 0.1) < response(120., 1.));
        assert!(response(160., 1.) < response(90., 1.));
    }
}
