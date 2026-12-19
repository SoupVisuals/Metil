use super::{
    HEADER, Visualizer, beat_indicator,
    mood::Emotion,
    radar,
    sync::{Frame, SPAN, THRESHOLD},
};
use gpui::{prelude::*, *};
use std::{cell::Cell, rc::Rc};

const CYAN: u32 = 0x50efd2;
const VIOLET: u32 = 0xc69aff;
const GOLD: u32 = 0xffbc78;
const WHITE: u32 = 0xe2edff;
const LINE: u32 = 0x202c40;
const NAMES: [&str; 4] = ["Kick", "Snare", "Hat", "Click"];
const TINTS: [u32; 4] = [0x64caff, 0xffad79, 0xe3da85, 0xfa8bb5];
const ROW: f32 = 216.;

#[derive(Clone, Copy)]
pub struct Layout {
    pub right: f32,
    pub bottom: f32,
    width: f32,
    height: f32,
    side: bool,
    compact: bool,
}

impl Layout {
    pub fn new(w: f32, h: f32) -> Self {
        let side = w >= 840. && w >= 1.65 * h;
        let compact = !side && w < 920.;
        let width = if side {
            (w * 0.245).clamp(302., 414.)
        } else {
            w
        };
        let height = if side {
            h - HEADER
        } else {
            let rows = if compact && h >= 830. { 2. } else { 1. };
            (ROW * rows + 1.).min((h - HEADER) * 0.56)
        };
        Self {
            side,
            compact,
            width,
            height,
            right: if side { w - width } else { w },
            bottom: if side { h } else { h - height },
        }
    }
}

fn section() -> Div {
    div()
        .flex()
        .flex_col()
        .flex_none()
        .h(px(ROW))
        .px(px(13.))
        .py(px(10.))
        .border_b_1()
        .border_r_1()
        .border_color(rgb(LINE))
        .justify_between()
}

fn line(label: impl IntoElement, value: impl IntoElement, color: u32) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(label)
        .child(div().text_color(rgb(color)).child(value))
}

fn title(text: &'static str) -> Div {
    div()
        .text_size(px(11.))
        .font_family("Segoe UI")
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(WHITE))
        .child(text)
}

fn bar(label: &'static str, level: f32, value: String, color: u32) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(6.))
        .child(div().w(px(40.)).child(label))
        .child(
            div()
                .flex_1()
                .h(px(5.))
                .rounded_full()
                .bg(rgb(0x223048))
                .child(
                    div()
                        .w(relative(level.clamp(0., 1.)))
                        .h_full()
                        .rounded_full()
                        .bg(rgb(color)),
                ),
        )
        .child(
            div()
                .w(px(38.))
                .text_right()
                .text_color(rgb(WHITE))
                .child(value),
        )
}

fn db(value: f32) -> String {
    if value < 0.0001 {
        "−∞".into()
    } else {
        format!("{:.1}", 20. * value.log10())
    }
}

fn signal(f: Frame, rate: u32, dot: impl IntoElement) -> Div {
    let s = f.sample;
    let bpm = s
        .rhythm
        .map_or("-- BPM".into(), |r| format!("{:.1} BPM", r.bpm));
    let level = |v: f32| ((v.max(1e-5).log10() + 3.6) / 3.6).clamp(0., 1.);
    section()
        .child(line(title("SIGNAL"), format!("{rate} Hz"), 0x98a9c4))
        .child(line("RMS", format!("{} dBFS", db(s.rms)), WHITE))
        .child(line(
            "Peak",
            format!("{} dBFS", db(s.peak)),
            if s.peak >= 1. { GOLD } else { WHITE },
        ))
        .child(bar("Bass", level(s.bass), db(s.bass), TINTS[0]))
        .child(bar("Mid", level(s.mid), db(s.mid), CYAN))
        .child(bar("High", level(s.high), db(s.high), GOLD))
        .child(
            div()
                .border_t_1()
                .border_color(rgb(LINE))
                .pt(px(3.))
                .flex()
                .items_center()
                .justify_between()
                .child(dot)
                .child(div().text_color(rgb(WHITE)).child(bpm))
                .child(f.meter.unwrap_or("--")),
        )
        .child(bar(
            "Conf",
            s.rhythm.map_or(0., |r| r.confidence),
            s.rhythm
                .map_or("--".into(), |r| format!("{:.0}%", r.confidence * 100.)),
            CYAN,
        ))
        .child(bar(
            "Phase",
            s.rhythm.map_or(0., |r| r.phase),
            s.rhythm.map_or("--".into(), |r| format!("{:.2}", r.phase)),
            VIOLET,
        ))
        .child(line(
            "Dropped",
            s.dropped_onsets.to_string(),
            if s.dropped_onsets > 0 { GOLD } else { WHITE },
        ))
}

fn detector(f: Frame, last: Option<Frame>, held: bool) -> Div {
    let mut card = section().child(line(
        title("ATTACK"),
        if held { "HELD" } else { "LIVE" },
        if held { GOLD } else { CYAN },
    ));
    for (i, score) in f.scores.into_iter().enumerate() {
        card = card.child(bar(NAMES[i], score, format!("{score:.2}"), TINTS[i]));
    }
    let (status, tint) = if f.sample.end_frame.is_none() {
        ("Waiting", WHITE)
    } else if f.fired {
        ("Flash", VIOLET)
    } else if f.accent < THRESHOLD {
        ("Below threshold", 0x98a9c4)
    } else {
        ("Blocked", GOLD)
    };
    let last = last.map_or("--".into(), |v| {
        let i = v.scores.iter().position(|x| *x == v.accent).unwrap_or(0);
        let name = if i == 3 && v.edges[5].score == v.accent {
            "Burst"
        } else {
            NAMES[i]
        };
        if v.fired {
            format!("{name} ×{:.2} → {:.2}", v.impact / v.accent, v.impact)
        } else {
            format!("{name} blocked")
        }
    });
    card.child(line(
        "Max / gate",
        format!("{:.2} / {THRESHOLD:.2}", f.accent),
        WHITE,
    ))
    .child(line(
        "Lock",
        format!("{:.0} / {} ms", f.remaining_ms.ceil(), f.gap_ms),
        if f.remaining_ms > 0. { GOLD } else { WHITE },
    ))
    .child(line("Result", status, tint))
    .child(line("Last", last, VIOLET))
    .child(line("Release", format!("{:.0} ms", f.decay * 1000.), WHITE))
    .child(line("Bar wave", format!("{:.2}", f.wave), CYAN))
}

fn mood_card(profile: Option<radar::Profile>, emotion: Option<Emotion>) -> Div {
    let (label, color) = profile.map_or(("—", 0x98a9c4), |p| p.label);
    let colors = profile.map_or([0x789adc, 0x72e7ea], |p| p.colors);
    let caption = if emotion.is_some() {
        "MERT+  ·  LIVE"
    } else {
        "MOOD ~  ·  LIVE"
    };
    section()
        .child(line(title(caption), label, color))
        .child(div().flex().justify_center().child(radar::view(
            profile.map_or([0.; 6], |p| p.weights),
            profile.map(|p| p.active),
            colors,
        )))
        .child(div().h(px(3.)).rounded_full().bg(linear_gradient(
            90.,
            linear_color_stop(rgb(colors[0]), 0.),
            linear_color_stop(rgb(colors[1]), 1.),
        )))
        .child(line(
            div()
                .font_family("Segoe UI")
                .text_color(rgb(color))
                .child(profile.map_or("—", |p| p.name)),
            div().font_family("Segoe UI").text_size(px(11.)).child(
                emotion.map_or(String::new(), |e| {
                    format!("Окраска {:.2}   Энергия {:.2}", e.valence, e.arousal)
                }),
            ),
            WHITE,
        ))
}

fn edges(f: Frame) -> Div {
    let mut card = section().child(line(title("TRANSIENTS"), "Rise    Gate   Score", WHITE));
    for (i, name) in ["Low", "Body", "Noise", "Treble", "Wide", "Burst"]
        .into_iter()
        .enumerate()
    {
        let edge = f.edges[i];
        card = card.child(line(
            name,
            if edge.threshold.is_finite() {
                format!(
                    "{:>6.4}  {:>6.4}   {:>4.2}",
                    edge.rise, edge.threshold, edge.score
                )
            } else {
                format!("{:>6.4}     off   0.00", edge.rise)
            },
            if edge.score > 0. { CYAN } else { 0x98a9c4 },
        ));
    }
    card.child(
        div()
            .border_t_1()
            .border_color(rgb(LINE))
            .pt(px(3.))
            .child("Snare = 0.85 × √(Body × Noise)"),
    )
    .child("Hat×.25 Click=max(.65 Wide,Burst)")
    .child(line(
        "Spectral flux",
        format!("{:.4}", f.sample.attack),
        WHITE,
    ))
    .child(line("Beat count", f.sample.beat_count.to_string(), WHITE))
}

impl Visualizer {
    fn timeline(&self, cx: &mut Context<Self>) -> Div {
        let sync = &self.sync;
        let (trace, cursor) = sync
            .held
            .as_ref()
            .map_or((&sync.trace, None), |(t, i)| (t, Some(*i)));
        let now = trace.now;
        let from = now - SPAN;
        let refs = &sync.reference;

        let frames = &trace.frames;
        let selected = cursor.map(|i| frames[i].time);
        let upto = cursor.map_or(frames.len(), |i| i + 1);
        let mut past = frames.iter().take(upto).rev();
        let flash = past.clone().find(|f| f.fired);
        let delta = flash
            .zip(past.find_map(|f| f.beat))
            .map(|(f, b)| (f.time - b) * 1000.)
            .filter(|d| d.abs() < 150.)
            .map_or("--".into(), |d| format!("{d:+.0} ms"));
        let colors = [
            0x91a5c1, TINTS[0], TINTS[1], TINTS[2], TINTS[3], GOLD, 0xfdbc76, CYAN, VIOLET,
        ];
        let labels = [
            "RMS",
            "Kick",
            "Snare",
            "Hat",
            "Click",
            "Locked",
            if refs.is_empty() {
                "Ref --"
            } else {
                "Essentia"
            },
            "Beat",
            "Flash",
        ];
        let area = Rc::new(Cell::new((0f32, 1f32)));
        let bounds = area.clone();
        let owner = cx.weak_entity();
        let plot = canvas(
            |_, _, _| (),
            move |b, (), window, cx| {
                // The canvas runs after layout. Borrow the original history only
                // for paint, without copying three seconds of FFT data per frame.
                let Some(owner) = owner.upgrade() else { return };
                let sync = &owner.read(cx).sync;
                let trace = sync.held.as_ref().map_or(&sync.trace, |(trace, _)| trace);
                let frames = &trace.frames;
                let w = (f32::from(b.size.width) - 2.).max(1.);
                bounds.set((b.left().into(), w));
                let x = |t: f64| w * ((t - from) / SPAN) as f32;
                let mut rect = |u: f32, v: f32, width: f32, height: f32, c: u32| {
                    window.paint_quad(fill(
                        Bounds::new(
                            point(b.left() + px(u), b.top() + px(v)),
                            size(px(width), px(height)),
                        ),
                        rgb(c),
                    ));
                };
                for i in 0..9 {
                    rect(0., i as f32 * 16. + 1., w + 2., 14., 0x101a2b);
                }
                for i in 1..=3 {
                    rect(w * i as f32 / 3., 0., 1., 144., 0x283850);
                }
                for i in 1..=4 {
                    rect(0., i as f32 * 16. + 15. - 14. * THRESHOLD, w, 1., 0x43516a);
                }
                let refs = &sync.reference;
                let ticks =
                    &refs[refs.partition_point(|&t| t < from)..refs.partition_point(|&t| t <= now)];
                for &t in ticks {
                    rect(x(t), 98., 2., 12., colors[6]);
                }
                for (i, f) in frames.iter().enumerate() {
                    let u = x(f.time);
                    let width = frames
                        .get(i + 1)
                        .map_or(2., |next| (x(next.time) - u).clamp(1.5, 6.));
                    for (row, v) in std::iter::once((f.sample.rms * 2.).min(1.))
                        .chain(f.scores)
                        .enumerate()
                    {
                        if v > 0. {
                            let h = (v * 14.).max(1.);
                            rect(u, row as f32 * 16. + 15. - h, width, h, colors[row]);
                        }
                    }
                    if f.remaining_ms > 0. {
                        rect(
                            u,
                            86.,
                            width,
                            5.,
                            if f.accent >= THRESHOLD {
                                0xff655f
                            } else {
                                0x936536
                            },
                        );
                    }
                    if let Some(t) = f.beat.filter(|&t| t >= from && t <= now) {
                        rect(x(t), 114., 2., 12., CYAN);
                    }
                    if f.fired {
                        rect(u, 130., 2., 12., VIOLET);
                    }
                }
                if let Some(t) = selected {
                    rect(x(t), 0., 1., 144., WHITE);
                }
            },
        )
        .size_full();
        let inspect = div()
            .id("inspect")
            .flex_1()
            .h(px(144.))
            .cursor_pointer()
            .child(plot)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    let (left, width) = area.get();
                    let at = (f32::from(e.position.x) - left) / width;
                    let sync = &mut this.sync;
                    if let Some((trace, i)) = &mut sync.held {
                        if let Some(index) = trace.pick(at, width) {
                            *i = index;
                        }
                    } else if let Some(i) = sync.trace.pick(at, width) {
                        sync.held = Some((sync.trace.clone(), i));
                    }
                    cx.notify();
                }),
            );
        let action = div()
            .id("live")
            .text_color(rgb(if selected.is_some() { GOLD } else { CYAN }))
            .when(selected.is_some(), |d| {
                d.cursor_pointer().on_click(cx.listener(|this, _, _, cx| {
                    this.sync.held = None;
                    cx.notify();
                }))
            })
            .child(if selected.is_some() {
                "Resume ▶"
            } else {
                "Click to inspect"
            });
        section()
            .child(line(title("SYNC  ·  3 s"), action, WHITE))
            .child(
                div()
                    .flex()
                    .items_center()
                    .child(div().w(px(59.)).flex_none().children(
                        labels.into_iter().enumerate().map(|(i, l)| {
                            div()
                                .text_color(rgb(colors[i]))
                                .line_height(px(16.))
                                .h(px(16.))
                                .child(l)
                        }),
                    ))
                    .child(inspect),
            )
            .child(line(
                format!("{:.3} s", selected.unwrap_or(now)),
                format!("Flash − beat  {delta}"),
                WHITE,
            ))
    }

    pub fn panel(
        &self,
        layout: Layout,
        profile: Option<radar::Profile>,
        emotion: Option<Emotion>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let sync = &self.sync;
        let (trace, n) = sync
            .held
            .as_ref()
            .map_or((&sync.trace, sync.trace.frames.len()), |(t, i)| (t, *i + 1));
        let f = n
            .checked_sub(1)
            .and_then(|i| trace.frames.get(i))
            .copied()
            .unwrap_or_default();
        let last = trace
            .frames
            .iter()
            .take(n)
            .rev()
            .find(|f| f.accent >= THRESHOLD)
            .copied();
        let held = sync.held.is_some();
        let (beat, pulse, impact) = if held {
            (f.impact, f.impact, 1.)
        } else {
            (self.data.beat, self.data.pulse, self.data.impact)
        };
        let levels = signal(
            f,
            self.source.rate,
            beat_indicator(CYAN, beat, pulse, impact),
        );
        let triggers = detector(f, last, held);
        let graph = self.timeline(cx);
        let detail = if sync.visible {
            edges(f)
        } else {
            mood_card(profile, emotion)
        };
        let dock = div()
            .absolute()
            .bottom_0()
            .right_0()
            .w(px(layout.width))
            .h(px(layout.height))
            .font_family("Consolas")
            .text_size(px(12.))
            .line_height(px(17.))
            .bg(rgb(0x0b101c))
            .border_color(rgb(LINE))
            .when(layout.side, |d| d.border_l_1())
            .when(!layout.side, |d| d.border_t_1())
            .id("diagnostics")
            .overflow_y_scroll();
        if layout.side {
            let dock = dock.child(graph).child(triggers);
            if sync.visible {
                dock.child(detail).child(levels)
            } else {
                dock.child(levels).child(detail)
            }
        } else if layout.compact {
            dock.child(
                div()
                    .flex()
                    .child(triggers.w(px(208.)))
                    .child(graph.flex_1()),
            )
            .child(
                div()
                    .flex()
                    .child(levels.flex_1())
                    .child(detail.w(px(274.))),
            )
        } else {
            dock.child(
                div()
                    .flex()
                    .child(levels.w(relative(0.19)))
                    .child(triggers.w(relative(0.22)))
                    .child(graph.flex_1())
                    .child(detail.w(px(274.))),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{HEADER, Layout};
    #[test]
    fn dock_shares_one_boundary_with_the_scene() {
        for (w, h, side) in [
            (540., 320., false),
            (540., 900., false),
            (960., 636., false),
            (1280., 720., true),
            (1920., 1080., true),
            (2560., 1080., true),
        ] {
            let layout = Layout::new(w, h);
            assert_eq!(layout.side, side);
            assert!(layout.right >= 500. && layout.bottom > HEADER + 100.);
            if side {
                assert_eq!(layout.right + layout.width, w);
                assert_eq!(layout.bottom, h);
            } else {
                assert_eq!(layout.bottom + layout.height, h);
                assert_eq!(layout.right, w);
            }
        }
    }
}
