use gpui::{prelude::*, *};
use std::time::{Duration, Instant};

const HISTORY: usize = 40;
const INTERVAL: Duration = Duration::from_millis(500);
type Line = [Option<f32>; HISTORY + 1];

pub struct Monitor {
    since: Instant,
    frames: u32,
    timings: Vec<f32>,
    lines: [Line; 4],
}

impl Monitor {
    pub fn new() -> Self {
        Self {
            since: Instant::now(),
            frames: 0,
            timings: Vec::with_capacity(512),
            lines: [[None; HISTORY + 1]; 4],
        }
    }
    pub fn record(&mut self, us: f32) {
        if self.timings.len() < 512 {
            self.timings.push(us);
        }
    }
    fn update(&mut self, now: Instant, confidence: Option<f32>) {
        self.frames += 1;
        let elapsed = now.duration_since(self.since);
        if elapsed < INTERVAL {
            return;
        }
        let n = self.timings.len();
        let mut values = [
            None,
            None,
            confidence.map(|v| 100. * v.clamp(0., 1.)),
            Some(self.frames as f32 / elapsed.as_secs_f32()),
        ];
        if n > 0 {
            self.timings.sort_unstable_by(f32::total_cmp);
            values[0] = Some(self.timings.iter().sum::<f32>() / n as f32);
            values[1] = Some(self.timings[(99 * n).div_ceil(100) - 1]);
        }
        for (line, value) in self.lines.iter_mut().zip(values) {
            line.rotate_left(1);
            line[HISTORY] = value;
        }
        self.since = now;
        self.timings.clear();
        self.frames = 0;
    }
    pub fn view(
        &mut self,
        now: Instant,
        width: f32,
        local: bool,
        confidence: Option<f32>,
        motion: bool,
    ) -> Div {
        self.update(now, confidence);
        let x = if motion {
            (now.duration_since(self.since).as_secs_f32() / 0.18).min(1.)
        } else {
            1.
        };
        let progress = x * x * (3. - 2. * x);
        let count = if width >= 870. {
            4
        } else if width >= 750. {
            3
        } else if width >= 655. {
            2
        } else {
            1
        };
        let labels = [
            if local { "LOOKUP" } else { "ANALYSIS" },
            "P99",
            "BEAT CONF",
            "FPS",
        ];
        let colors = [0x50efd2, 0xffbc78, 0xbb8aff, 0x63bfff];
        let floors = [
            if local { 1. } else { 50. },
            if local { 2. } else { 100. },
            100.,
            60.,
        ];
        div()
            .flex()
            .flex_shrink_0()
            .gap(px(7.))
            .children((0..count).map(|i| {
                let samples = self.lines[i];
                let value = match samples[HISTORY] {
                    None => "—".into(),
                    Some(v) if i == 3 => format!("{v:.0}"),
                    Some(v) if i == 2 => format!("{v:.0}%"),
                    Some(v) if v >= 1000. => format!("{:.1} ms", v / 1000.),
                    Some(v) if v < 10. => format!("{v:.1} µs"),
                    Some(v) => format!("{v:.0} µs"),
                };
                div()
                    .flex()
                    .flex_col()
                    .flex_shrink_0()
                    .w(px([114., 91., 106., 75.][i]))
                    .gap_1()
                    .px(px(8.))
                    .py_1()
                    .rounded_md()
                    .bg(rgb(0x101826))
                    .border_1()
                    .border_color(rgb(0x233044))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(10.))
                            .line_height(px(14.))
                            .child(labels[i])
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xe8efff))
                                    .child(value),
                            ),
                    )
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, (), window, _| {
                                paint(bounds, window, samples, colors[i], floors[i], progress)
                            },
                        )
                        .w_full()
                        .h(px(18.)),
                    )
            }))
    }
}

fn paint(
    bounds: Bounds<Pixels>,
    window: &mut Window,
    values: Line,
    color: u32,
    floor: f32,
    progress: f32,
) {
    window.with_content_mask(Some(ContentMask { bounds }), |window| {
        let base = bounds.bottom() - px(2.);
        window.paint_quad(fill(
            Bounds::new(point(bounds.left(), base), size(bounds.size.width, px(1.))),
            rgb(0x253247),
        ));
        let peak = |v: &[Option<f32>]| v.iter().flatten().copied().fold(floor, f32::max);
        let scale = (bounds.size.height - px(4.))
            / (peak(&values[..HISTORY]) * (1. - progress) + peak(&values[1..]) * progress);
        let step = (bounds.size.width - px(4.)) / (HISTORY - 1) as f32;
        let mut offset = 0;
        for run in values.chunk_by(|a, b| a.is_some() == b.is_some()) {
            let left = bounds.left() + px(2.) + step * (offset as f32 - progress);
            offset += run.len();
            if run[0].is_none() {
                continue;
            }
            let mut p = point(left, base - scale * run[0].unwrap());
            if run.len() > 1 {
                let mut stroke = PathBuilder::stroke(px(1.35));
                let mut area = PathBuilder::fill();
                stroke.move_to(p);
                area.move_to(p);
                for (i, v) in run.iter().enumerate().skip(1) {
                    let q = point(left + step * i as f32, base - scale * v.unwrap());
                    let mid = (q.x + p.x) * 0.5;
                    for path in [&mut stroke, &mut area] {
                        path.cubic_bezier_to(q, point(mid, p.y), point(mid, q.y));
                    }
                    p = q;
                }
                area.line_to(point(p.x, base));
                area.line_to(point(left, base));
                area.close();
                let tint = Hsla::from(rgb(color));
                if let Ok(path) = area.build() {
                    window.paint_path(
                        path,
                        linear_gradient(
                            180.,
                            linear_color_stop(tint.opacity(0.5), 0.),
                            linear_color_stop(tint.opacity(0.02), 1.),
                        ),
                    );
                }
                if let Ok(path) = stroke.build() {
                    window.paint_path(path, rgb(color));
                }
            }
            if run.len() == 1 || offset == values.len() {
                window.paint_quad(
                    fill(
                        Bounds::new(p - point(px(1.4), px(1.4)), size(px(2.8), px(2.8))),
                        rgb(color),
                    )
                    .corner_radii(px(1.4)),
                );
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{HISTORY, INTERVAL, Monitor};
    #[test]
    fn reports_block_percentile_and_idle_gaps() {
        let mut monitor = Monitor::new();
        for us in 1..=100 {
            monitor.record(us as f32);
        }
        monitor.update(monitor.since + INTERVAL, Some(0.75));
        assert_eq!(
            monitor.lines.map(|l| l[HISTORY]),
            [Some(50.5), Some(99.), Some(75.), Some(2.)]
        );
        monitor.update(monitor.since + INTERVAL, None);
        assert_eq!(monitor.lines[0][HISTORY], None);
        assert_eq!(monitor.lines[1][HISTORY - 1], Some(99.));
    }
}
