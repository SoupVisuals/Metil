use crate::mood::Emotion;
use gpui::{prelude::*, *};

// Clockwise from the top of the radar. Each mood owns one gradient.
const AXES: [(&str, &str, [u32; 2]); 6] = [
    ("Upbeat", "Закат", [0xff597d, 0xff964e]),
    ("Playful", "Лимонад", [0x61ebdb, 0xffea68]),
    ("Calm", "Лагуна", [0x317bff, 0x32efe9]),
    ("Neutral", "Иней", [0xe5efff, 0x899fcc]),
    ("Melancholy", "Орхидея", [0xfd76ec, 0x794aff]),
    ("Tense", "Уголь и золото", [0x454155, 0xffc34d]),
];

#[derive(Clone, Copy)]
pub struct Profile {
    pub label: (&'static str, u32),
    pub name: &'static str,
    pub weights: [f32; 6],
    pub colors: [u32; 2],
    pub active: usize,
}

pub fn channels(color: u32) -> [f32; 4] {
    [16, 8, 0, 24].map(|shift| ((color >> shift) & 255u32) as f32 / 255.)
}

impl Profile {
    // The palette is deliberately slow. Never use its hold timer for the
    // marker or the live caption: both must describe the plotted values.
    pub fn leader(&self) -> usize {
        (0..self.weights.len()).fold(self.active, |best, i| {
            if self.weights[i] > self.weights[best] {
                i
            } else {
                best
            }
        })
    }

    pub fn live_label(&self) -> (&'static str, u32) {
        let axis = &AXES[self.leader()];
        (axis.0, axis.2[1])
    }

    pub fn new(e: Emotion) -> Self {
        let label = e.label();
        let active = AXES.iter().position(|axis| axis.0 == label.0).unwrap();
        let x = (e.valence - 0.5) * 2.;
        let y = (e.arousal - 0.5) * 2.;
        let radius = x.hypot(y);
        // Geometric affinities in V/A space, not model probabilities.
        let quadrant = |u: f32, v: f32| ((1. + u) * (1. + v) * 0.25).sqrt();
        let strongest = quadrant(x.abs(), y.abs());
        // The neutral disk ends at radius 0.085 in the original V/A scale.
        let neutral = if radius < 0.17 {
            strongest + (1. - strongest) * (1. - radius / 0.17)
        } else {
            strongest * (-4. * (radius - 0.17)).exp()
        };
        let playful = if e.detached {
            let margin = e.playful_margin();
            strongest.max(neutral) * (1. + margin * 2.).clamp(0.1, 1.6)
        } else {
            0.24 * quadrant(x, y)
        };
        let mut weights = [
            quadrant(x, y),
            playful,
            quadrant(x, -y),
            neutral,
            quadrant(-x, -y),
            quadrant(-x, y),
        ];
        let scale = playful.max(1.);
        weights.iter_mut().for_each(|w| *w /= scale);
        let (_, name, colors) = AXES[active];
        Self {
            label,
            name,
            weights,
            colors,
            active,
        }
    }
}

// The scene palette follows only sustained changes. The live caption
// and marker follow the same smoothed weights as the radar.
#[derive(Default)]
pub struct Tracker {
    current: Option<Profile>,
    candidate: Option<(usize, f32)>,
    remaining: f32,
    missing: f32,
    neural: bool,
    last_neural: Option<Emotion>,
}

impl Tracker {
    pub fn neural_estimate(&self) -> Option<Emotion> {
        self.last_neural
    }

    pub fn update(&mut self, input: Option<Emotion>, neural: bool, dt: f32) -> Option<Profile> {
        self.remaining = (self.remaining - dt).max(0.);
        if input.is_none() || (self.neural && !neural) {
            self.missing += dt;
            self.candidate = None;
            // A local MERT slot can still be in flight at playback time.
            if self.missing < 1.2 {
                return self.current;
            }
            if input.is_none() {
                *self = Self::default();
                return None;
            }
        }
        self.missing = 0.;
        self.last_neural = if neural { input } else { None };
        let next = Profile::new(input?);
        if self.neural != neural {
            self.neural = neural;
            self.candidate = None;
        }
        if self.current.is_none() {
            self.current = Some(next);
            self.candidate = None;
            return self.current;
        }
        let shown = self.current.as_mut()?;
        for (w, target) in shown.weights.iter_mut().zip(next.weights) {
            *w += (target - *w) * (1. - (-dt / 0.42).exp());
        }
        if shown.active == next.active {
            self.candidate = None;
        } else {
            let runner_up = next
                .weights
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != next.active)
                .map(|(_, w)| *w)
                .fold(0., f32::max);
            let margin = next.weights[next.active] - runner_up;
            let lead = next.weights[next.active] - next.weights[shown.active];
            // Confirm the candidate during the hold, so a sustained change
            // can be displayed immediately once the minimum interval ends.
            if lead < 0.035 {
                self.candidate = None;
                return self.current;
            }
            let required = match next.label.0 {
                "Neutral" | "Playful" => 3.,
                _ if margin > 0.18 => 1.2,
                _ => 2.4,
            };
            let (axis, progress) = self.candidate.get_or_insert((next.active, 0.));
            if *axis != next.active {
                *axis = next.active;
                *progress = 0.;
            }
            *progress += dt / required;
            if self.remaining == 0.
                && *progress >= 1.
                && shown.weights[next.active] > shown.weights[shown.active]
            {
                self.remaining = 12.;
                *shown = Profile {
                    weights: shown.weights,
                    ..next
                };
                self.candidate = None;
            }
        }
        self.current
    }
}

// Adapted from ui-kit/gpui/src/charts/polar.rs. Draw in GPUI logical
// pixels so the animated markers don't require a new bitmap each frame.
pub fn view(weights: [f32; 6], active: Option<usize>, colors: [u32; 2]) -> impl IntoElement {
    let direction = |i: usize| {
        let angle = (i as f32 / 6. - 0.25) * std::f32::consts::TAU;
        (angle.cos(), angle.sin())
    };
    let accent = colors[1];
    div()
        .relative()
        .w(px(248.))
        .h(px(132.))
        .flex_none()
        .child(
            canvas(
                |_, _, _| (),
                move |bounds, (), window, _| {
                    let center = bounds.center();
                    let vertex = |i: usize, r: f32| {
                        let (x, y) = direction(i);
                        center + point(px(x * r * 46.), px(y * r * 46.))
                    };
                    let polygon = |mut path: PathBuilder, values: [f32; 6]| {
                        path.move_to(vertex(0, values[0]));
                        for (i, v) in values.iter().enumerate().skip(1) {
                            path.line_to(vertex(i, *v));
                        }
                        path.close();
                        path.build()
                    };
                    let mut grid = PathBuilder::stroke(px(1.));
                    for i in 0..6 {
                        grid.move_to(center);
                        grid.line_to(vertex(i, 1.));
                    }
                    if let Ok(path) = grid.build() {
                        window.paint_path(path, rgb(0x273345));
                    }
                    for level in 1..=4 {
                        if let Ok(path) =
                            polygon(PathBuilder::stroke(px(1.)), [level as f32 / 4.; 6])
                        {
                            window.paint_path(path, rgb(0x304057));
                        }
                    }
                    if active.is_none() {
                        return;
                    }
                    if let Ok(path) = polygon(PathBuilder::fill(), weights) {
                        window.paint_path(
                            path,
                            linear_gradient(
                                90.,
                                linear_color_stop(Hsla::from(rgb(colors[0])).opacity(0.38), 0.),
                                linear_color_stop(Hsla::from(rgb(accent)).opacity(0.20), 1.),
                            ),
                        );
                    }
                    if let Ok(path) = polygon(PathBuilder::stroke(px(1.7)), weights) {
                        window.paint_path(path, rgb(accent));
                    }
                    for (i, v) in weights.into_iter().enumerate() {
                        let r = px(if active == Some(i) { 3.6 } else { 2.5 });
                        let p = vertex(i, v);
                        window.paint_quad(
                            fill(
                                Bounds::new(p - point(r, r), size(r * 2., r * 2.)),
                                rgb(if active == Some(i) { 0xffffff } else { accent }),
                            )
                            .corner_radii(r),
                        );
                    }
                },
            )
            .size_full(),
        )
        .children(AXES.into_iter().enumerate().map(|(i, (name, _, _))| {
            let (x, y) = direction(i);
            div()
                .absolute()
                .left(px(84. + x * 102.))
                .top(px(58. + y * 57.))
                .w(px(80.))
                .text_center()
                .font_family("Segoe UI")
                .text_size(px(11.))
                .line_height(px(16.))
                .text_color(rgb(if active == Some(i) { accent } else { 0x95a8c3 }))
                .child(name)
        }))
}

#[cfg(test)]
mod tests {
    use super::{Emotion, Profile, Tracker};
    fn sample(v: f32, a: f32) -> Option<Emotion> {
        Some(Emotion {
            valence: v,
            arousal: a,
            detached: false,
        })
    }
    #[test]
    fn five_way_jitter_keeps_neutral_and_its_palette() {
        for fps in [30, 60, 144] {
            let mut t = Tracker::default();
            let dt = 1. / fps as f32;
            let initial = t.update(sample(0.5, 0.5), true, dt).unwrap();
            for (x, y) in [
                (0.57, 0.57),
                (0.43, 0.57),
                (0.50, 0.51),
                (0.43, 0.43),
                (0.57, 0.43),
            ]
            .into_iter()
            .cycle()
            .take(20)
            {
                for _ in 0..fps {
                    let p = t.update(sample(x, y), true, dt).unwrap();
                    assert_eq!(p.label, initial.label);
                    assert_eq!(p.colors, initial.colors);
                }
            }
        }
    }
    #[test]
    fn sustained_changes_work_in_both_directions() {
        for (from, to, label) in [(0.2, 0.8, "Upbeat"), (0.8, 0.2, "Melancholy")] {
            let mut t = Tracker::default();
            t.update(sample(from, from), true, 0.02);
            for _ in 0..70 {
                t.update(sample(to, to), true, 0.02);
            }
            assert_eq!(t.current.unwrap().label.0, label);
        }
    }

    #[test]
    fn caption_and_marker_follow_the_plot_during_a_palette_hold() {
        let mut t = Tracker::default();
        t.update(sample(0.2, 0.2), true, 0.02);
        for _ in 0..90 {
            t.update(sample(0.85, 0.8), true, 0.02);
        }
        for _ in 0..100 {
            t.update(sample(0.2, 0.2), true, 0.02);
        }
        let shown = t.current.unwrap();
        assert_eq!(shown.label.0, "Upbeat");
        assert_eq!(shown.live_label().0, "Melancholy");
        assert_eq!(shown.leader(), 4);
        assert!(
            shown
                .weights
                .iter()
                .all(|&v| v <= shown.weights[shown.leader()])
        );
    }

    #[test]
    fn palette_changes_are_at_least_twelve_seconds_apart() {
        for fps in [30, 60, 144] {
            let mut tracker = Tracker::default();
            let mut last = None;
            let mut changes = Vec::new();
            for frame in 0..120 * fps {
                let x = if (frame / fps / 4) % 2 == 0 { 0.2 } else { 0.8 };
                let p = tracker
                    .update(sample(x, x), (frame / fps) % 7 < 5, 1. / fps as f32)
                    .unwrap();
                if last.replace(p.colors).is_some_and(|c| c != p.colors) {
                    changes.push(frame);
                }
            }
            assert!(changes.len() >= 3, "{fps}: {changes:?}");
            assert!(changes.windows(2).all(|w| w[1] - w[0] >= 12 * fps));
        }
    }
    #[test]
    fn missing_neural_slot_does_not_flash_spectral_label() {
        let mut t = Tracker::default();
        t.update(sample(0.8, 0.8), true, 0.02);
        for _ in 0..50 {
            assert_eq!(
                t.update(sample(0.2, 0.2), false, 0.02).unwrap().label.0,
                "Upbeat"
            );
        }
        for _ in 0..80 {
            t.update(sample(0.2, 0.2), false, 0.02);
        }
        assert_eq!(t.current.unwrap().label.0, "Melancholy");
        assert!(t.neural_estimate().is_none());
        for _ in 0..70 {
            t.update(None, false, 0.02);
        }
        assert!(t.current.is_none());
    }
    #[test]
    fn weak_but_persistent_change_is_accepted() {
        let mut t = Tracker::default();
        t.update(sample(0.5, 0.5), true, 0.02);
        for _ in 0..135 {
            t.update(sample(0.58, 0.58), true, 0.02);
        }
        assert_eq!(t.current.unwrap().label.0, "Upbeat");
    }
    #[test]
    fn leading_axis_matches_label_and_all_gradients_are_reachable() {
        let mut gradients = std::collections::HashMap::new();
        for i in 0..=40 {
            for j in 0..=40 {
                for detached in [true, false] {
                    let p = Profile::new(Emotion {
                        valence: i as f32 / 40.,
                        arousal: j as f32 / 40.,
                        detached,
                    });
                    let gradient = (p.name, p.colors);
                    assert_eq!(*gradients.entry(p.label.0).or_insert(gradient), gradient);
                    for w in p.weights {
                        assert!((0.0..=1.).contains(&w) && w <= p.weights[p.active] + 1e-5);
                    }
                }
            }
        }
        assert_eq!(gradients.len(), 6);
        assert_eq!(
            gradients
                .values()
                .map(|g| g.1)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            6
        );
    }
}
