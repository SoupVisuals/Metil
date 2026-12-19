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
    reading: Emotion,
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
    // Apply hysteresis to the decision and the radar geometry together.
    // Keep measured V/A intact even during a long near-tie.
    fn classify(e: Emotion, previous: Option<&str>) -> (&'static str, f32) {
        let label = e.label();
        let base = e.valence_boundary();
        if !matches!(label, "Calm" | "Melancholy") {
            return (label, base);
        }
        let bias = match previous {
            Some("Calm") => -0.04,
            Some("Melancholy") => 0.02,
            _ => -0.02,
        };
        // Taper the adjustment away as energy approaches the upper half.
        let split = base + bias * ((0.5 - e.arousal) / 0.1).clamp(0., 1.);
        let label = if e.valence >= split {
            "Calm"
        } else {
            "Melancholy"
        };
        (label, split)
    }

    fn new(e: Emotion, previous: Option<&str>) -> Self {
        let (label, split) = Self::classify(e, previous);
        let active = AXES.iter().position(|axis| axis.0 == label).unwrap();
        let y = (e.arousal - 0.5) * 2.;
        let radius = e.neutral_distance();
        // Scale both sides of the current valence split to [-1, 1].
        let x = (e.valence - split) / if e.valence < split { split } else { 1. - split };
        // Geometric affinities in V/A space, not model probabilities.
        let quadrant = |u: f32, v: f32| ((1. + u) * (1. + v) * 0.25).sqrt();
        let strongest = quadrant(x.abs(), y.abs());
        let neutral = if radius < 1. {
            strongest + (1. - strongest) * (1. - radius)
        } else {
            strongest * (0.8 * (1. - radius)).exp()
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
        let (label, name, colors) = AXES[active];
        Self {
            reading: e,
            label: (label, colors[1]),
            name,
            weights,
            colors,
            active,
        }
    }
}

// Filter V/A once, before choosing the label, axis and gradient. The renderer
// blends the scene colors independently, without delaying the palette choice.
#[derive(Default)]
pub struct Tracker {
    current: Option<Profile>,
    filtered: Option<Emotion>,
    pending: Option<(usize, f32)>,
    missing: f32,
    neural: bool,
}

impl Tracker {
    pub fn neural_estimate(&self) -> Option<Emotion> {
        self.current.filter(|_| self.neural).map(|p| p.reading)
    }

    pub fn update(&mut self, input: Option<Emotion>, neural: bool, dt: f32) -> Option<Profile> {
        if input.is_none() || (self.neural && !neural) {
            self.missing += dt;
            self.pending = None;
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
        let target = input?;
        if self.neural != neural {
            // Spectral brightness and neural valence are different quantities.
            *self = Self {
                neural,
                ..Self::default()
            };
        }
        let e = self.filtered.get_or_insert(target);
        let distance = (target.valence - 0.5).hypot(target.arousal - 0.5);
        let tau = if distance < 0.14 { 1.0 } else { 0.35 };
        let k = 1. - (-dt / tau).exp();
        e.valence += (target.valence - e.valence) * k;
        e.arousal += (target.arousal - e.arousal) * k;
        // Smoothing across the moderate-energy band cannot create a motif.
        e.detached = target.playful_margin() > 0.;
        let previous = self.current.map(|p| p.label.0);
        let next = Profile::new(*e, previous);
        if let Some(shown) = self.current.filter(|p| p.active != next.active) {
            // Crossings can pass briefly through a third quadrant or Neutral.
            // Keep the entire previous reading together during confirmation.
            if Profile::classify(target, previous).0 != next.label.0 {
                self.pending = None;
                return self.current;
            }
            // Compare with every rival, including a third mood on the way.
            // The binary motif flag can vanish without any movement in V/A,
            // making the apparent lead over Playful misleadingly large.
            let close = next
                .weights
                .iter()
                .enumerate()
                .any(|(i, w)| i != next.active && next.weights[next.active] - w < 0.075);
            let last = shown.reading;
            let small_change =
                (last.valence - target.valence).hypot(last.arousal - target.arousal) < 0.14;
            let seconds = if close || small_change { 2.5 } else { 0.20 };
            let (axis, progress) = self.pending.get_or_insert((next.active, 0.));
            if *axis != next.active {
                *axis = next.active;
                *progress = 0.;
            }
            *progress += dt / seconds;
            if *progress < 1. {
                return self.current;
            }
        }
        self.pending = None;
        self.current = Some(next);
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
    fn assert_consistent(t: &Tracker, p: Profile) {
        let reading = t.neural_estimate().unwrap();
        assert_eq!(reading, p.reading);
        // A published reading must keep its category when evaluated again
        // with that category's exit threshold, including inside the band.
        assert_eq!(Profile::classify(reading, Some(p.label.0)).0, p.label.0);
        assert!(p.weights.iter().all(|&w| w <= p.weights[p.active] + 1e-5));
    }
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
    fn neutral_upbeat_near_ties_need_sustained_evidence() {
        for fps in [30, 60, 144] {
            let dt = 1. / fps as f32;
            for (start, other) in [(0.565, 0.58), (0.58, 0.565)] {
                let mut t = Tracker::default();
                let initial = t.update(sample(start, start), true, dt).unwrap();
                for value in [other, start].into_iter().cycle().take(12) {
                    for _ in 0..2 * fps {
                        let p = t.update(sample(value, value), true, dt).unwrap();
                        assert_eq!(p.colors, initial.colors);
                        assert_eq!(p.label, initial.label);
                        assert_consistent(&t, p);
                    }
                }
                for _ in 0..4 * fps {
                    t.update(sample(other, other), true, dt);
                }
                assert_ne!(t.current.unwrap().colors, initial.colors);
            }
        }
    }
    #[test]
    fn high_energy_near_ties_do_not_flicker_between_tense_and_upbeat() {
        for (start, other, label) in [(0.55, 0.59, "Tense"), (0.59, 0.55, "Upbeat")] {
            let mut t = Tracker::default();
            t.update(sample(start, 0.8), true, 0.02);
            for v in [other, start].into_iter().cycle().take(12) {
                for _ in 0..100 {
                    let p = t.update(sample(v, 0.8), true, 0.02).unwrap();
                    assert_eq!(p.label.0, label);
                }
            }
            for _ in 0..160 {
                t.update(sample(other, 0.8), true, 0.02);
            }
            assert_ne!(t.current.unwrap().label.0, label);
        }
    }

    #[test]
    fn lofi_near_ties_keep_the_palette_while_readings_change() {
        for fps in [30, 60, 144] {
            let dt = 1. / fps as f32;
            for (start, expected, clear, new_label) in [
                (0.356, "Calm", 0.29, "Melancholy"),
                (0.29, "Melancholy", 0.41, "Calm"),
            ] {
                let mut t = Tracker::default();
                let first = t.update(sample(start, 0.35), true, dt).unwrap();
                assert_eq!(first.label.0, expected);
                for v in [0.37, 0.356, 0.33, 0.375, 0.36] {
                    // Each plateau outlasts the ordinary 2.5 s confirmation.
                    for _ in 0..8 * fps {
                        let p = t.update(sample(v, 0.35), true, dt).unwrap();
                        assert_eq!(p.label, first.label);
                        assert_eq!(p.colors, first.colors);
                        assert_consistent(&t, p);
                    }
                    assert!((t.neural_estimate().unwrap().valence - v).abs() < 0.001);
                }
                for _ in 0..4 * fps {
                    t.update(sample(clear, 0.35), true, dt);
                }
                assert_eq!(t.current.unwrap().label.0, new_label);
            }
        }
    }

    #[test]
    fn close_background_scores_and_intermittent_motifs_keep_one_palette() {
        let playful = Some(Emotion {
            valence: 0.70,
            arousal: 0.68,
            detached: true,
        });
        let upbeat = sample(0.70, 0.68);
        let calm = sample(0.40, 0.35);
        let sad = sample(0.30, 0.35);
        for (start, other) in [
            (calm, sad),
            (sad, calm),
            (playful, upbeat),
            (upbeat, playful),
        ] {
            let mut t = Tracker::default();
            let initial = t.update(start, true, 0.02).unwrap();
            for value in [other, start].into_iter().cycle().take(10) {
                for _ in 0..100 {
                    let p = t.update(value, true, 0.02).unwrap();
                    assert_eq!(p.colors, initial.colors);
                    assert_consistent(&t, p);
                }
            }
            for _ in 0..170 {
                t.update(other, true, 0.02);
            }
            assert_eq!(t.current.unwrap().label.0, other.unwrap().label());
            assert_ne!(t.current.unwrap().colors, initial.colors);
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
    fn screenshot_and_reverse_transition_use_one_palette() {
        for fps in [30, 60, 144] {
            let mut t = Tracker::default();
            let dt = 1. / fps as f32;
            for (v, a, axis, name) in [
                (0.5, 0.5, 3, "Иней"),
                (0.73, 0.75, 0, "Закат"),
                (0.21, 0.24, 4, "Орхидея"),
                (0.73, 0.75, 0, "Закат"),
            ] {
                for _ in 0..fps {
                    let profile = t.update(sample(v, a), true, dt).unwrap();
                    let (label, palette, colors) = super::AXES[profile.active];
                    assert_eq!(profile.label, (label, colors[1]));
                    assert_eq!(profile.name, palette);
                    assert_eq!(profile.colors, colors);
                    assert_consistent(&t, profile);
                }
                let shown = t.current.unwrap();
                assert_eq!(shown.active, axis);
                assert_eq!(shown.name, name);
            }
        }
    }

    #[test]
    fn neural_result_replaces_spectral_guess_immediately() {
        let mut t = Tracker::default();
        t.update(sample(0.5, 0.5), false, 0.02);
        let p = t.update(sample(0.73, 0.75), true, 0.02).unwrap();
        assert_eq!(p.label, ("Upbeat", 0xff964e));
        assert_eq!(p.name, "Закат");
        assert_eq!(p.colors, [0xff597d, 0xff964e]);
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
        for _ in 0..250 {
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
                    let p = Profile::new(
                        Emotion {
                            valence: i as f32 / 40.,
                            arousal: j as f32 / 40.,
                            detached,
                        },
                        None,
                    );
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
