use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};

pub(crate) struct Window<const N: usize> {
    history: Vec<[f32; N]>,
    cursor: usize,
    hann: [f32; N],
    fft: Arc<dyn RealToComplex<f32>>,
    input: Vec<f32>,
    output: Vec<Complex32>,
    scratch: Vec<Complex32>,
    bins: Vec<f32>,
}

impl<const N: usize> Window<N> {
    pub(crate) fn new(channels: usize) -> Self {
        let fft = RealFftPlanner::new().plan_fft_forward(N);
        Self {
            history: vec![[0.0; N]; channels],
            cursor: 0,
            hann: std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f32 / N as f32).cos()),
            input: fft.make_input_vec(),
            output: fft.make_output_vec(),
            scratch: fft.make_scratch_vec(),
            bins: vec![0.0; N / 2 + 1],
            fft,
        }
    }

    pub(crate) fn push(&mut self, frame: &[f32]) {
        debug_assert_eq!(frame.len(), self.history.len());
        for (channel, &sample) in self.history.iter_mut().zip(frame) {
            channel[self.cursor] = sample;
        }
        self.cursor = (self.cursor + 1) % N;
    }

    pub(crate) fn reset(&mut self) {
        self.history.fill([0.0; N]);
        self.cursor = 0;
    }

    /// One-sided peak amplitudes, combined across channels in the power domain.
    pub(crate) fn magnitudes(&mut self) -> &[f32] {
        self.bins.fill(0.0);
        for channel in &self.history {
            let (recent, older) = channel.split_at(self.cursor);
            for ((dst, weight), sample) in self
                .input
                .iter_mut()
                .zip(&self.hann)
                .zip(older.iter().chain(recent))
            {
                *dst = weight * sample;
            }
            self.fft
                .process_with_scratch(&mut self.input, &mut self.output, &mut self.scratch)
                .expect("FFT buffers were created by this plan");
            for (power, coefficient) in self.bins.iter_mut().zip(&self.output) {
                *power += coefficient.norm_sqr();
            }
        }
        // Periodic Hann has coherent gain 1/2. Only interior bins have a mirror.
        let scale = 4.0 / (N as f32 * (self.history.len() as f32).sqrt());
        for bin in &mut self.bins {
            *bin = bin.sqrt() * scale;
        }
        self.bins[0] *= 0.5;
        self.bins[N / 2] *= 0.5;
        &self.bins
    }
}

pub(crate) struct Bands {
    edges: [usize; 33],
    low_end: usize,
    mid_end: usize,
}

impl Bands {
    pub(crate) fn new(sample_rate: u32) -> Self {
        let bin = |hz: f32| (hz * 2048.0 / sample_rate as f32).ceil() as usize;
        // Low frequencies cannot be resolved more finely than one bin.
        let mut edges = [0; 33];
        edges[0] = bin(20.0);
        for i in 1..32 {
            let hz = 20.0 * 1000.0_f32.powf(i as f32 / 32.0);
            edges[i] = bin(hz).max(edges[i - 1] + 1);
        }
        edges[32] = bin(20000.0);
        Self {
            edges,
            low_end: bin(250.0),
            mid_end: bin(4000.0),
        }
    }

    pub(crate) fn measure(&self, magnitudes: &[f32]) -> ([f32; 32], f32, f32, f32) {
        let peak =
            |start: usize, end: usize| magnitudes[start..end].iter().copied().fold(0.0, f32::max);
        (
            std::array::from_fn(|i| peak(self.edges[i], self.edges[i + 1])),
            peak(self.edges[0], self.low_end),
            peak(self.low_end, self.mid_end),
            peak(self.mid_end, self.edges[32]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antiphase_tone_preserves_peak_after_wraparound() {
        let mut window = Window::<2048>::new(2);
        for i in 0..2150 {
            let sample = 0.75 * (TAU * 4.0 * i as f32 / 2048.0).sin();
            window.push(&[sample, -sample]);
        }
        let bins = window.magnitudes();
        assert!((bins[4] - 0.75).abs() < 1e-5);
        assert!((bins[5] - 0.375).abs() < 1e-5);
        for rate in [44100, 48000] {
            let bands = Bands::new(rate);
            assert!(bands.edges.windows(2).all(|pair| pair[0] < pair[1]));
            let (spectrum, bass, mid, high) = bands.measure(bins);
            assert_eq!(spectrum[3], bins[4]);
            assert_eq!(bass, bins[4]);
            assert!(mid < 1e-5 && high < 1e-5);
        }
    }

    #[test]
    fn reset_restores_zero_padded_history() {
        let mut window = Window::<512>::new(1);
        for _ in 0..512 {
            window.push(&[1.0]);
        }
        assert!((window.magnitudes()[0] - 1.0).abs() < 1e-5);
        window.reset();
        window.push(&[1.0]);
        for _ in 0..255 {
            window.push(&[0.0]);
        }
        let bins = window.magnitudes();
        assert!((bins[1] - 4.0 / 512.0).abs() < 1e-6);
        assert_eq!(bins[0], bins[256]);
    }
}
