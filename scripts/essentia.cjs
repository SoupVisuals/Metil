const fs = require("node:fs");
const {Essentia, EssentiaWASM} = require("../target/ess-js/node_modules/essentia.js");
const e = new Essentia(EssentiaWASM);
const raw = fs.readFileSync(process.argv[2]);
const stereo = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
const mono = new Float32Array(stereo.length / 2);
for (let i = 0; i < mono.length; i++)
    mono[i] = (stereo[2*i] + stereo[2*i+1]) / 2;
const signal = e.arrayToVector(mono);
const {bpm, confidence, ticks} = e.RhythmExtractor2013(signal);
const {onsets, onsetRate} = e.OnsetRate(signal);
const beats_s = Array.from(e.vectorToArray(ticks));
const onsets_s = Array.from(e.vectorToArray(onsets));
// Measure energy and positive spectral flux on a 10 ms grid.
const rms = [], flux = [];
const window = new Float32Array(1024);
const hann = window.map((_, i) => 0.5 - 0.5 * Math.cos(2*Math.PI*i/1023));
let previous = new Float32Array(513);
for (let i = 0; i < mono.length; i += 441) {
    let power = 0;
    for (let j = 0; j < window.length; j++) {
        const x = mono[i+j-512] || 0;
        window[j] = x * hann[j];
        power += x*x;
    }
    rms.push(Math.round(Math.sqrt(power/1024)*10000)/10000);
    const input = e.arrayToVector(window);
    const {spectrum} = e.Spectrum(input);
    const bins = e.vectorToArray(spectrum);
    let rise = 0;
    for (let j = 1; j < bins.length; j++) {
        rise += Math.max(0, bins[j]-previous[j])**2;
        previous[j] = bins[j];
    }
    flux.push(Math.round(Math.sqrt(rise)*100)/100);
    input.delete();
    spectrum.delete();
}
const local_bpm = [], strength = [], jitter_ms = [];
for (let i = 0; i < beats_s.length; i++) {
    const lo = Math.max(0,i-4), hi = Math.min(beats_s.length-1,i+4);
    const period = (beats_s[hi]-beats_s[lo])/(hi-lo);
    local_bpm.push(Math.round(6000/period)/100);
    let error = 0;
    for (let j = lo; j < hi; j++) error += (beats_s[j+1]-beats_s[j]-period)**2;
    jitter_ms.push(Math.round(1000*Math.sqrt(error/(hi-lo))));
    const k = Math.round(100*beats_s[i]);
    strength.push(Math.max(0,...flux.slice(Math.max(0,k-5),k+6)));
}
console.log(JSON.stringify({version:e.version, bpm, confidence, beats_s, onsets_s,
    onsetRate, local_bpm, strength, jitter_ms, hop_ms:10, rms, flux}));
