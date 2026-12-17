package me.padej.rendertest.client.hud.audio;

import java.lang.foreign.MemorySegment;
import me.padej.metil.Metil;

/** Uses the existing WASAPI producer. Only the render thread publishes MusicState. */
final class MetilHud implements AutoCloseable {
    private static final int BLOCK = 512;
    private final Metil stream;
    private final int channels, rate;
    private final float[] zeros;
    private long first;
    private volatile long received;
    private long generation = -1, end = -1;
    private MusicState cached = MusicState.EMPTY;
    private float peak, pulse;

    MetilHud(int rate, int channels) {
        this.rate = rate;
        this.channels = channels;
        zeros = new float[BLOCK * channels];
        stream = new Metil(rate, channels, BLOCK, 256);
    }

    void accept(MemorySegment data, int frames, int flags) {
        if ((flags & 1) != 0) {
            stream.reset();
            first = 0;
        }
        for (int off = 0; off < frames;) {
            int n = Math.min(BLOCK, frames - off);
            if ((flags & 2) != 0) stream.process(zeros, n, first);
            else stream.process(off == 0 ? data : data.asSlice(4L * off * channels), n, first);
            first += n;
            off += n;
        }
        received = System.nanoTime();
    }

    // The host serializes readers and teardown, never the WASAPI writer.
    MusicState sample() {
        int count = stream.read();
        if (!stream.hasAudio() || System.nanoTime() - received > 200_000_000L) {
            cached = MusicState.EMPTY;
            pulse = peak = 0;
            end = -1;
            return cached;
        }
        if (generation != stream.generation()) {
            generation = stream.generation();
            cached = MusicState.EMPTY;
            end = -1;
            pulse = peak = 0;
        }
        if (stream.endFrame() == end && count == 0) return cached;
        float dt = end < 0 ? .016f : (stream.endFrame() - end) / (float)rate;
        end = stream.endFrame();
        float[] bands = new float[32];
        peak = Math.max(.015f, peak * (float)Math.exp(-dt/2));
        float decay = (float)Math.exp(-dt/.12);
        for (int i=0; i<32; i++) peak = Math.max(peak, stream.band(i));
        for (int i=0; i<32; i++) {
            float value = stream.band(i) / peak;
            bands[i] = Math.max(value, cached.bands[i] * decay);
        }
        pulse *= (float)Math.exp(-dt/.10);
        for (int i=0; i<count; i++) {
            double age = (end-stream.eventFrame(i))/(double)rate;
            pulse = Math.max(pulse, Math.min(1f, stream.eventStrength(i)*4f)*(float)Math.exp(-age/.10));
        }
        cached = new MusicState(bands, Math.min(1, stream.bass()/peak), Math.min(1, stream.mid()/peak),
            Math.min(1, stream.high()/peak), pulse, stream.bpm(), stream.phase());
        return cached;
    }

    public void close() { stream.close(); }
}
