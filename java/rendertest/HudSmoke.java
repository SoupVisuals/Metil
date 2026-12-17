package me.padej.rendertest.client.hud.audio;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

public final class HudSmoke {
    public static void main(String[] args) {
        try (var arena = Arena.ofConfined(); var hud = new MetilHud(48000, 2)) {
            var data = arena.allocate(960 * 8, 4);
            float peak = 0;
            for (int packet = 0; packet < 400; packet++) {
                data.fill((byte)0);
                if (packet % 25 == 0) {
                    data.set(JAVA_FLOAT, 0, 1);
                    data.set(JAVA_FLOAT, 4, -1);
                }
                hud.accept(data, 960, 0);
                MusicState state = hud.sample();
                peak = Math.max(peak, state.pulse);
                for (float v : state.bands)
                    if (!(v >= 0 && v <= 1)) throw new AssertionError("band");
            }
            MusicState music = hud.sample();
            if (!(peak > 0 && Math.abs(music.bpm - 120) < 1))
                throw new AssertionError("peak=" + peak + " bpm=" + music.bpm);
            for (int i = 0; i < 25; i++) {
                hud.accept(MemorySegment.NULL, 960, 2);
                if (!(hud.sample().pulse < .02f)) throw new AssertionError("missing hit");
            }
            hud.accept(MemorySegment.NULL, 960, 3);
            MusicState reset = hud.sample();
            if (reset.pulse != 0 || reset.bpm != 0) throw new AssertionError("reset");
            for (float v : reset.bands) if (v != 0) throw new AssertionError("old spectrum");
            System.out.println("Metil HUD OK");
        }
    }
}
