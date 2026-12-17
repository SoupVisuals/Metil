"""Generate a build-only overlay. Never write to the source checkout of RenderTest."""
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) / "src/main/java/me/padej/rendertest/client/hud/audio/SystemAudioCapture.java"
text = src.read_text(encoding="utf-8")
out = root / "target/render-overlay"
out.mkdir(parents=True, exist_ok=True)


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError("RenderTest source changed near " + old)
    text = text.replace(old, new)


replace("    private static void run() {", """    private static MetilHud hud;

    private static void run() {
        MetilHud bridge = null;""")
replace("        return state;", """        synchronized (LOCK) {
            return hud == null ? state : running ? hud.sample() : MusicState.EMPTY;
        }""")
replace("            System.arraycopy(published,", """            if (hud != null) {
                System.arraycopy(running ? hud.sample().bands : MusicState.EMPTY.bands, 0, out, 0, Math.min(out.length, BANDS));
                return;
            }
            System.arraycopy(published,""")
replace("            check((int) startH.invoke(client),", """            if (Boolean.getBoolean("metil.enabled") && (sampleRate == 44100 || sampleRate == 48000)
                    && (channels == 1 || channels == 2)) {
                try {
                    bridge = new MetilHud(sampleRate, channels);
                    synchronized (LOCK) { hud = bridge; }
                    LOGGER.info("[Metil] HUD using existing WASAPI capture");
                } catch (LinkageError | RuntimeException unavailable) {
                    LOGGER.warn("[Metil] using Java analysis", unavailable);
                }
            }
            check((int) startH.invoke(client),""")
replace("                    for (int f = 0; f < frames; f++) {", """                    try {
                        if (bridge != null) {
                            bridge.accept(data, frames, pFlags.get(JAVA_INT, 0));
                        } else for (int f = 0; f < frames; f++) {""")
replace('                    check((int) releaseBuffer.invoke(capture, frames), "ReleaseBuffer");',
        '''                    } finally {
                        check((int) releaseBuffer.invoke(capture, frames), "ReleaseBuffer");
                    }''')
replace("if (now - lastFft > 25_000_000L)", "if (bridge == null && now - lastFft > 25_000_000L)")
replace("        } finally {\n            running = false;", """        } finally {
            if (bridge != null) {
                synchronized (LOCK) { if (hud == bridge) hud = null; }
                bridge.close();
            }
            running = false;""")
(out / src.name).write_text(text, encoding="utf-8")
for file in ("Metil.java", "rendertest/MetilHud.java"):
    shutil.copyfile(root / "java" / file, out / Path(file).name)
