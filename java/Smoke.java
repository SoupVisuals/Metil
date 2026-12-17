package me.padej.metil;

import java.lang.foreign.*;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;

public final class Smoke {
    static void require(boolean ok) {
        if (!ok) throw new AssertionError();
    }
    static void rejects(Runnable call) {
        try { call.run(); throw new AssertionError("invalid call accepted"); }
        catch (IllegalArgumentException | IndexOutOfBoundsException | IllegalStateException expected) { }
    }
    static void buffers() {
        try (var arena = Arena.ofConfined(); var m = new Metil(48000, 2, 256, 1)) {
            require(m.read() == 0 && !m.hasAudio() && !m.hasBeat() && !m.hasRhythm());
            float[] pcm = new float[512];
            rejects(() -> m.process(pcm, 0, 0));
            rejects(() -> m.process(pcm, 257, 0));
            rejects(() -> m.process(new float[3], 2, 0));
            rejects(() -> m.process(arena.allocate(12, 4), 2, 0));
            rejects(() -> m.process(arena.allocate(18, 4).asSlice(1), 2, 0));
            pcm[0] = Float.NaN;
            rejects(() -> m.process(pcm, 256, 0));
            for (int i=0; i<512; i+=2) { pcm[i]=.5f; pcm[i+1]=-.5f; }
            m.process(pcm, 256, 0);
            rejects(() -> m.process(pcm, 256, 300));
            m.read();
            require(m.endFrame()==256 && m.rms()==.5f && m.peak()==.5f && m.energy()==.25f);
            m.reset();
            require(m.read()==0 && !m.hasAudio() && m.generation()==1);
            Arrays.fill(pcm, 0);
            for (int i=0; i<1500; ++i) {
                int pos = i * 256;
                int hit = (24000 - pos % 24000) % 24000;
                if (hit < 256) pcm[hit*2] = pcm[hit*2+1] = 1;
                m.process(pcm, 256, pos);
                if (hit < 256) pcm[hit*2] = pcm[hit*2+1] = 0;
            }
            int total=0;
            long last=-1;
            while (m.read()!=0) {
                require(m.eventGeneration(0)==1 && m.eventFrame(0)>last && m.eventStrength(0)>0);
                last=m.eventFrame(0);
                ++total;
            }
            require(total>8 && m.hasBeat() && m.hasRhythm() && Math.abs(m.bpm()-120)<1 && m.droppedOnsets()==0);
            m.reset();
            m.process(arena.allocate(2048, 4).fill((byte)0), 256, 8000);
            require(m.read()==0 && m.endFrame()==8256 && m.beatCount()==0 && m.peak()==0);
        }
        Metil closed = new Metil(44100,1,64,0);
        closed.close();
        closed.close();
        rejects(closed::read);
        rejects(closed::reset);
    }

    static void concurrent() throws InterruptedException {
        try (var m = new Metil(44100, 1, 256, 64)) {
            AtomicReference<Throwable> failed = new AtomicReference<>();
            Thread writer = Thread.ofPlatform().start(() -> {
                try {
                    float[] pcm=new float[256];
                    for (int i=0; i<5000; i++) {
                        if (i>0 && i%1000==0) m.reset();
                        pcm[0]=i%60==0 ? 1 : 0;
                        m.process(pcm,256,(i%1000)*256L);
                    }
                } catch (Throwable t) { failed.set(t); }
            });
            long gen=0, end=0;
            try {
                do {
                    int count=m.read();
                    require(m.generation()>gen || (m.generation()==gen && m.endFrame()>=end));
                    gen=m.generation(); end=m.endFrame();
                    for(int i=0;i<count;i++) require(m.eventGeneration(i)==gen && m.eventFrame(i)<end);
                } while(writer.isAlive());
            } finally { writer.join(); }
            if(failed.get()!=null) throw new AssertionError(failed.get());
            m.read();
            require(m.endFrame()==256000 && m.generation()==4);
        }
    }

    public static void main(String[] args) throws InterruptedException {
        buffers();
        concurrent();
        System.out.println("Metil FFM smoke OK");
    }
}
