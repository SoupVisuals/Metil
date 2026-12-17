package me.padej.metil;

import java.lang.foreign.*;
import java.util.Arrays;
import java.util.Locale;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

/** Single-threaded latency check, including readback at roughly 60 Hz. */
public final class Benchmark {
    public interface Baseline {
        void feed(float[] samples, int frames);
        float read();
    }

    private static final int WARM = 2500, RUN = 10000;
    private static volatile float sink;

    private static void run(int rate, int[] blocks, String mode) throws Exception {
        long[] times = new long[RUN];
        float[] signal = new float[(rate+512)*2];
        for (int i=0; i<rate+512; i++) {
            double t=(i%rate)/(double)rate;
            float kick=(float)(.6*Math.exp(-24*(t%.5))*Math.sin(2*Math.PI*80*t));
            signal[2*i]=kick + .2f*(float)Math.sin(2*Math.PI*440*t);
            signal[2*i+1]=kick + .2f*(float)Math.sin(2*Math.PI*660*t);
        }
        boolean java = mode.equals("java"), direct = mode.equals("direct");
        Baseline baseline = java ? (Baseline) Class.forName("me.padej.metil.RenderBaseline")
            .getConstructor(int.class).newInstance(rate) : null;
        try (var arena = Arena.ofConfined(); var m = new Metil(rate,2,512,64)) {
            var buf = arena.allocate(4096,4);
            float[] pcm = new float[1024];
            long pos=0, misses=0;
            int render=0;
            float sum=0;
            for(int i=0;i<WARM+RUN;i++) {
                int frames=blocks[i%blocks.length];
                int src=(int)(pos%rate)*2;
                if(direct) MemorySegment.copy(signal,src,buf,JAVA_FLOAT,0,frames*2);
                else System.arraycopy(signal,src,pcm,0,frames*2);
                long start=System.nanoTime();
                if(java) baseline.feed(pcm,frames);
                else if(direct) m.process(buf,frames,pos);
                else m.process(pcm,frames,pos);
                pos+=frames;
                render+=frames;
                if(render>=rate/60) {
                    render-=rate/60;
                    if(java) sum+=baseline.read();
                    else {
                        sum+=m.read()+m.bpm();
                        for(int b=0;b<32;b++) sum+=m.band(b);
                    }
                }
                long took=System.nanoTime()-start;
                if(i>=WARM) {
                    times[i-WARM]=took;
                    if(took>=Math.min(2_000_000L,frames*1_000_000_000L/rate)) misses++;
                }
            }
            sink=sum;
            if(!Float.isFinite(sum) || sum<=0) throw new AssertionError("missing output");
            Arrays.sort(times);
            System.out.printf(Locale.ROOT,"%5d %5s %6s %8.2f %8.2f %8.2f %9.2f %5d %6d%n",
                rate,blocks.length==1 ? Integer.toString(blocks[0]) : "mixed",mode,
                times[RUN/2-1]/1e3,times[RUN*95/100-1]/1e3,times[RUN*99/100-1]/1e3,times[RUN-1]/1e3,
                misses,java ? -1 : m.droppedOnsets());
        }
    }
    public static void main(String[] args) throws Exception {
        System.out.println("   Hz block source   p50_us   p95_us   p99_us    max_us  late  drops");
        for (int rate : new int[]{48000,44100}) {
            for(int[] blocks : new int[][]{{256},{64},{128},{512},{64,173,512,255,128,401}}) {
                for(String mode: args.length==0 ? new String[]{"array","direct"} : args) {
                    if (!Arrays.asList("java","array","direct").contains(mode)) throw new IllegalArgumentException(mode);
                    run(rate,blocks,mode);
                }
            }
        }
    }
}
