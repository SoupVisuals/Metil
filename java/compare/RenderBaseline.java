package me.padej.metil;

import me.padej.breeze3d.audio.AudioAnalysis;

public final class RenderBaseline implements Benchmark.Baseline {
    private final AudioAnalysis analysis;
    private final float[] mid=new float[512], side=new float[512];
    public RenderBaseline(int rate) { analysis=new AudioAnalysis(rate); }
    public void feed(float[] pcm, int frames) {
        for(int i=0; i<frames; i++) {
            mid[i]=.5f*(pcm[2*i]+pcm[2*i+1]);
            side[i]=.5f*(pcm[2*i]-pcm[2*i+1]);
        }
        analysis.feed(mid,side,frames);
    }
    public float read() {
        var s=analysis.state();
        float sum=s.bpm;
        for(float b:s.bands) sum+=b;
        return sum;
    }
}
