cbuffer Audio : register(b0) {
    float2 resolution;
    float time;
    float pulse;
    float4 bands[8];
    float brightness, intensity, beat, phase;
    float spark_time, surge;
    float buildup, impact;
    float4 gradient[2];
    float bassLevel, bassAttack;
    float barStrength, barProgress;
};

float4 vertex(uint id : SV_VertexID) : SV_POSITION {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2,-2) + float2(-1,1),0,1);
}

float amplitude(int i) {
    i = clamp(i,0,31);
    return bands[i / 4][i % 4];
}

float spectrumX(float x) {
    return saturate((x-0.045)/0.91);
}

float3 palette(float x) {
    return lerp(gradient[0].rgb, gradient[1].rgb, smoothstep(0,1,x));
}

float3 beatVignette(float2 uv) {
    float flash = smoothstep(0.12, 0.70, pulse);
    if (flash <= 0) return 0;

    // Rounded inner edge in device pixels, with matching widths on all sides.
    float unit = max(0.72, min(resolution.x, resolution.y) / 500.0);
    float2 inset = min(uv, 1.0-uv) * resolution / unit;
    float2 q = 9.0 - inset;
    float d = max(0.0, 9.0 - length(max(q, 0.0)) - min(max(q.x,q.y),0.0));
    float diagonal = pow(abs(uv.x-uv.y), 2.0);
    float weight = 0.30 + 0.85 * diagonal;
    float width = lerp(0.48, 1.0, beat * impact);

    float3 tint = palette(uv.x);
    float3 core = lerp(tint, 1.0, 0.38);
    float rim = exp(-d / 2.5);
    float glow = exp(-d / (15.0 * width));
    float wash = exp(-d / (71.0 * width));
    return flash * weight * (core * 0.80 * rim * impact
         + tint * (0.55 * glow + 0.34 * wash) * impact);
}

float4 pixel(float4 pos : SV_POSITION) : SV_TARGET {
    float2 uv = pos.xy / resolution;
    float2 p = float2((uv.x-0.045)/0.91, 0.61 - uv.y);
    float3 tint = palette(p.x);
    float3 col = beatVignette(uv);
    float hitPulse = pulse * impact;
    float hitBeat = beat * impact;
    float radius = length(float2((uv.x-0.5)*resolution.x/resolution.y,p.y));
    float front = radius - (0.04 + 0.95 * barProgress);
    float waveLight = barStrength * (1.0 - barProgress) * (1.0 - barProgress);
    col += tint * waveLight * (0.42 * exp(-abs(front)*56) + 0.16 * exp(-abs(front)*12));
    col += tint * (0.05+0.12*intensity) * exp(-radius*3);
    if (p.x<0 || p.x>=1) return float4(col,0);
    float bin = p.x*32;
    float energy = amplitude(int(bin));
    float dist = abs(p.y);
    float fade = smoothstep(0,0.08,p.x)*smoothstep(0,0.08,1-p.x);
    col += tint * exp(-dist*8) * (0.055 + 0.10*hitPulse + 0.13*energy);
    // A pressure wave below the baseline. A new low note lights the
    // leading edge, while sustained energy keeps the reflection open.
    float arch = sin(3.141593*p.x);
    float depth = 0.035 + arch*(0.20 + 0.024*sin(time*2.0+8*p.x));
    float offset = abs(p.y + bassLevel*depth);
    float ridge = exp(-offset*resolution.y*0.38);
    float haze = exp(-offset*24.0);
    col += fade*bassLevel*(tint*(0.42*haze+0.48*ridge)
           + (0.32+tint*0.68)*bassAttack*(ridge+0.4*haze));
    // Thin flowing contours trace interpolated FFT magnitudes behind the bars.
    float b = bin - 0.5;
    float a = lerp(amplitude(int(floor(b))),amplitude(int(floor(b))+1),smoothstep(0,1,frac(b)));
    for(int i=0;i<10;i++) {
        float t=i*0.1;
        float wave = sin(12*p.x - time*1.3 + t*3) * cos(p.x*5 + time*0.6);
        float y = fade*((0.035 + 0.12*a + hitPulse*0.025)*wave + a*(0.32-0.60*t));
        float d = abs(p.y-y)*resolution.y;
        col += tint * fade * (0.24*saturate(1.25-d)+0.027*exp(-d*0.13));
    }
    float kick = hitBeat*exp(-abs(abs(p.x-0.5)-phase*0.6)*11);
    float h = 1.5+resolution.y*energy*(0.46+0.075*hitBeat+0.055*kick);
    float bw = resolution.x*0.91/32;
    float side = abs(frac(bin)-0.5)*bw - bw*0.31;
    float dy = (p.y>0 ? p.y : -p.y*(1.75-0.32*bassLevel))*resolution.y;
    float edge = max(side,dy-h);
    float mask = saturate(0.5-edge);
    float reflectivity = p.y>0 ? 1 : (0.4+0.32*bassLevel)*exp(-dist*6);
    float3 fill = tint*(0.38+0.61*dy/h)+0.09*hitPulse+0.28*kick;
    col = lerp(col,fill,mask*reflectivity);
    col += (0.55+tint*0.5)*saturate(1.5-abs(dy-h))*saturate(0.5-side)*reflectivity;
    col += tint * exp(-max(0,edge)*0.22)*energy*0.18*reflectivity;
    col += tint * (0.21+hitPulse*0.27)*exp(-dist*resolution.y*0.45);
    return float4(col,mask*reflectivity);
}
