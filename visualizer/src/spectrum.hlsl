cbuffer Audio : register(b0) {
    float2 resolution;
    float time;
    float pulse;
    float4 bands[8];
    float brightness, intensity, beat, phase;
    float spark_time, surge;
    float buildup, impact;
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
    float warmth = smoothstep(0.28,0.65,brightness);
    float3 low = lerp(float3(0.12,0.65,1),float3(1,0.38,0.27),warmth);
    float3 mid = lerp(float3(0.43,0.34,1),float3(1,0.82,0.23),warmth);
    float3 high = lerp(float3(0.83,0.34,1),float3(0.15,1,0.75),warmth);
    float3 tint = lerp(low,mid,smoothstep(0,0.55,x));
    return lerp(tint,high,smoothstep(0.46,1,x));
}

float3 beatVignette(float2 uv) {
    // Hold the rim for about 50 ms, then clear it before the next fast beat.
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
    return flash * weight * (core * 0.80 * rim
         + tint * (0.55 * glow + 0.34 * wash) * impact);
}

float4 pixel(float4 pos : SV_POSITION) : SV_TARGET {
    float2 uv = pos.xy / resolution;
    float2 p = float2((uv.x-0.045)/0.91, 0.61 - uv.y);
    float3 tint = palette(p.x);
    float3 col = beatVignette(uv);
    float radius = length(float2((uv.x-0.5)*resolution.x/resolution.y,p.y));
    col += tint * (0.05+0.12*intensity) * exp(-radius*3);
    if (p.x<0 || p.x>=1) return float4(col,0);
    float bin = p.x*32;
    float energy = amplitude(int(bin));
    float dist = abs(p.y);
    float fade = smoothstep(0,0.08,p.x)*smoothstep(0,0.08,1-p.x);
    col += tint * exp(-dist*8) * (0.055 + 0.10*pulse + 0.13*energy);
    // Thin flowing contours trace interpolated FFT magnitudes behind the bars.
    float b = bin - 0.5;
    float a = lerp(amplitude(int(floor(b))),amplitude(int(floor(b))+1),smoothstep(0,1,frac(b)));
    for(int i=0;i<10;i++) {
        float t=i*0.1;
        float wave = sin(12*p.x - time*1.3 + t*3) * cos(p.x*5 + time*0.6);
        float y = fade*((0.035 + 0.12*a + pulse*0.025)*wave + a*(0.32-0.60*t));
        float d = abs(p.y-y)*resolution.y;
        col += tint * fade * (0.24*saturate(1.25-d)+0.027*exp(-d*0.13));
    }
    float kick = beat*exp(-abs(abs(p.x-0.5)-phase*0.6)*11);
    float h = 1.5+resolution.y*energy*(0.46+0.075*beat+0.055*kick);
    float bw = resolution.x*0.91/32;
    float side = abs(frac(bin)-0.5)*bw - bw*0.31;
    float dy = (p.y>0 ? p.y : -p.y*1.75)*resolution.y;
    float edge = max(side,dy-h);
    float mask = saturate(0.5-edge);
    float reflectivity = p.y>0 ? 1 : 0.4*exp(-dist*6);
    float3 fill = tint*(0.38+0.61*dy/h)+0.09*pulse+0.28*kick;
    col = lerp(col,fill,mask*reflectivity);
    col += (0.55+tint*0.5)*saturate(1.5-abs(dy-h))*saturate(0.5-side)*reflectivity;
    col += tint * exp(-max(0,edge)*0.22)*energy*0.18*reflectivity;
    col += tint * (0.21+pulse*0.27)*exp(-dist*resolution.y*0.45);
    return float4(col,mask*reflectivity);
}
