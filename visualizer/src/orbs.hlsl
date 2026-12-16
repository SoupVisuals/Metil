// Audio constants and amplitude() are shared with spectrum.hlsl.
static const float tau = 6.2831853;

float hash(uint n) {
    n ^= n >> 16; n *= 0x7feb352du;
    n ^= n >> 15; n *= 0x846ca68bu;
    n ^= n >> 16;
    return float(n) * 2.3283064e-10;
}

float4 backdrop(float4 pos:SV_POSITION):SV_TARGET {
    float2 uv=pos.xy/resolution;
    float2 d=uv-float2(0.5,0.61);
    float3 tint=palette(spectrumX(uv.x));
    float haze=exp(-5*dot(d,d))*(0.045+0.035*intensity);
    return float4(float3(0.008,0.012,0.038)+tint*haze,1);
}

struct Orb {
    float4 pos:SV_POSITION;
    float2 uv:TEXCOORD0;
    float3 color:COLOR0;
};

Orb particles(uint corner:SV_VertexID,uint id:SV_InstanceID) {
    float depth=hash(3*id+1);
    float seed=hash(3*id+2);
    float age=frac(hash(3*id+3)+spark_time*(0.023+0.048*depth));
    float x=seed+0.015*sin(tau*(seed+age)+time*0.35);
    float pressure=bassLevel*exp(-abs(age-0.39)*5);
    x+=(seed-0.5)*pressure*0.085;
    float band=spectrumX(x);
    float sound=amplitude(int(band*31.99));
    float gain=(0.10+0.33*sound+0.15*surge+0.24*pressure)*sin(tau*0.5*age);
    float radius=2.0+2.5*pressure+4.0*depth+12*pow(depth,24);
    Orb o;
    o.color=gain*palette(band)*(1-0.68*depth);
    o.uv=float2(corner&1,corner>>1)*2-1;
    float2 center=float2(x,age)*2-1;
    o.pos=float4(center+o.uv*float2(1,-1)*radius*2*max(0.75,resolution.y/540)/resolution,0,1);
    return o;
}

float4 glow(Orb o):SV_TARGET {
    float r2=dot(o.uv,o.uv);
    float core=1-smoothstep(0.012,0.067,r2);
    float halo=0.32*exp(-10*r2)+0.055*exp(-3.5*r2);
    return float4(o.color*(core+halo),0);
}
