// Rising sparks. Each instance is a curved strip sampled along the original
// age-parametrized path. No full-screen loop or inverse age lookup is needed.
struct Ribbon {
    float4 pos : SV_POSITION;
    float2 local : TEXCOORD0;
    float3 material : TEXCOORD1;
};

float2 sparkPath(float age, float3 c, float aspect) {
    float x=(c.x-0.5)*aspect*0.96;
    x+=sin(age*6+c.y*tau)*0.060*age;
    x+=sin(age*15+c.z*tau)*0.016*age*age;
    float y=-0.62+1.37*age*(0.6+0.4*age);
    x-=sin(y*4+spark_time*0.8)*0.012;
    return float2(x*(1-0.45*buildup),y);
}

Ribbon streaks(uint vertexId:SV_VertexID, uint id:SV_InstanceID) {
    float depth=float(id/36)*0.5;
    float scale=1-0.5*depth;
    float speed=hash(id*2+301);
    float clock=spark_time*0.22*(1-0.4*depth)*(0.65+0.7*speed)+hash(id*2+302);
    float life=frac(clock);
    uint key=id*3+uint(floor(clock))*337;
    float3 c=float3(hash(key+1),hash(key+2),hash(key+3));
    float fade=smoothstep(0,0.10,life)*(1-smoothstep(0.45,1,life));
    fade*=0.7+0.3*sin(time*14+c.z*tau);
    float s=float(vertexId/2)/24;
    // Keep both ends on the same clock. Scaling length by the instantaneous
    // velocity would make the tail jump backwards on each beat.
    float trail=0.105*(0.5+speed)*(1-0.4*life);
    float age=life-(1-s)*min(life,trail);
    float aspect=resolution.x/resolution.y;
    float2 p=sparkPath(age,c,aspect);
    float2 tangent=normalize(sparkPath(age+0.002,c,aspect)-sparkPath(age-0.002,c,aspect));
    float side=(vertexId&1) ? -1.0 : 1.0;
    // Cross sections stay normal to the curve, including during acceleration.
    float extent=0.014*scale+1.0/resolution.y;
    p+=side*float2(tangent.y,-tangent.x)*extent;
    Ribbon o;
    o.pos=float4(2*p.x/aspect,2*p.y,0,1);
    o.local=float2(s,side*extent);
    float activity=0.10+0.72*intensity+0.55*surge+0.36*buildup;
    o.material=float3(scale,c.z,fade*(1-0.65*depth)*activity);
    return o;
}

float4 fire(Ribbon i):SV_TARGET {
    float s=saturate(i.local.x);
    float dist=abs(i.local.y);
    float profile=1.612*sqrt(s)*pow(max(1-s,0),0.25);
    float width=0.003*i.material.x*(0.5+i.material.y)*profile;
    float aa=0.55/resolution.y;
    float body=(1-smoothstep(max(0,width*0.3-aa),width*1.4+aa,dist))
               *saturate(width/aa)*(0.35+0.65*s);
    float halo=pow(saturate(1-dist/max(0.012*i.material.x*profile,1e-5)),3)*profile;
    float3 tint=palette(spectrumX(i.pos.x/resolution.x));
    float3 tip=lerp(tint,1.0,0.52*s*s);
    float3 light=(body*tip*1.85+halo*tint*0.95)*i.material.z;
    return float4(light/(1+light),0);
}
