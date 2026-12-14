#include <math.h>
#include <stdint.h>

// Orthographic, two-sided triangles. Input screen z increases toward camera.
void draw(int w, int h, uint8_t *rgb, float *depth, int count, const float *p,
          const uint8_t *color) {
    for (int i=0; i<count; ++i,p+=9,color+=3) {
        float x=p[0],y=p[1],ax=p[3]-x,ay=p[4]-y,bx=p[6]-x,by=p[7]-y;
        float det=ax*by-ay*bx;
        if (fabsf(det)<1e-6f) continue;
        int l=fmaxf(0,ceilf(fminf(x,fminf(p[3],p[6]))));
        int r=fminf(w-1,fmaxf(x,fmaxf(p[3],p[6])));
        int t=fmaxf(0,ceilf(fminf(y,fminf(p[4],p[7]))));
        int b=fminf(h-1,fmaxf(y,fmaxf(p[4],p[7])));
        float az=p[5]-p[2],bz=p[8]-p[2];
        float nx=ay*bz-az*by,ny=az*bx-ax*bz;
        float light=(-0.42f*nx-0.52f*ny+0.74f*det)*copysignf(1,det)
                    /sqrtf(nx*nx+ny*ny+det*det);
        float shade=0.50f+0.54f*fmaxf(light,0);
        for(int j=t;j<=b;++j) for(int k=l;k<=r;++k) {
            float u=((k-x)*by-(j-y)*bx)/det,v=((j-y)*ax-(k-x)*ay)/det;
            if(u<0 || v<0 || u+v>1) continue;
            float z=p[2]+u*az+v*bz;
            int idx=j*w+k;
            if(z<=depth[idx]) continue;
            depth[idx]=z;
            for(int c=0;c<3;c++) rgb[3*idx+c]=fminf(255,shade*color[c]);
        }
    }
}
