// C11 inference for m60000_0_2__48_all.py. One stream per process.
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>

static const uint8_t payload[] = {
#include "weights.inc"
};
_Static_assert(sizeof payload == 9140, "wrong model");
static const int channels[] = {1,16,16,20,24,24,28,10};
static int8_t kernels[23400];
static float gain[128], bias[128];
static float large[28*28*16], small[14*14*16];

static void decode(void) {
    int offset=0, norm=0;
    for(int layer=0;layer<7;layer++){
        int c=channels[layer], d=channels[layer+1];
        if(layer<6){
            for(int j=0;j<2*d;j++){
                int pos=4*norm+2*j;
                int v=payload[pos]+91*payload[pos+1]-4096;
                float s=v/1200.f;
                if(j<d) gain[norm+j]=s*fabsf(s);
                else bias[norm+j-d]=v/300.f;
            }
            norm+=d;
        }
        // Convert output-major kernels into contiguous vectors of output channels.
        for(int j=0;j<d;j++) for(int i=0;i<c;i++) for(int t=0;t<9;t++){
            int index=offset+(j*c+i)*9+t;
            int value;
            if(layer<2 || layer==6){
                int a=index-(layer==6?18432:0);
                value=payload[512+a/2]/(a%2?9:1)%9-4;
            }else{
                int a=index-2448;
                value=((payload[2996+a/3]>>(2*(a%3)))&3)*2-3;
            }
            kernels[offset+(t*c+i)*d+j]=(int8_t)value;
        }
        offset+=9*c*d;
    }
}

static void conv(const float *restrict x,float *restrict out,int h,int c,int d,
                 const int8_t *restrict w,int norm,int pool,int last){
    int size=last?1:h/pool;
    for(int y=0;y<size;y++) for(int z=0;z<size;z++){
        float *dst=out+(y*size+z)*d;
        for(int dy=0;dy<pool;dy++) for(int dz=0;dz<pool;dz++){
            float sum[28]={0};
            for(int r=0;r<3;r++){
                int iy=y*pool+dy+r-!last;
                if(iy<0||iy>=h) continue;
                for(int s=0;s<3;s++){
                    int ix=z*pool+dz+s-!last;
                    if(ix<0||ix>=h) continue;
                    const float *p=x+(iy*h+ix)*c;
                    const int8_t *k=w+(r*3+s)*c*d;
                    for(int i=0;i<c;i++,k+=d){
                        if(p[i]==0) continue;
                        for(int j=0;j<d;j++) sum[j]+=p[i]*k[j];
                    }
                }
            }
            for(int j=0;j<d;j++)
                if((!dy&&!dz)||sum[j]>dst[j]) dst[j]=sum[j];
        }
        if(!last) for(int j=0;j<d;j++)
            dst[j]=fmaxf(0,dst[j]*gain[norm+j]+bias[norm+j]);
    }
}

// Input occupies the first 784 floats of small. Pool directly into the next buffer.
static void forward(float *score,float factor){
    int offset=0,norm=0,h=28;
    for(int l=0;l<7;l++){
        int c=channels[l],d=channels[l+1],pool=1+l%2;
        conv(l%2?large:small,l%2?small:large,h,c,d,kernels+offset,norm,pool,l==6);
        offset+=9*c*d; norm+=d; h/=pool;
    }
    for(int i=0;i<10;i++) score[i]+=factor*large[i];
}

static void warp(const uint8_t *im,float a,float b){
    for(int y=0;y<28;y++) for(int x=0;x<28;x++){
        float u=y-13.5f,v=x-13.5f;
        float i=fminf(26.99f,fmaxf(0,u*a+v*b+13.5f));
        float j=fminf(26.99f,fmaxf(0,v*a-u*b+13.5f));
        const uint8_t *p=im+28*(int)i+(int)j;
        i-=(int)i; j-=(int)j;
        small[y*28+x]=((p[0]*(1-j)+p[1]*j)*(1-i)+(p[28]*(1-j)+p[29]*j)*i)/255;
    }
}

static int predict(const uint8_t *im,int *extra){
    float score[10]={0};
    for(int i=0;i<784;i++) small[i]=im[i]/255.f;
    forward(score,1);
    float top=-INFINITY,second=-INFINITY;
    for(int i=0;i<10;i++){
        if(score[i]>top){second=top;top=score[i];}
        else if(score[i]>second)second=score[i];
    }
    *extra=top-second<48;
    if(*extra){
        for(int r=-1;r<=1;r++) for(int s=-1;s<=1;s++){
            for(int y=0;y<28;y++) for(int x=0;x<28;x++)
                small[y*28+x]=im[(y-r+28)%28*28+(x-s+28)%28]/255.f;
            forward(score,1);
        }
        const float a[]={.91f,1.09f,1,1},b[]={0,0,.1f,-.1f};
        for(int t=0;t<4;t++){warp(im,a[t],b[t]);forward(score,2);}
    }
    int best=0;
    for(int i=1;i<10;i++) if(score[i]>score[best])best=i;
    return best;
}

static uint64_t now(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (uint64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}

int main(void){
    uint8_t image[784];
    decode();
    size_t n;
    while((n=fread(image,1,sizeof image,stdin))==sizeof image){
        int extra;
        uint64_t start=now();
        int p=predict(image,&extra);
        printf("%d,%d,%llu\n",p,extra,(unsigned long long)(now()-start));
    }
    if(n||ferror(stdin))return 1;
    struct rusage ru;
    if(getrusage(RUSAGE_SELF,&ru))return 1;
    fprintf(stderr,"%ld %zu\n",ru.ru_maxrss,
        sizeof large+sizeof small+sizeof kernels+sizeof gain+sizeof bias);
    return 0;
}
