#pragma once
struct Spectrum {
    Vec re,im;
    explicit Spectrum(int n):re(n),im(n){}
    int size() const{return int(re.size());}
    void multiply(int i,double c,double s){
        double x=re[i],y=im[i];
        re[i]=x*c-y*s;
        im[i]=x*s+y*c;
    }
};

static constexpr double fftPi=3.14159265358979323846;

#if defined(__APPLE__) && !defined(HAJIMU_PORTABLE_FFT)
class Radix2 {
    int exponent=0;
    FFTSetupD setup;
public:
    explicit Radix2(int n){
        while((1<<exponent)<n) ++exponent;
        setup=vDSP_create_fftsetupD(exponent,kFFTRadix2);
        check(setup,"FFT初期化失敗");
    }
    Radix2(const Radix2&)=delete;
    ~Radix2(){vDSP_destroy_fftsetupD(setup);}
    void run(Spectrum& x,bool inverse=false){
        DSPDoubleSplitComplex z{x.re.data(),x.im.data()};
        vDSP_fft_zipD(setup,&z,1,exponent,inverse?FFT_INVERSE:FFT_FORWARD);
        if(inverse) for(int i=0;i<x.size();++i){
            x.re[i]/=x.size();
            x.im[i]/=x.size();
        }
    }
};

#else
// Iterative decimation in time. Reuse exact-angle twiddles for Bluestein's
// three transforms instead of accumulating phase error by multiplication.
class Radix2 {
    int n;
    Vec cosine,sine;
public:
    explicit Radix2(int size):n(size),cosine(n/2),sine(n/2){
        for(int i=0;i<n/2;i++){
            double angle=2*fftPi*i/n;
            cosine[i]=cos(angle);
            sine[i]=sin(angle);
        }
    }
    void run(Spectrum& x,bool inverse=false) const {
        check(n==x.size() && n>=2 && !(n&(n-1)),"FFT長が不正です");
        for(int i=1,j=0;i<n;i++){
            int bit=n/2;
            while(j&bit){j^=bit;bit>>=1;}
            j^=bit;
            if(i<j){
                swap(x.re[i],x.re[j]);
                swap(x.im[i],x.im[j]);
            }
        }
        for(int width=2;width<=n;width*=2){
            int half=width/2,stride=n/width;
            for(int start=0;start<n;start+=width){
                for(int j=0;j<half;j++){
                    int i=start+j,k=i+half,t=j*stride;
                    x.multiply(k,cosine[t],inverse?sine[t]:-sine[t]);
                    double re=x.re[k],im=x.im[k];
                    x.re[k]=x.re[i]-re;
                    x.im[k]=x.im[i]-im;
                    x.re[i]+=re;
                    x.im[i]+=im;
                }
            }
        }
        if(inverse) for(int i=0;i<n;i++){
            x.re[i]/=n;
            x.im[i]/=n;
        }
    }
};
#endif

static void forward(Spectrum& x){
    int n=x.size();
    if(n==1) return;
    if(n>=16 && !(n&(n-1))){
        Radix2(n).run(x);
        return;
    }
    // Bluestein: a padded circular convolution preserves the original DFT grid.
    int m=16;
    while(m<2*n-1) m*=2;
    Spectrum a(m),b(m);
    for(int i=0;i<n;++i){
        double theta=fftPi*((int64_t(i)*i)%(2*n))/n;
        double c=cos(theta),s=sin(theta);
        a.re[i]=x.re[i];a.im[i]=x.im[i];
        a.multiply(i,c,-s);
        b.re[i]=x.re[i]=c;
        b.im[i]=x.im[i]=s;
        if(i){b.re[m-i]=c;b.im[m-i]=s;}
    }
    Radix2 plan(m);
    plan.run(a);
    plan.run(b);
    for(int i=0;i<m;++i) a.multiply(i,b.re[i],b.im[i]);
    plan.run(a,true);
    for(int i=0;i<n;++i){
        a.multiply(i,x.re[i],-x.im[i]);
        x.re[i]=a.re[i];x.im[i]=a.im[i];
    }
}
template<bool inverse,bool realOnly=false> static Value transform(int argc,Args a){
    auto re=readVec(a[0]);
    Spectrum x(re.size());
    x.re.swap(re);
    if(argc==2) x.im=readVec(a[1],x.size());
    if(inverse) for(auto& y:x.im) y=-y;
    forward(x);
    if(inverse) for(int i=0;i<x.size();++i){
        x.re[i]/=x.size();
        x.im[i]/=-x.size();
    }
    validate(x.im);
    if(realOnly) return result(x.re);
    validate(x.re);
    auto out=hajimu_array();
    hajimu_array_push(&out,result(x.re));
    hajimu_array_push(&out,result(x.im));
    return out;
}
template<bool half> static Value frequencies(int,Args a){
    int n=integer(a[0],1,maxSamples);
    double fs=num(a[1]);
    check(fs>0,"標本化周波数は正数です");
    Vec f(half?n/2+1:n);
    for(int i=0;i<int(f.size());++i)
        f[i]=double(half||i<=(n-1)/2?i:i-n)/n*fs;
    return result(f);
}
template<bool density> static Value oneSided(int,Args a){
    auto y=readVec(a[0]);
    int n=y.size();
    double fs=density?num(a[1]):1;
    check(fs>0,"標本化周波数は正数です");
    Spectrum x(n);
    x.re.swap(y);
    forward(x);
    Vec out(n/2+1);
    for(int i=0;i<=n/2;++i){
        double mag=hypot(x.re[i],x.im[i]);
        double factor=(i==0||2*i==n)?1:2;
        out[i]=factor*(density?mag/n*(mag/fs):mag/n);
    }
    return result(out);
}
// 完全な区間だけを使い、各区間の平均を引いた後に周期Hann窓を掛ける。
static Value welch(int,Args a){
    auto y=readVec(a[0]);
    double fs=num(a[1]);
    check(fs>0,"標本化周波数は正数です");
    int n=integer(a[2],4,int(y.size()));
    int stride=n-integer(a[3],0,n-1);
    int count=1+(int(y.size())-n)/stride;
    check(count<=65536 && int64_t(count)*n<=8*maxSamples,"区間数または計算量が大きすぎます");
    Vec w(n),power(n/2+1);
    double energy=0;
    for(int i=0;i<n;++i){
        w[i]=0.5-0.5*cos(2*fftPi*i/n);
        energy+=w[i]*w[i];
    }
    Spectrum x(n);
    for(int j=0;j<count;++j){
        auto start=y.data()+j*stride;
        double mean=0;
        for(int i=0;i<n;++i) mean+=(start[i]-mean)/(i+1);
        for(int i=0;i<n;++i) x.re[i]=(start[i]-mean)*w[i];
        fill(x.im.begin(),x.im.end(),0);
        forward(x);
        for(int i=0;i<=n/2;++i){
            double mag=hypot(x.re[i],x.im[i])/sqrt(energy)/sqrt(fs);
            double density=mag*mag*((i==0 || 2*i==n)?1:2);
            power[i]+=(density-power[i])/(j+1);
        }
    }
    return result(power);
}
static Value windowed(int,Args a){
    auto y=readVec(a[0]);
    string k=str(a[1]);
    check(k=="hann"||k=="hamming"||k=="blackman","窓名が不正です");
    int n=y.size();
    check(n>=3,"窓関数には3点以上必要です");
    for(int i=0;i<n;++i){
        double t=2*fftPi*i/(n-1);
        y[i]*=k=="hann"?0.5-0.5*cos(t):k=="hamming"?0.54-0.46*cos(t):
              0.42-0.5*cos(t)+0.08*cos(2*t);
    }
    return result(y);
}
