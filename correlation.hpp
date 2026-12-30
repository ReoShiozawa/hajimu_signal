#pragma once

// 各信号を別々に2の累乗で縮尺し、積とエネルギーの桁あふれを防ぐ。
static int scaleSignal(Vec& x){
    double peak=0;
    for(double v:x) peak=max(peak,abs(v));
    if(peak==0) return 0;
    int exponent=ilogb(peak);
    for(auto& v:x) v=scalbn(v,-exponent);
    return exponent;
}

static double lagProduct(const Vec& x,const Vec& y,int lag){
    int start=max(0,-lag),end=min(int(x.size()),int(y.size())-lag);
    return cblas_ddot(end-start,x.data()+start,1,y.data()+(start+lag),1);
}

static Vec lagProducts(const Vec& x,const Vec& y,int first,int last){
    int nx=x.size(),ny=y.size(),count=last-first+1;
    Vec out(count);
    // 短い探索では直接積を取り、長い探索ではゼロ埋めで巡回を防ぐ。
    if(int64_t(count)*min(nx,ny)<=max(65536,16*(nx+ny))){
        for(int lag=first;lag<=last;lag++) out[lag-first]=lagProduct(x,y,lag);
        return out;
    }
    int n=16;
    while(n<nx+ny-1) n*=2;
    Spectrum a(n),b(n);
    copy(x.begin(),x.end(),a.re.begin());
    copy(y.begin(),y.end(),b.re.begin());
    Radix2 fft(n);
    fft.run(a);
    fft.run(b);
    // conj(X) Y の逆変換で正のラグを y の遅れとする。
    for(int i=0;i<n;i++) b.multiply(i,a.re[i],-a.im[i]);
    fft.run(b,true);
    for(int lag=first;lag<=last;lag++) out[lag-first]=b.re[lag<0?n+lag:lag];
    return out;
}

template<bool estimate> static Value correlate(int,Args a){
    Vec x=readVec(a[0]),y=readVec(a[1]);
    int nx=x.size(),ny=y.size(),limit=integer(a[2],0,max(nx,ny)-1);
    int first=max(1-nx,-limit),last=min(ny-1,limit);
    int ex=scaleSignal(x),ey=scaleSignal(y);
    Vec dots=lagProducts(x,y,first,last);
    if(!estimate){
        Vec lags(dots.size());
        for(int k=first;k<=last;k++){
            lags[k-first]=k;
            dots[k-first]=scalbn(dots[k-first],ex+ey);
        }
        validate(dots);
        Value out=hajimu_array();
        hajimu_array_push(&out,result(lags));
        hajimu_array_push(&out,result(dots));
        return out;
    }

    double xx=lagProduct(x,x,0),yy=lagProduct(y,y,0);
    check(xx>0 && yy>0,"無信号では遅延を推定できません");
    double norm=sqrt(xx*yy),peak=0;
    for(double d:dots) peak=max(peak,abs(d));
    double tol=128*numeric_limits<double>::epsilon()*norm;
    check(peak>tol,"探索範囲の相関が小さすぎます");
    // 丸め誤差内で同点なら絶対値の小さいラグ、次に負のラグを優先。
    int best=first;
    for(int k=first;k<=last;k++)
        if(peak-abs(dots[k-first])<=tol &&
           (peak-abs(dots[best-first])>tol || abs(k)<abs(best))) best=k;
    double dot=lagProduct(x,y,best);
    double gain=scalbn(dot/xx,ey-ex);
    check(isfinite(gain),"振幅比が計算範囲外です");
    Value out=hajimu_array();
    for(double v:{double(best),gain,clamp(dot/norm,-1.,1.)})
        hajimu_array_push(&out,hajimu_number(v));
    return out;
}
