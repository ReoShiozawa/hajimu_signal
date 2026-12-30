#pragma once

enum class FirBand {Low,High,Band};
static constexpr int maxFirTaps=8191;

template<FirBand band> static Value designFir(int,Args a){
    double fs=num(a[0]),cut=num(a[1]);
    check(fs>0 && cut>0 && cut<fs/2,"遮断周波数は0より大きく標本化周波数の半分未満です");
    double low=band==FirBand::Low?0:cut;
    double high=band==FirBand::High?fs/2:cut;
    if constexpr(band==FirBand::Band){
        high=num(a[2]);
        check(high>low && high<fs/2,"通過帯域の上限が不正です");
    }
    int n=integer(a[band==FirBand::Band?3:2],3,maxFirTaps);
    check(n%2==1,"タップ数は奇数です");
    int mid=n/2;
    double width=(high-low)/fs,center=low/fs+width/2;
    check(width>0,"通過帯域が狭すぎます");
    double ref=band==FirBand::Low?0:band==FirBand::High?0.5:center;
    Vec b(n);
    double gain=0;
    // 二つの sinc の差を積に変形し、狭い帯域でも桁落ちを避ける。
    for(int i=0;i<=mid;i++){
        double angle=fftPi*width*i;
        double sinc=angle==0?1:sin(angle)/angle;
        double window=0.54+0.46*cos(fftPi*i/mid);
        double tap=window*sinc*cos(2*fftPi*center*i);
        b[mid-i]=b[mid+i]=tap;
        gain+=(i?2:1)*tap*cos(2*fftPi*ref*i);
    }
    check(isfinite(gain) && abs(gain)>1e-12,"通過域の利得を正規化できません");
    cblas_dscal(n,1/gain,b.data(),1);
    return result(b);
}

static Vec firCoefficients(const Value& v){
    check(vectorLength(v)<=maxFirTaps,"FIR係数は8191点以下です");
    return readVec(v);
}

template<bool block> static Value filterFir(int,Args a){
    Vec y=readVec(a[0]),b=firCoefficients(a[1]);
    int n=y.size(),taps=b.size(),past=taps-1;
    check(int64_t(n)*taps<=200000000,"FIRの計算量が上限を超えました");
    Vec input(past+n);
    if constexpr(block){
        int m=vectorLength(a[2]);
        check(m==0 || m==past,"履歴は空またはタップ数より1点少ない列です");
        for(int i=0;i<m;i++) input[i]=element(a[2],i);
    }
    copy(y.begin(),y.end(),input.begin()+past);
    // 履歴は古い順。係数だけを逆順にして連続領域の内積を取る。
    reverse(b.begin(),b.end());
    for(int i=0;i<n;i++) y[i]=cblas_ddot(taps,b.data(),1,input.data()+i,1);
    if constexpr(!block) return result(y);
    validate(y);
    Vec history(input.begin()+n,input.end());
    Value out=hajimu_array();
    hajimu_array_push(&out,result(y));
    hajimu_array_push(&out,result(history));
    return out;
}

static Value firResponse(int,Args a){
    Vec b=firCoefficients(a[0]),freq=readVec(a[2]);
    double fs=num(a[1]);
    check(fs>0,"標本化周波数は正数です");
    check(freq.size()*b.size()<=50000000,"周波数応答の計算量が上限を超えました");
    Vec re(freq.size()),im(freq.size()),gain(freq.size());
    for(size_t j=0;j<freq.size();j++){
        check(freq[j]>=0 && freq[j]<=fs/2,"周波数が片側帯域の範囲外です");
        double angle=-2*fftPi*(freq[j]/fs);
        double c=cos(angle),s=freq[j]==fs/2?0:sin(angle);
        // z = exp(-iω) で係数多項式を後ろから評価する。
        double r=0,v=0;
        for(auto it=b.rbegin();it!=b.rend();++it){
            double next=r*c-v*s+*it;
            v=r*s+v*c;
            r=next;
        }
        re[j]=r;
        im[j]=v;
        gain[j]=hypot(r,v);
    }
    validate(gain);
    Value out=hajimu_array();
    hajimu_array_push(&out,result(re));
    hajimu_array_push(&out,result(im));
    hajimu_array_push(&out,result(gain));
    return out;
}
