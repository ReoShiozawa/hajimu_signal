#pragma once

struct FrameGrid {
    int n,hop,count,bins;
    Vec window;
    double energy=0;
    unique_ptr<Radix2> plan;
    FrameGrid(int length,const Value& width,const Value& step):
        n(integer(width,4,length)),hop(integer(step,1,n)),
        count(1+(length-n+hop-1)/hop),bins(n/2+1),window(n){
        check(count<=16384 && int64_t(count)*n<=4*maxSamples,"区間数または総点数が上限を超えました");
        if(n>=16 && !(n&(n-1))) plan=make_unique<Radix2>(n);
        // 端点もゼロにならない対称 Hamming 窓で、両端の復元を可能にする。
        for(int i=0;i<n;i++){
            window[i]=0.54-0.46*cos(2*fftPi*i/(n-1));
            energy+=window[i]*window[i];
        }
    }
    void transform(Spectrum& frame){
        if(plan) plan->run(frame);
        else forward(frame);
    }
};

static Value frameRows(const vector<Vec>& rows){
    Value out=hajimu_array();
    for(auto& row:rows) hajimu_array_push(&out,result(row));
    return out;
}

template<bool density> static Value analyzeFrames(int,Args a){
    Vec y=readVec(a[0]);
    double fs=num(a[1]);
    FrameGrid g(int(y.size()),a[2],a[3]);
    check(fs>0 && fs/g.n>0,"標本化周波数が不正です");
    Vec times(g.count),freq(g.bins);
    for(int j=0;j<g.count;j++) times[j]=(j*g.hop+(g.n-1)*0.5)/fs;
    validate(times);
    for(int k=0;k<g.bins;k++) freq[k]=double(k)/g.n*fs;
    vector<Vec> rows(g.count,Vec(g.bins)),imag;
    if constexpr(!density) imag.resize(g.count,Vec(g.bins));
    Spectrum frame(g.n);
    for(int j=0;j<g.count;j++){
        int start=j*g.hop;
        for(int i=0;i<g.n;i++)
            frame.re[i]=start+i<int(y.size())?y[start+i]*g.window[i]:0;
        fill(frame.im.begin(),frame.im.end(),0);
        int exponent=scaleSignal(frame.re);
        g.transform(frame);
        for(int k=0;k<g.bins;k++){
            bool realBin=k==0 || 2*k==g.n;
            if constexpr(density){
                double mag=hypot(frame.re[k],realBin?0:frame.im[k])/sqrt(g.energy)/sqrt(fs);
                mag=scalbn(mag,exponent);
                rows[j][k]=mag*mag*(realBin?1:2);
            }else{
                rows[j][k]=scalbn(frame.re[k],exponent);
                imag[j][k]=realBin?0:scalbn(frame.im[k],exponent);
            }
        }
        validate(rows[j]);
        if constexpr(!density) validate(imag[j]);
    }
    Value out=hajimu_array();
    hajimu_array_push(&out,result(times));
    hajimu_array_push(&out,result(freq));
    hajimu_array_push(&out,frameRows(rows));
    if constexpr(!density) hajimu_array_push(&out,frameRows(imag));
    return out;
}

static Value synthesizeFrames(int,Args a){
    int length=integer(a[4],4,maxSamples);
    FrameGrid g(length,a[2],a[3]);
    check(len(a[0])==g.count && len(a[1])==g.count,"元の信号長と区間数が一致しません");
    Vec y(length),weight(length);
    Spectrum frame(g.n);
    for(int j=0;j<g.count;j++){
        int start=j*g.hop;
        for(int i=0;i<g.n && start+i<length;i++)
            weight[start+i]+=g.window[i]*g.window[i];
    }
    for(int j=0;j<g.count;j++){
        Vec re=readVec(at(a[0],j),g.bins),im=readVec(at(a[1],j),g.bins);
        check(im[0]==0 && (g.n%2 || im.back()==0),"直流とナイキストの虚部は0にしてください");
        double peak=0;
        for(int k=0;k<g.bins;k++) peak=max({peak,abs(re[k]),abs(im[k])});
        int exponent=peak==0?0:ilogb(peak);
        // 共役対称に戻し、共役の順変換から実信号の逆変換を得る。
        for(int k=0;k<g.n;k++){
            int b=min(k,g.n-k);
            frame.re[k]=scalbn(re[b],-exponent);
            frame.im[k]=scalbn(k<g.bins?-im[b]:im[b],-exponent);
        }
        g.transform(frame);
        int start=j*g.hop;
        for(int i=0;i<g.n && start+i<length;i++){
            // 重複分を正規化してから元の尺度へ戻す。
            double term=frame.re[i]/g.n*g.window[i]/weight[start+i];
            y[start+i]+=scalbn(term,exponent);
        }
    }
    return result(y);
}

static Value bandpower(int,Args a){
    int n=integer(a[2],1,maxSamples);
    Vec psd=readVec(a[0],n/2+1);
    double fs=num(a[1]),low=num(a[3]),high=num(a[4]);
    check(fs>0 && fs/n>0 && low>=0 && low<=high && high<=fs/2,"周波数帯域が不正です");
    // 片側密度には既に両側分が含まれる。周波数幅だけを掛ける。
    double sum=0,carry=0;
    for(int k=0;k<=n/2;k++){
        check(psd[k]>=0,"パワースペクトル密度は非負です");
        double freq=double(k)/n*fs;
        // k/n と fs の丸めで、境界に一致するビンを落とさない。
        double tol=4*numeric_limits<double>::epsilon()*freq;
        if(low-freq>tol || freq-high>tol) continue;
        double term=psd[k]*(fs/n)-carry;
        double next=sum+term;
        carry=(next-sum)-term;
        sum=next;
    }
    check(isfinite(sum),"帯域パワーが範囲外です");
    return hajimu_number(sum);
}
