#pragma once
static int oddWidth(const Value& v,int n){
    int w=integer(v,1,n);
    check(w%2==1,"窓幅は奇数です");
    return w;
}
static Value moving(int,Args a){
    auto y=readVec(a[0]);
    int n=y.size(),h=oddWidth(a[1],n)/2;
    Vec z(n);
    // 大きな値が窓から抜けた後にも、小さな信号を失わないよう補償加算する。
    double total=0,correction=0;
    auto add=[&](double x){
        double next=total+x;
        correction+=abs(total)>=abs(x)?(total-next)+x:(x-next)+total;
        total=next;
    };
    int left=0,right=0;
    for(int i=0;i<n;++i){
        while(right<min(i+h+1,n)) add(y[right++]);
        while(left<i-h) add(-y[left++]);
        z[i]=(total+correction)/(right-left);
    }
    return result(z);
}

// Discrete orthogonal polynomials on a symmetric grid. The boundary windows
// evaluate the same least-squares fit at an off-centre point instead of padding.
static Value savgol(int,Args a){
    auto y=readVec(a[0]);
    int n=y.size(),w=oddWidth(a[1],n),h=w/2;
    int degree=integer(a[2],0,min(8,w-1));
    check(w<=4095&&int64_t(n)*w<=200000000,"平滑化演算量上限");
    vector<Vec> basis;
    for(int k=0;k<=degree;++k){
        Vec p(w,1);
        if(k) for(int j=0;j<w;++j) p[j]=basis.back()[j]*(j-h)/h;
        for(auto& q:basis){
            double projection=cblas_ddot(w,p.data(),1,q.data(),1);
            cblas_daxpy(w,-projection,q.data(),1,p.data(),1);
        }
        cblas_dscal(w,1/cblas_dnrm2(w,p.data(),1),p.data(),1);
        basis.push_back(std::move(p));
    }
    Vec kernel(w),z(n);
    for(auto& q:basis){
        cblas_daxpy(w,q[h],q.data(),1,kernel.data(),1);
        double left=cblas_ddot(w,q.data(),1,y.data(),1);
        double right=cblas_ddot(w,q.data(),1,y.data()+n-w,1);
        for(int j=0;j<h;++j){
            z[j]+=left*q[j];
            z[n-1-j]+=right*q[w-1-j];
        }
    }
    for(int i=h;i<n-h;++i) z[i]=cblas_ddot(w,kernel.data(),1,y.data()+i-h,1);
    return result(z);
}
template<bool subtract> static Value asls(int,Args a){
    auto y=readVec(a[0]);
    int n=y.size(),iterations=integer(a[3],1,100);
    double lambda=num(a[1]),p=num(a[2]);
    check(n>=3 && lambda>0 && lambda<=1e10 && p>=0.0001 && p<=0.9999,
          "3点以上、0 < lambda <= 1e10、0.0001 <= p <= 0.9999 が必要です");
    Vec weight(n,1),z(n),band(3*n);
    for(int k=0;k<iterations;++k){
        // Lower-band storage of W + lambda D2' D2. Accumulate each row of
        // the second difference so the n=3 case has the correct diagonal.
        fill(band.begin(),band.end(),0);
        for(int i=0;i<n;++i){
            band[3*i]=weight[i];
            z[i]=weight[i]*y[i];
        }
        for(int i=0;i<n-2;++i){
            double* b=&band[3*i];
            b[0]+=lambda;b[1]-=2*lambda;b[2]+=lambda;
            b[3]+=4*lambda;b[4]-=2*lambda;b[6]+=lambda;
        }
        char side='L';
        int kd=2,rhs=1,ld=3,info=0;
        HJ_LAPACK(dpbsv)(&side,&n,&kd,&rhs,band.data(),&ld,z.data(),&n,&info);
        check(info==0,"ベースライン計算が不安定です");
        bool changed=false;
        for(int i=0;i<n;++i){
            double next=y[i]>z[i]?p:1-p;
            changed|=weight[i]!=next;
            weight[i]=next;
        }
        if(!changed) break;
    }
    if(subtract) for(int i=0;i<n;++i) z[i]=y[i]-z[i];
    return result(z);
}
static Value detrend(int,Args a){
    auto y=readVec(a[0]);
    int n=y.size();
    check(n>=2,"2点以上必要です");
    double mean=0,slope=0,ss=0,mid=(n-1)*0.5;
    for(int i=0;i<n;++i){
        mean+=y[i]/n;
        slope+=(i-mid)*y[i];
        ss+=(i-mid)*(i-mid);
    }
    for(int i=0;i<n;++i) y[i]-=mean+slope/ss*(i-mid);
    return result(y);
}
