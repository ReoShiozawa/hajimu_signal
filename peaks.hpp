#pragma once
static Vec axis(const Value& v,int n){
    Vec x=readVec(v,n);
    check(n>=2,"軸には2点以上必要です");
    bool up=x[1]>x[0];
    for(int i=1;i<n;++i){
        double dx=x[i]-x[i-1];
        check(isfinite(dx)&&(up?dx>0:dx<0),"軸は厳密な昇順または降順です");
    }
    return x;
}
static Value gradientOf(int,Args a){
    Vec y=readVec(a[1]),x=axis(a[0],y.size());
    int n=y.size();
    Vec d(n);
    auto slope=[&](int j){return (y[j+1]-y[j])/(x[j+1]-x[j]);};
    d[0]=slope(0);d[n-1]=slope(n-2);
    for(int i=1;i<n-1;++i){
        double t=(x[i]-x[i-1])/(x[i+1]-x[i-1]);
        d[i]=(1-t)*slope(i-1)+t*slope(i);
    }
    return result(d);
}
template<bool bounded> static Value integral(int,Args a){
    Vec y=readVec(a[1]),x=axis(a[0],y.size());
    if(x[0]>x[1]){
        reverse(x.begin(),x.end());
        reverse(y.begin(),y.end());
    }
    double lo=bounded?num(a[2]):x.front(),hi=bounded?num(a[3]):x.back();
    check(lo<=hi&&lo>=x.front()&&hi<=x.back(),"積分区間が不正です");
    double total=0,carry=0;
    for(int i=1;i<int(x.size());++i){
        double l=max(lo,x[i-1]),r=min(hi,x[i]);
        if(r<=l) continue;
        auto sample=[&](double u){
            double t=(u-x[i-1])/(x[i]-x[i-1]);
            return (1-t)*y[i-1]+t*y[i];
        };
        double increment=(r-l)*(0.5*sample(l)+0.5*sample(r))-carry;
        double next=total+increment;
        carry=(next-total)-increment;
        total=next;
    }
    check(isfinite(total),"積分範囲外です");
    return hajimu_number(total);
}

// Search from a peak outwards. Skip whole intervals below the peak while
// accumulating their minimum, or above the half-prominence contour for widths.
class Extrema {
    struct Range {double low,high;};
    vector<Range> tree;
    int n;
    void build(const Vec& y,int k,int l,int r){
        if(l==r){tree[k]={y[l],y[l]};return;}
        int mid=(l+r)/2;
        build(y,k*2,l,mid);
        build(y,k*2+1,mid+1,r);
        tree[k]={min(tree[k*2].low,tree[k*2+1].low),max(tree[k*2].high,tree[k*2+1].high)};
    }
    int seek(int k,int l,int r,int pos,bool left,double level,double* bottom) const{
        if(left?l>=pos:r<=pos) return -1;
        if(left?r<pos:l>pos){
            if(bottom&&tree[k].high<=level){
                *bottom=min(*bottom,tree[k].low);
                return -1;
            }
            if(!bottom&&tree[k].low>level) return -1;
            if(l==r) return l;
        }
        int mid=(l+r)/2;
        auto visit=[&](bool right){
            return seek(k*2+right,right?mid+1:l,right?r:mid,pos,left,level,bottom);
        };
        int found=visit(left);
        return found<0?visit(!left):found;
    }
public:
    explicit Extrema(const Vec& y):tree(4*y.size()),n(y.size()){build(y,1,0,n-1);}
    double base(int pos,bool left,double height) const{
        double bottom=height;
        seek(1,0,n-1,pos,left,height,&bottom);
        return bottom;
    }
    double crossing(const Vec& x,const Vec& y,int pos,bool left,double level) const{
        int i=seek(1,0,n-1,pos,left,level,nullptr);
        check(i>=0,"半値位置を決定できません");
        int j=i+(left?1:-1);
        double t=(level-y[i])/(y[j]-y[i]);
        return x[i]+(x[j]-x[i])*t;
    }
};
template<bool details> static Value detect(int,Args a){
    Vec y=readVec(a[details?1:0]);
    int n=y.size();
    check(n>=3,"ピーク検出には3点以上必要です");
    Vec x;
    if(details) x=axis(a[0],n);
    double minHeight=num(a[details+1]),minProm=num(a[details+2]);
    int distance=integer(a[details+3],1);
    check(minProm>=0,"突出度は0以上です");
    Extrema tree(y);
    vector<int> candidates;
    Vec prom(n);
    for(int l=1;l<n-1;++l){
        if(y[l]<=y[l-1]||y[l]<minHeight) continue;
        int r=l;
        while(r+1<n&&y[r+1]==y[l]) ++r;
        if(r+1<n&&y[r]>y[r+1]){
            int i=(l+r)/2;
            prom[i]=y[i]-max(tree.base(i,true,y[i]),tree.base(i,false,y[i]));
            check(isfinite(prom[i]),"突出度範囲外です");
            if(prom[i]>=minProm) candidates.push_back(i);
        }
        l=r;
    }
    stable_sort(candidates.begin(),candidates.end(),[&](int i,int j){return y[i]>y[j];});
    set<int> kept;
    for(int i:candidates){
        auto it=kept.lower_bound(i);
        if(it!=kept.end()&&*it-i<distance) continue;
        if(it!=kept.begin()&&i-*prev(it)<distance) continue;
        kept.insert(it,i);
    }
    if(!details) return result(Vec(kept.begin(),kept.end()));
    check(kept.size()<=100000,"ピーク表は10万件までです");
    vector<Vec> rows;
    for(int i:kept){
        double level=y[i]-prom[i]/2;
        check(level<y[i],"半値幅の精度不足です");
        double l=tree.crossing(x,y,i,true,level),r=tree.crossing(x,y,i,false,level);
        rows.push_back({double(i),x[i],y[i],prom[i],abs(r-l),l,r});
        validate(rows.back());
    }
    auto out=hajimu_array();
    for(auto& row:rows) hajimu_array_push(&out,result(row));
    return out;
}
