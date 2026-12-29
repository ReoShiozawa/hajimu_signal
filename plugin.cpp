#include "common.hpp"
#include "numeric.hpp"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <set>

using Vec=vector<double>;
static constexpr int maxSamples=1<<20;
static Vec readVec(const Value& v,int expected=0){
    int n=vectorLength(v);
    check(n>=1&&n<=maxSamples,"点数は1〜1048576です");
    check(!expected||n==expected,"配列長が一致しません");
    Vec y(n);
    for(int i=0;i<n;++i) y[i]=element(v,i);
    return y;
}
static void validate(const Vec& v){
    for(auto x:v) check(isfinite(x),"数値計算範囲外です");
}
static Value result(const Vec& v){
    validate(v);
    auto out=hajimu_numeric_from_f64_copy(v.data(),int(v.size()));
    check(out.numeric_array.data,"メモリ不足");
    return out;
}
#include "fourier.hpp"
#include "filters.hpp"
#include "peaks.hpp"

static Value inverseReal(int n,Args a){return transform<true,true>(n,a);}
PLUGIN("hajimu_signal",
    API("高速フーリエ変換","fft",transform<false>,1),
    API("複素FFT","fft_complex",transform<false>,2),
    API("逆フーリエ変換","ifft",inverseReal,2),
    API("複素逆FFT","ifft_complex",transform<true>,2),
    API("周波数軸","fftfreq",frequencies<false>,2),
    API("片側周波数軸","rfftfreq",frequencies<true>,2),
    API("振幅スペクトル","amplitude",oneSided<false>,1),
    API("パワースペクトル密度","periodogram",oneSided<true>,2),
    API("平均スペクトル密度","welch",welch,4),
    API("窓関数","window",windowed,2),
    API("移動平均","moving_average",moving,2),
    API("平滑化","savgol",savgol,3),
    API("ベースライン","baseline",asls<false>,4),
    API("ベースライン補正","baseline_correct",asls<true>,4),
    API("傾向除去","detrend",detrend,1),
    API("微分","gradient",gradientOf,2),
    API("面積","area",integral<false>,2),
    API("区間面積","area_range",integral<true>,4),
    API("ピーク検出","find_peaks",detect<false>,4),
    API("ピーク解析","peak_table",detect<true>,5))
