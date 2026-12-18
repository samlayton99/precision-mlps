// Fused evaluation of the exported 2D tanh bank, in binary64.
// The only knowledge of each function is in readout and bias. For every
// direction use one exp for ALL centers: tanh(u+v)=(exp(2u)-exp(-2v))
//                                              /(exp(2u)+exp(-2v)).
// Never materialize a points x directions x centers activation array.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
constexpr int T = 16;

template<int S>
void run(const double* x, double* y, const double* angle, const double* center,
         const double* readout, const double* bias, int directions, int shifts,
         int64_t begin, int64_t end) {
    for (int64_t l=begin; l<end; l+=T) {
        const int n = std::min<int64_t>(T, end-l);
        alignas(64) double sums[S][T] = {};
        for (int d=0; d<directions; ++d) {
            alignas(64) double a[T];
            for (int i=0; i<T; ++i) {
                const double* v = x+2*(l+std::min(i,n-1));
                a[i] = std::exp(2*(angle[d*2]*v[0]+angle[d*2+1]*v[1]));
            }
            alignas(64) double local[S][T] = {};
            for (int j=0; j<shifts; ++j) {
                const double c = center[j];
                const double* coeff = readout+(int64_t(d)*shifts+j)*S;
                alignas(64) double z[T];
                for (int i=0; i<T; ++i) z[i] = (a[i]-c)/(a[i]+c);
                for (int s=0; s<S; ++s)
                    for (int i=0; i<T; ++i) local[s][i] += z[i]*coeff[s];
            }
            for (int s=0; s<S; ++s)
                for (int i=0; i<T; ++i) sums[s][i] += local[s][i];
        }
        for (int i=0; i<n; ++i)
            for (int s=0; s<S; ++s) y[(l+i)*S+s] = sums[s][i]+bias[s];
    }
}
}

extern "C" int quill_pairs(const double* x, double* y, const double* directions,
        const double* centers, const double* w, const double* b, int d, int c,
        int outputs, int64_t n, int workers) {
    using F = decltype(&run<1>);
    F kernel;
    switch (outputs) {
        case 1: kernel=run<1>; break;
        case 2: kernel=run<2>; break;
        case 4: kernel=run<4>; break;
        case 8: kernel=run<8>; break;
        case 16: kernel=run<16>; break;
        default: return 1;
    }
    if (n==0) return 0;
    const int64_t chunk = ((n+workers*T-1)/(workers*T))*T;
    std::vector<std::thread> threads;
    try {
        for (int64_t pos=chunk; pos<n; pos+=chunk)
            threads.emplace_back(kernel,x,y,directions,centers,w,b,d,c,pos,std::min(pos+chunk,n));
        kernel(x,y,directions,centers,w,b,d,c,0,std::min(chunk,n));
    } catch (...) {
        for (auto& t:threads) t.join();
        return 2;
    }
    for (auto& t:threads) t.join();
    return 0;
}
