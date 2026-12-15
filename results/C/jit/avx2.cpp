// x86-64 counterpart for Colab. Requires AVX2 and FMA.
#include <immintrin.h>
#include <cstdint>

static inline __m256 load(const float* p) { return _mm256_loadu_ps(p); }
static inline __m256 load(const uint16_t* p) {
    const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}
static inline float sum8(__m256 x) {
    auto t = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t,t,0x55)));
}
template<int B, class T>
static void product(const T* w, const float* x, float* y, int n, int k) {
    constexpr int U = B <= 4 ? 2 : 1; // fewer accumulators for large groups
    for (int i = 0; i < n; ++i) {
        __m256 acc[B][U] = {};
        for (int j = 0; j < k; j += 8 * U) {
            #pragma clang loop unroll(full)
            for (int t = 0; t < U; ++t) {
                auto v = load(w + i*k + j + 8*t);
                #pragma clang loop unroll(full)
                for (int b = 0; b < B; ++b)
                    acc[b][t] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + b*k + j + 8*t), acc[b][t]);
            }
        }
        for (int b = 0; b < B; ++b) {
            auto sum = acc[b][0];
            if constexpr (U == 2) sum = _mm256_add_ps(sum, acc[b][1]);
            y[b*n + i] = sum8(sum);
        }
    }
}

template<class T>
static int dispatch(const T* w, const float* x, float* y, int n, int k, int b) {
    if (n <= 0 || n > 32768 || k <= 0 || k > 32768 || k % 16) return -1;
    #define RUN(B) case B: product<B>(w,x,y,n,k); return 0;
    switch (b) {
        RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6) RUN(7) RUN(8)
        default: return -1;
    }
    #undef RUN
}
extern "C" int fused(const uint16_t* w,const float* x,float* y,int n,int k,int b) {
    return dispatch(w,x,y,n,k,b);
}
extern "C" int separate(const float* w,const float* x,float* y,int n,int k,int b) {
    return dispatch(w,x,y,n,k,b);
}
