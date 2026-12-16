#include <arm_neon.h>
#include <cstdint>

// Both versions share all arithmetic. Only the weight loads differ.
static inline float32x4_t load(const float* p) { return vld1q_f32(p); }
static inline float32x4_t load(const uint16_t* p) {
    // Move each BF16 bit pattern into the high half of an FP32 lane.
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
}
template<int B, class T>
static void product(const T* w, const float* x, float* y, int n, int k) {
    constexpr int U = B <= 4 ? 4 : 2; // fewer accumulators for large groups
    for (int i = 0; i < n; ++i) {
        float32x4_t acc[B][U] = {};
        for (int j = 0; j < k; j += 4 * U) {
            #pragma clang loop unroll(full)
            for (int t = 0; t < U; ++t) {
                auto v = load(w + i*k + j + 4*t);
                #pragma clang loop unroll(full)
                for (int b = 0; b < B; ++b)
                    acc[b][t] = vfmaq_f32(acc[b][t], v, vld1q_f32(x + b*k + j + 4*t));
            }
        }
        for (int b = 0; b < B; ++b) {
            auto sum = acc[b][0] + acc[b][1];
            if constexpr (U == 4) sum += acc[b][2] + acc[b][3];
            y[b*n + i] = vaddvq_f32(sum);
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
