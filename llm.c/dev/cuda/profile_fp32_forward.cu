// Build from llm.c with scripts/forward_bench.py. Use the actual trainer
// dispatch, including the original baseline kernels, in both measurements.
#define TESTING
#include "../../train_gpt2_fp32.cu"
#include <algorithm>
#include <random>
#include <vector>

struct Buffer {
    std::vector<float> h;
    float* d;
    explicit Buffer(size_t n) : h(n) {
        cudaCheck(cudaMalloc(&d, n*sizeof(float)));
        cudaCheck(cudaMemset(d, 0, n*sizeof(float)));
    }
    ~Buffer() { cudaCheck(cudaFree(d)); }
    void upload() { cudaCheck(cudaMemcpy(d, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice)); }
    void read() { cudaCheck(cudaMemcpy(h.data(), d, h.size()*sizeof(float), cudaMemcpyDeviceToHost)); }
    void fill() {
        static std::mt19937 gen(1234);
        std::uniform_real_distribution<float> dist(-3.f, 3.f);
        for (auto& f : h) f = dist(gen);
        upload();
    }
};

static void check(double got, double expected, double& worst, double tol = 2e-5) {
    double e = fabs(got - expected);
    if (!isfinite(e) || e > tol) {
        fprintf(stderr, "got %.9g, expected %.9g (limit %.9g)\n", got, expected, tol);
        exit(1);
    }
    worst = std::max(worst, e);
}

template<class Launch>
void measure(const char* name, size_t bytes, Launch launch) {
    cudaEvent_t a, b;
    cudaCheck(cudaEventCreate(&a));
    cudaCheck(cudaEventCreate(&b));
    for (int i=0; i<10; ++i) launch(i%2);
    cudaCheck(cudaDeviceSynchronize());
    constexpr int repeats = 50;
    for (int round=0; round<10; ++round) {
        for (int k=0; k<2; ++k) {
            int opt = (k + round) % 2;
            cudaCheck(cudaEventRecord(a));
            for (int i=0; i<repeats; ++i) launch(opt);
            cudaCheck(cudaGetLastError());
            cudaCheck(cudaEventRecord(b));
            cudaCheck(cudaEventSynchronize(b));
            float ms;
            cudaCheck(cudaEventElapsedTime(&ms, a, b));
            double us = ms * 1000.0 / repeats;
            printf("%s,%s,%d,%.5f,%.5f\n", name, opt ? "cached" : "base",
                   round, us, bytes / (us * 1000.0));
        }
    }
    cudaCheck(cudaEventDestroy(a));
    cudaCheck(cudaEventDestroy(b));
}

static void ln(int n, int c, bool bench) {
    Buffer x(n*c), w(c), b(c), y(n*c), mean(n), rstd(n);
    x.fill(); w.fill(); b.fill();
    auto run = [&](int opt) {
        launch_ln(opt ? fp32_forward::BOTH : 0, y.d, mean.d, rstd.d, x.d, w.d, b.d, n, c);
    };
    if (bench) {
        // Useful payload counts input, output, mean and rstd. Exclude reused affine parameters.
        measure("ln", (2ull*n*c + 2ull*n)*sizeof(float), run);
        return;
    }
    std::fill_n(x.h.begin(), c, 2.f);
    x.upload();
    for (int opt=0; opt<=1; ++opt) {
        run(opt);
        y.read(); mean.read(); rstd.read();
        double worst = 0;
        for (int r=0; r<n; ++r) {
            double m = 0, v = 0;
            for (int i=0; i<c; ++i) m += x.h[r*c+i];
            m /= c;
            for (int i=0; i<c; ++i) {
                double diff = x.h[r*c+i] - m;
                v += diff*diff;
            }
            double s = 1.0 / sqrt(v/c + 1e-5);
            check(mean.h[r], m, worst);
            check(rstd.h[r], s, worst, 1e-4);
            for (int i=0; i<c; ++i) {
                check(y.h[r*c+i], (x.h[r*c+i]-m)*s*w.h[i]+b.h[i], worst);
            }
        }
        fprintf(stderr, "LN C=%d opt=%d max_abs=%.8g\n", c, opt, worst);
    }
}

static void sm(int heads, int t, bool bench) {
    Buffer x(heads*t*t), y(heads*t*t);
    x.fill();
    constexpr float scale = 0.125f;
    auto run = [&](int opt) {
        launch_sm(opt ? fp32_forward::BOTH : 0, y.d, scale, x.d, heads, t);
    };
    if (bench) {
        measure("sm", (size_t)heads*t*(t+1)*sizeof(float), run);
        return;
    }
    // Include a constant row and extreme scores. An invalid future token
    // must not change any probability, even if it is the largest score.
    std::fill_n(x.h.begin() + t, t, 3.f);
    x.h[2*t] = -10000.f; x.h[2*t+1] = 10000.f; x.h[3*t+4] = 20000.f;
    x.upload();
    for (int opt=0; opt<=1; ++opt) {
        cudaCheck(cudaMemset(y.d, 0, y.h.size()*sizeof(float)));
        run(opt);
        y.read();
        double worst = 0;
        for (int r=0; r<heads*t; ++r) {
            int n = r%t+1;
            const float* p = x.h.data()+r*t;
            double m = *std::max_element(p, p+n), sum = 0, actual = 0;
            for (int i=0; i<n; ++i) sum += exp((p[i]-m)*scale);
            for (int i=0; i<t; ++i) {
                double v = y.h[r*t+i];
                actual += v;
                check(v, i<n ? exp((p[i]-m)*scale)/sum : 0., worst, i<n ? 2e-5 : 0.);
            }
            check(actual, 1., worst);
        }
        fprintf(stderr, "SM T=%d opt=%d max_abs=%.8g\n", t, opt, worst);
    }
}

int main() {
    ln(17, 768, false);
    ln(17, 640, false);
    for (int t : {64, 128, 1024}) sm(1, t, false);
    puts("kernel,variant,round,us,effective_GB_s");
    ln(4096, 768, true);
    sm(48, 1024, true);
    return 0;
}
