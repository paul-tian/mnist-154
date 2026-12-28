// Adapted for 57-byte MNIST experiment from ajanraj/mnist (MIT, see LICENSE).
#include <bit>
#include <cstdint>

#include <cmath>
#include <random>
#include <algorithm>
#include <vector>
#include <numeric>
using namespace std;

// Fixed stream for the recorded search. The shuffle order also depends on libstdc++.
struct RNG {
    using result_type = uint32_t;
    uint64_t z;
    RNG(uint64_t s) : z(s + 0x836837463298ad4fULL) {
        for (int i = 0; i < 10; i++)
            (*this)();
    }
    static constexpr uint32_t min() { return 0; }
    static constexpr uint32_t max() { return UINT32_MAX; }
    uint32_t operator()() {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        return z >> 32;
    }
    float rf() { return (((*this)() >> 8) + .5f) * (1.f / 16777216); }
    int ri(int n) { return uint64_t((*this)()) * n >> 32; }
};
static inline float expn(float a) {
    // exp(x) for x<=0
    float y = max(-100.f, a * 1.44269504f);
    float k = floor(y);
    float r = y - k;
    float c = std::bit_cast<float>((int(k) + 127) << 23);
    return c *
           (1 + r * (.69314718f + r * (.2402265f + r * (.0555041f + r * (.009618f + r * .001333f)))));
}
constexpr int P = 128;

// Simulated annealing on the quadratic approximation to the regression loss.
extern "C" void anneal(int d, int n, const float *C, const float *G, const float *H, const float *w,
                       int seed, int steps, float T, float end, int ns, float bi, float be, int *out) {
    int N = d * 10;
    alignas(64) float B[10][P];
    vector<float> diag1(d * P), diag2(d * P);
    vector<float> grad(N), grad2(N), delta(N);
    vector<int> order(d);
    iota(order.begin(), order.end(), 0);
    for (int k = 0; k < 10; k++)
        for (int a = 0; a < n; a++)
            B[k][a] = C[10 * a + k];
    for (int i = 0; i < d; i++)
        for (int a = 0; a < n; a++) {
            for (int p = 0; p < 10; p++)
                for (int q = 0; q < 10; q++) {
                    diag1[i * P + a] +=
                        .5f * G[(10 * i + p) * N + 10 * i + q] * C[a * 10 + p] * C[a * 10 + q];
                    diag2[i * P + a] +=
                        .5f * H[(10 * i + p) * N + 10 * i + q] * C[a * 10 + p] * C[a * 10 + q];
                }
        }
    RNG rng(seed);
    for (int it = 0; it < ns; it++, out += d) {
        for (int i = 0; i < d; i++)
            out[i] = rng.ri(n);
        for (int i = 0; i < N; i++)
            delta[i] = C[10 * out[i / 10] + i % 10] - w[i];
        auto recompute = [&]() {
            fill(grad.begin(), grad.end(), 0.f);
            fill(grad2.begin(), grad2.end(), 0.f);
            for (int i = 0; i < N; i++) {
                if (!delta[i])
                    continue;
                for (int j = 0; j < N; j++) {
                    grad[j] += delta[i] * G[N * i + j];
                    grad2[j] += delta[i] * H[N * i + j];
                }
            }
        };
        recompute();
        for (int l = 0; l < steps; l++) {
            if (l % 512 == 511)
                recompute();
            float u = float(l) / steps;
            float temp = T * powf(end / T, u);
            float beta = min(1.f, max(0.f, (u - .3f) * 2.f));
            float b = bi * powf(be / bi, beta);
            shuffle(order.begin(), order.end(), rng);
            for (int i : order) {
                float v[10];
                int m = i * 10, a0 = out[i];
                for (int k = 0; k < 10; k++) {
                    int j = m + k;
                    float sum = grad[j] + b * grad2[j];
                    for (int h = 0; h < 10; h++)
                        sum -= C[10 * a0 + h] * (G[N * j + m + h] + b * H[N * j + m + h]);
                    v[k] = sum;
                }
                alignas(64) float cost[P];
                for (int a = 0; a < n; a++) {
                    float sum = diag1[i * P + a] + b * diag2[i * P + a];
                    for (int k = 0; k < 10; k++)
                        sum += v[k] * B[k][a];
                    cost[a] = sum;
                }
                float low = cost[0];
                for (int a = 1; a < n; a++)
                    low = min(low, cost[a]);
                int pick = 0;
                if (u > .975f) {
                    for (int a = 1; a < n; a++)
                        if (cost[a] < cost[pick])
                            pick = a;
                } else {
                    float z = 0;
                    for (int a = 0; a < n; a++) {
                        float diff = (low - cost[a]) / temp;
                        cost[a] = expn(diff);
                        z += cost[a];
                    }
                    float r = rng.rf() * z;
                    while (pick < n - 1 && (r -= cost[pick]) > 0)
                        ++pick;
                }
                if (pick == a0)
                    continue;
                out[i] = pick;
                for (int k = 0; k < 10; k++) {
                    float diff = C[10 * pick + k] - C[10 * a0 + k];
                    delta[m + k] = C[10 * pick + k] - w[m + k];
                    for (int j = 0; j < N; j++) {
                        grad[j] += diff * G[N * (m + k) + j];
                        grad2[j] += diff * H[N * (m + k) + j];
                    }
                }
            }
        }
    }
}

// Row-major per-image logits. Stable softmax and gradient, no AVX-512.
inline float scoregrad(int N,const int *y,const float *input,float* grad,float k,int power){
 float loss=0;
 for(int i=0;i<N;i++){
  auto z=input+i*10;auto g=grad+i*10;
  float hi=*max_element(z,z+10),sum=0;
  for(int j=0;j<10;j++)sum+=(g[j]=expn((z[j]-hi)*k));
  float p=g[y[i]]/sum;
  if(power>=2)p=sqrtf(p);
  if(power==4)p=sqrtf(p);
  loss+=1-p;
  for(int j=0;j<10;j++)g[j]*=p/sum;
  g[y[i]]-=p;
 }
 return power*loss/N;
}
// Optimize blocks of bytes against a subsample, retaining one checkpoint per temperature.
extern "C" void block(int d, int n, int N, const float *C, const float *X, const int *y, const float *G,
                      const float *H, const float *R, int *out, int seed, int steps, float t1, float t2,
                      float k1, float k2, int power, float flow, float fhigh, int chunk,
                      int *checkpoints, int sweeps, int maxsize, float breadth, int policy) {
    RNG rng(seed);
    alignas(64) float basis[10 * P];
    for (int j = 0; j < 10; j++)
        for (int a = 0; a < n; a++)
            basis[j * P + a] = C[10 * a + j];
    vector<float> z(10 * N), grad(10 * N), z1(10 * N), grad1(10 * N), diag1(d * P), diag2(d * P);
    vector<float> g1(d * 10), g2(d * 10), bb(10), gg(d * 10);
    vector<float> u1(d * 10), u2(d * 10);
    vector<int> order(d), idx(d), best(out, out + d);
    int D = d * 10;
    iota(order.begin(), order.end(), 0);
    for (int i = 0; i < d; i++)
        for (int a = 0; a < n; a++) {
            float r = 0, s = 0;
            for (int j = 0; j < 10; j++)
                for (int k = 0; k < 10; k++) {
                    float m = .5f * C[10 * a + j] * C[10 * a + k];
                    r += m * G[(10 * i + j) * D + 10 * i + k];
                    s += m * H[(10 * i + j) * D + 10 * i + k];
                }
            diag1[i * P + a] = r;
            diag2[i * P + a] = s;
        }
    auto makelogits = [&](const int *is, float *ls) {
        fill(ls,ls+N*10,0.f);
        for(int i=0;i<d;i++){
          auto w=C+is[i]*10;
          for(int m=0;m<N;m++)
           for(int j=0;j<10;j++)ls[m*10+j]+=X[i*N+m]*w[j];
        }
    };
    auto test = [&](const int *is, vector<float> &l, vector<float> &grad, float k) {
        makelogits(is, l.data());
        return scoregrad(N, y, l.data(), grad.data(), k, power);
    };
    // Split the gradient into a class bias and the remaining feature-dependent part.
    auto recalc = [&](float K) {
        fill(gg.begin(),gg.end(),0.f);
        fill(bb.begin(),bb.end(),0.f);
        for(int i=0;i<d;i++)
         for(int m=0;m<N;m++)for(int j=0;j<10;j++)
          gg[i*10+j]+=X[i*N+m]*grad[m*10+j];
        for(int m=0;m<N;m++)for(int j=0;j<10;j++)bb[j]+=grad[m*10+j];
        for(auto &v:gg)v*=K/N;
        for(auto &v:bb)v*=K/N;
        for (int j = 0; j < D; j++) {
            float u = 0;
            for (int k = 0; k < 10; k++)
                u += R[j * 10 + k] * bb[k];
            g2[j] = u;
            g1[j] = gg[j] - u;
        }
    };
    float loss = 0, bestval = 1e20f, K = k1;
    for (int l = 0; l < steps; l++) {
        float u = (l + .5f) / steps;
        float T = t1 * powf(t2 / t1, u);
        if (l % chunk == 0) {
            K = k1 + (k2 - k1) * u;
            loss = test(out, z, grad, K);
            bestval = loss;
            copy(out, out + d, best.begin());
            recalc(K);
        }
        // Randomly choose a block of bytes, then make several Gibbs sweeps on it.
        float denominator = flow * powf(fhigh / flow, rng.rf());
        float b0 = expf(-rng.rf() * 4.9f), temp = breadth * expf(-1.6f * rng.rf());
        int size = min(d, 5 + rng.ri(maxsize - 4));
        int its = 3 + rng.ri(sweeps - 2);
        if (rng.rf() < .18f) {
            size = d;
            its = 2 + rng.ri(9);
            b0 = .02f + .3f * rng.rf();
        }
        if (rng.rf() < .2f) {
            temp *= .4f;
            b0 *= .07f;
        }
        if (rng.rf() < .4f)
            shuffle(order.begin(), order.end(), rng);
        else {
            int pos = rng.ri(d);
            for (int i = 0; i < d; i++)
                order[i] = (pos + i) % d;
        }
        copy(out, out + d, idx.begin());
        for (int j = 0; j < D; j++) {
            u1[j] = g1[j] / denominator;
            u2[j] = g2[j] / denominator;
        }
        for (int l2 = 0; l2 < its; l2++) {
            float u = float(l2) / max(1, its - 1);
            float b = b0 * powf(1 / b0, min(1.f, u * 1.4f));
            float t = temp * powf(.07f, u);
            shuffle(order.begin(), order.begin() + size, rng);
            for (int ii = 0; ii < size; ii++) {
                int i = order[ii], bse = idx[i];
                float h[10];
                for (int k = 0; k < 10; k++) {
                    int m = i * 10 + k;
                    float val = u1[m] + b * u2[m];
                    for (int a = 0; a < 10; a++)
                        val -= (G[D * m + i * 10 + a] + b * H[D * m + i * 10 + a]) * C[10 * bse + a];
                    h[k] = val;
                }
                alignas(64) float E[P];
                for (int a = 0; a < n; a++) {
                    float e = diag1[i * P + a] + b * diag2[i * P + a];
                    for (int j = 0; j < 10; j++)
                        e += basis[P * j + a] * h[j];
                    E[a] = e;
                }
                int pick = 0;
                float low = E[0];
                for (int a = 1; a < n; a++)
                    low = min(low, E[a]);
                if (l2 + 1 == its) {
                    for (int a = 1; a < n; a++)
                        if (E[a] < E[pick])
                            pick = a;
                } else {
                    float sum = 0;
                    for (int a = 0; a < n; a++) {
                        E[a] = expn((low - E[a]) / t);
                        sum += E[a];
                    }
                    float r = rng.rf() * sum;
                    while (pick < n - 1 && (r -= E[pick]) > 0)
                        ++pick;
                }
                if (pick == bse)
                    continue;
                idx[i] = pick;
                for (int k = 0; k < 10; k++) {
                    float diff = C[10 * pick + k] - C[10 * bse + k];
                    int m = i * 10 + k;
                    for (int j = 0; j < D; j++) {
                        u1[j] += diff * G[D * m + j];
                        u2[j] += diff * H[D * m + j];
                    }
                }
            }
        }
        int changes = 0;
        float cost = 0;
        for (int j = 0; j < d; j++)
            if (out[j] != idx[j]) {
                ++changes;
                for (int k = 0; k < 10; k++) {
                    int r = 10 * j + k;
                    cost += .5f * (C[idx[j] * 10 + k] - C[out[j] * 10 + k]) *
                            (gg[r] + denominator * (u1[r] + u2[r]));
                }
            }
        // The quadratic model only proposes edits. Compare actual losses before accepting.
        if (changes && (cost < .0045f + 2 * T || rng.rf() < .08f)) {
            float e = test(idx.data(), z1, grad1, K);
            if (e < loss || (e - loss < 13 * T && rng.rf() < expf((loss - e) / T))) {
                copy(idx.begin(), idx.end(), out);
                loss = e;
                z.swap(z1);
                grad.swap(grad1);
                recalc(K);
                if (loss < bestval) {
                    best = idx;
                    bestval = loss;
                }
            }
        }
        if ((l + 1) % chunk == 0) {
            if (policy && rng.rf() < .72f) {
                copy(best.begin(), best.end(), out);
            }
            copy(best.begin(), best.end(), checkpoints + (l / chunk) * d);
        }
    }
}
