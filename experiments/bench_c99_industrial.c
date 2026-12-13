#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define OBS_DIM   4
#define N_ACTIONS 2
#define M_UNITS   256
#define K_WINNERS 16
#define C_FANIN   4
#define H1        64
#define H2        32

static uint32_t g_rng = 2463534242u;
static inline float randf(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return ((float)(x & 0x00FFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

/* =========================================================
 * 1. SCDT v1.1 (C99 puro, memoria 100% estática, cero malloc)
 * ========================================================= */
typedef struct {
    uint8_t  conn_idx[M_UNITS][C_FANIN];
    float    conn_w[M_UNITS][C_FANIN];
    float    bias[M_UNITS];

    float    w_fast[N_ACTIONS][M_UNITS];
    float    w_slow[N_ACTIONS][M_UNITS];
    float    traces[N_ACTIONS][M_UNITS];

    uint8_t  in_active[N_ACTIONS][M_UNITS];
    uint8_t  active_a[N_ACTIONS * M_UNITS];
    uint16_t active_m[N_ACTIONS * M_UNITS];
    int      active_n;

    uint16_t cur_idx[K_WINNERS];
    float    cur_phi[K_WINNERS];
    uint16_t nxt_idx[K_WINNERS];
    float    nxt_phi[K_WINNERS];
    int      has_cache;

    float err_fast, err_slow, surprise_bar, g;
} SCDTv11;

static void scdt_init(SCDTv11 *a) {
    memset(a, 0, sizeof(*a));
    for (int m = 0; m < M_UNITS; ++m) {
        for (int j = 0; j < C_FANIN; ++j) {
            a->conn_idx[m][j] = (uint8_t)(m * C_FANIN + j) % OBS_DIM;
            a->conn_w[m][j]   = randf() * 0.5f;
        }
        a->bias[m] = randf() * 0.8f;
    }
    a->err_fast = 0.1f; a->err_slow = 0.1f;
    a->surprise_bar = 1.0f; a->g = 0.5f;
}

static inline void project_exact_topk(
    const SCDTv11 *a, const float x[OBS_DIM],
    uint16_t top_idx[K_WINNERS], float phi[K_WINNERS]
) {
    int min_pos = 0;
    float min_val = 1e30f, cutoff = -1e30f;

    for (int m = 0; m < K_WINNERS; ++m) {
        float acc = a->bias[m]
            + a->conn_w[m][0] * x[a->conn_idx[m][0]]
            + a->conn_w[m][1] * x[a->conn_idx[m][1]]
            + a->conn_w[m][2] * x[a->conn_idx[m][2]]
            + a->conn_w[m][3] * x[a->conn_idx[m][3]];
        top_idx[m] = (uint16_t)m;
        phi[m] = acc;
        if (acc < min_val) { min_val = acc; min_pos = m; }
    }
    for (int m = K_WINNERS; m < M_UNITS; ++m) {
        float acc = a->bias[m]
            + a->conn_w[m][0] * x[a->conn_idx[m][0]]
            + a->conn_w[m][1] * x[a->conn_idx[m][1]]
            + a->conn_w[m][2] * x[a->conn_idx[m][2]]
            + a->conn_w[m][3] * x[a->conn_idx[m][3]];
        if (acc > min_val) {
            if (min_val > cutoff) cutoff = min_val;
            top_idx[min_pos] = (uint16_t)m;
            phi[min_pos] = acc;
            int mp = 0; float mv = phi[0];
            for (int j = 1; j < K_WINNERS; ++j) {
                if (phi[j] < mv) { mv = phi[j]; mp = j; }
            }
            min_pos = mp; min_val = mv;
        } else if (acc > cutoff) {
            cutoff = acc;
        }
    }
    float norm_sq = 0.0f;
    for (int i = 0; i < K_WINNERS; ++i) {
        float v = phi[i] - cutoff;
        if (v < 1e-6f) v = 1e-6f;
        phi[i] = v;
        norm_sq += v * v;
    }
    float inv_n = 1.0f / sqrtf(norm_sq);
    for (int i = 0; i < K_WINNERS; ++i) phi[i] *= inv_n;
}

static inline void project_block_wta(
    const SCDTv11 *a, const float x[OBS_DIM],
    uint16_t top_idx[K_WINNERS], float phi[K_WINNERS]
) {
    const int bsz = M_UNITS / K_WINNERS;
    float norm_sq = 0.0f;
    for (int b = 0; b < K_WINNERS; ++b) {
        int start = b * bsz, best_m = start;
        float best_v = -1e30f, second_v = -1e30f;
        for (int m = start; m < start + bsz; ++m) {
            float acc = a->bias[m]
                + a->conn_w[m][0] * x[a->conn_idx[m][0]]
                + a->conn_w[m][1] * x[a->conn_idx[m][1]]
                + a->conn_w[m][2] * x[a->conn_idx[m][2]]
                + a->conn_w[m][3] * x[a->conn_idx[m][3]];
            if (acc > best_v) { second_v = best_v; best_v = acc; best_m = m; }
            else if (acc > second_v) { second_v = acc; }
        }
        float v = best_v - second_v;
        if (v < 1e-6f) v = 1e-6f;
        top_idx[b] = (uint16_t)best_m;
        phi[b] = v;
        norm_sq += v * v;
    }
    float inv_n = 1.0f / sqrtf(norm_sq);
    for (int i = 0; i < K_WINNERS; ++i) phi[i] *= inv_n;
}

static int scdt_step(SCDTv11 *a, const float obs[OBS_DIM], const float nobs[OBS_DIM], float reward, int use_block) {
    if (a->has_cache) {
        memcpy(a->cur_idx, a->nxt_idx, sizeof(a->cur_idx));
        memcpy(a->cur_phi, a->nxt_phi, sizeof(a->cur_phi));
    } else {
        if (use_block) project_block_wta(a, obs, a->cur_idx, a->cur_phi);
        else           project_exact_topk(a, obs, a->cur_idx, a->cur_phi);
    }

    float g = a->g, omg = 1.0f - g;
    int best_act = 0; float best_q = -1e30f;
    for (int act = 0; act < N_ACTIONS; ++act) {
        float qf = 0.0f, qs = 0.0f;
        for (int i = 0; i < K_WINNERS; ++i) {
            uint16_t idx = a->cur_idx[i];
            float p = a->cur_phi[i];
            qf += a->w_fast[act][idx] * p;
            qs += a->w_slow[act][idx] * p;
        }
        float q = g * qf + omg * qs;
        if (q > best_q) { best_q = q; best_act = act; }
    }

    if (use_block) project_block_wta(a, nobs, a->nxt_idx, a->nxt_phi);
    else           project_exact_topk(a, nobs, a->nxt_idx, a->nxt_phi);
    a->has_cache = 1;

    float max_nq = -1e30f;
    for (int act = 0; act < N_ACTIONS; ++act) {
        float qf = 0.0f, qs = 0.0f;
        for (int i = 0; i < K_WINNERS; ++i) {
            uint16_t idx = a->nxt_idx[i];
            float p = a->nxt_phi[i];
            qf += a->w_fast[act][idx] * p;
            qs += a->w_slow[act][idx] * p;
        }
        float q = g * qf + omg * qs;
        if (q > max_nq) max_nq = q;
    }

    float delta = (reward + 0.99f * max_nq) - best_q;
    if (delta > 10.0f) delta = 10.0f; else if (delta < -10.0f) delta = -10.0f;
    float abs_err = fabsf(delta);
    a->err_fast = 0.85f * a->err_fast + 0.15f * abs_err;
    a->err_slow = 0.99f * a->err_slow + 0.01f * abs_err;
    a->surprise_bar = a->err_fast / (a->err_slow + 1e-6f);
    float logit = 3.0f * (a->surprise_bar - 1.35f);
    if (logit > 15.0f) logit = 15.0f; else if (logit < -15.0f) logit = -15.0f;
    g = 0.1f + 0.85f / (1.0f + expf(-logit));
    a->g = g;

    float lr_fast = 0.18f * (0.6f + 1.4f * g);
    float lr_slow = 0.03f * (1.1f - 0.8f * g);
    int high_s = (a->surprise_bar > 1.35f * 1.3f);
    if (high_s) {
        for (int act = 0; act < N_ACTIONS; ++act)
            for (int i = 0; i < K_WINNERS; ++i)
                a->w_slow[act][a->cur_idx[i]] *= 0.85f;
    }

    float decay = high_s ? (0.99f * 0.75f * 0.5f) : (0.99f * 0.75f);
    int i = 0;
    while (i < a->active_n) {
        uint8_t act = a->active_a[i];
        uint16_t m  = a->active_m[i];
        float t = a->traces[act][m] * decay;
        if (fabsf(t) < 0.01f) {
            a->traces[act][m] = 0.0f;
            a->in_active[act][m] = 0;
            a->active_n--;
            a->active_a[i] = a->active_a[a->active_n];
            a->active_m[i] = a->active_m[a->active_n];
        } else {
            a->traces[act][m] = t;
            i++;
        }
    }

    for (int j = 0; j < K_WINNERS; ++j) {
        uint16_t m = a->cur_idx[j];
        float v = a->traces[best_act][m] + a->cur_phi[j];
        if (v > 2.0f) v = 2.0f; else if (v < -2.0f) v = -2.0f;
        a->traces[best_act][m] = v;
        if (!a->in_active[best_act][m]) {
            a->in_active[best_act][m] = 1;
            a->active_a[a->active_n] = (uint8_t)best_act;
            a->active_m[a->active_n] = m;
            a->active_n++;
        }
    }

    float sf = lr_fast * delta, ss = lr_slow * delta, cf = 0.08f * (1.0f - g);
    for (int j = 0; j < a->active_n; ++j) {
        uint8_t act = a->active_a[j];
        uint16_t m  = a->active_m[j];
        float t = a->traces[act][m];
        float wf = a->w_fast[act][m] + sf * t;
        a->w_fast[act][m] = wf;
        float ws = a->w_slow[act][m] + ss * t;
        a->w_slow[act][m] = ws + cf * (wf - ws);
    }
    return best_act;
}

/* =========================================================
 * 2. StreamQ(lambda)+ObGD (4->64->32->2, C99 puro, float32)
 * ========================================================= */
typedef struct {
    float W1[OBS_DIM][H1], b1[H1];
    float W2[H1][H2],      b2[H2];
    float W3[H2][N_ACTIONS], b3[N_ACTIONS];
    float eW1[OBS_DIM][H1], eb1[H1];
    float eW2[H1][H2],      eb2[H2];
    float eW3[H2][N_ACTIONS], eb3[N_ACTIONS];
    float h1[H1], h2[H2], nh1[H1], nh2[H2], dh2[H2];
} StreamQ;

static void streamq_init(StreamQ *a) {
    memset(a, 0, sizeof(*a));
    for (int i = 0; i < OBS_DIM; ++i) for (int j = 0; j < H1; ++j) a->W1[i][j] = randf() * 0.2f;
    for (int i = 0; i < H1; ++i)      for (int j = 0; j < H2; ++j) a->W2[i][j] = randf() * 0.1f;
    for (int i = 0; i < H2; ++i)      for (int j = 0; j < N_ACTIONS; ++j) a->W3[i][j] = randf() * 0.1f;
}

static int streamq_step(StreamQ *a, const float x[OBS_DIM], const float nx[OBS_DIM], float reward) {
    for (int j = 0; j < H1; ++j) {
        float s = a->b1[j];
        for (int i = 0; i < OBS_DIM; ++i) s += x[i] * a->W1[i][j];
        a->h1[j] = (s > 0.0f) ? s : 0.01f * s;
    }
    for (int j = 0; j < H2; ++j) {
        float s = a->b2[j];
        for (int i = 0; i < H1; ++i) s += a->h1[i] * a->W2[i][j];
        a->h2[j] = (s > 0.0f) ? s : 0.01f * s;
    }
    int best_a = 0; float best_q = -1e30f;
    for (int act = 0; act < N_ACTIONS; ++act) {
        float s = a->b3[act];
        for (int i = 0; i < H2; ++i) s += a->h2[i] * a->W3[i][act];
        if (s > best_q) { best_q = s; best_a = act; }
    }
    for (int j = 0; j < H1; ++j) {
        float s = a->b1[j];
        for (int i = 0; i < OBS_DIM; ++i) s += nx[i] * a->W1[i][j];
        a->nh1[j] = (s > 0.0f) ? s : 0.01f * s;
    }
    for (int j = 0; j < H2; ++j) {
        float s = a->b2[j];
        for (int i = 0; i < H1; ++i) s += a->nh1[i] * a->W2[i][j];
        a->nh2[j] = (s > 0.0f) ? s : 0.01f * s;
    }
    float max_nq = -1e30f;
    for (int act = 0; act < N_ACTIONS; ++act) {
        float s = a->b3[act];
        for (int i = 0; i < H2; ++i) s += a->nh2[i] * a->W3[i][act];
        if (s > max_nq) max_nq = s;
    }

    float delta = (reward + 0.99f * max_nq) - best_q;
    float gl = 0.99f * 0.8f, z_sum = 0.0f;

    for (int i = 0; i < H2; ++i) {
        for (int act = 0; act < N_ACTIONS; ++act) {
            float e = gl * a->eW3[i][act] + ((act == best_a) ? a->h2[i] : 0.0f);
            a->eW3[i][act] = e; z_sum += fabsf(e);
        }
    }
    for (int act = 0; act < N_ACTIONS; ++act) {
        float e = gl * a->eb3[act] + ((act == best_a) ? 1.0f : 0.0f);
        a->eb3[act] = e; z_sum += fabsf(e);
    }
    for (int j = 0; j < H2; ++j) {
        float d2 = a->W3[j][best_a] * ((a->h2[j] > 0.0f) ? 1.0f : 0.01f);
        a->dh2[j] = d2;
        float eb = gl * a->eb2[j] + d2;
        a->eb2[j] = eb; z_sum += fabsf(eb);
        for (int i = 0; i < H1; ++i) {
            float e = gl * a->eW2[i][j] + a->h1[i] * d2;
            a->eW2[i][j] = e; z_sum += fabsf(e);
        }
    }
    for (int j = 0; j < H1; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < H2; ++k) acc += a->dh2[k] * a->W2[j][k];
        float d1 = acc * ((a->h1[j] > 0.0f) ? 1.0f : 0.01f);
        float eb = gl * a->eb1[j] + d1;
        a->eb1[j] = eb; z_sum += fabsf(eb);
        for (int i = 0; i < OBS_DIM; ++i) {
            float e = gl * a->eW1[i][j] + x[i] * d1;
            a->eW1[i][j] = e; z_sum += fabsf(e);
        }
    }
    float denom = 2.0f * fabsf(delta) * z_sum * 0.01f;
    float eff = (0.01f / (denom > 1.0f ? denom : 1.0f)) * delta;
    for (int i = 0; i < OBS_DIM; ++i) for (int j = 0; j < H1; ++j) a->W1[i][j] += eff * a->eW1[i][j];
    for (int j = 0; j < H1; ++j) a->b1[j] += eff * a->eb1[j];
    for (int i = 0; i < H1; ++i) for (int j = 0; j < H2; ++j) a->W2[i][j] += eff * a->eW2[i][j];
    for (int j = 0; j < H2; ++j) a->b2[j] += eff * a->eb2[j];
    for (int i = 0; i < H2; ++i) for (int act = 0; act < N_ACTIONS; ++act) a->W3[i][act] += eff * a->eW3[i][act];
    for (int act = 0; act < N_ACTIONS; ++act) a->b3[act] += eff * a->eb3[act];
    return best_a;
}

/* =========================================================
 * 3. Continual Backprop (4->64->32->2, C99 puro, float32)
 * ========================================================= */
typedef struct {
    float W1[OBS_DIM][H1], b1[H1];
    float W2[H1][H2],      b2[H2];
    float W3[H2][N_ACTIONS], b3[N_ACTIONS];
    float util1[H1], util2[H2];
    float h1[H1], h2[H2], nh1[H1], nh2[H2], dh2[H2];
} CBP;

static void cbp_init(CBP *a) {
    memset(a, 0, sizeof(*a));
    for (int i = 0; i < OBS_DIM; ++i) for (int j = 0; j < H1; ++j) a->W1[i][j] = randf() * 0.2f;
    for (int i = 0; i < H1; ++i)      for (int j = 0; j < H2; ++j) a->W2[i][j] = randf() * 0.1f;
    for (int i = 0; i < H2; ++i)      for (int j = 0; j < N_ACTIONS; ++j) a->W3[i][j] = randf() * 0.1f;
}

static int cbp_step(CBP *a, const float x[OBS_DIM], const float nx[OBS_DIM], float reward) {
    for (int j = 0; j < H1; ++j) {
        float s = a->b1[j];
        for (int i = 0; i < OBS_DIM; ++i) s += x[i] * a->W1[i][j];
        a->h1[j] = (s > 0.0f) ? s : 0.0f;
    }
    for (int j = 0; j < H2; ++j) {
        float s = a->b2[j];
        for (int i = 0; i < H1; ++i) s += a->h1[i] * a->W2[i][j];
        a->h2[j] = (s > 0.0f) ? s : 0.0f;
    }
    int best_a = 0; float best_q = -1e30f;
    for (int act = 0; act < N_ACTIONS; ++act) {
        float s = a->b3[act];
        for (int i = 0; i < H2; ++i) s += a->h2[i] * a->W3[i][act];
        if (s > best_q) { best_q = s; best_a = act; }
    }
    for (int j = 0; j < H1; ++j) {
        float s = a->b1[j];
        for (int i = 0; i < OBS_DIM; ++i) s += nx[i] * a->W1[i][j];
        a->nh1[j] = (s > 0.0f) ? s : 0.0f;
    }
    for (int j = 0; j < H2; ++j) {
        float s = a->b2[j];
        for (int i = 0; i < H1; ++i) s += a->nh1[i] * a->W2[i][j];
        a->nh2[j] = (s > 0.0f) ? s : 0.0f;
    }
    float max_nq = -1e30f;
    for (int act = 0; act < N_ACTIONS; ++act) {
        float s = a->b3[act];
        for (int i = 0; i < H2; ++i) s += a->nh2[i] * a->W3[i][act];
        if (s > max_nq) max_nq = s;
    }

    float delta = (reward + 0.99f * max_nq) - best_q;
    float eff = 0.005f * delta;

    for (int j = 0; j < H2; ++j) {
        float d2 = (a->h2[j] > 0.0f) ? a->W3[j][best_a] : 0.0f;
        a->dh2[j] = d2;
        a->W3[j][best_a] += eff * a->h2[j];
        a->b2[j] += eff * d2;
        float wsum = fabsf(a->W3[j][0]) + fabsf(a->W3[j][1]);
        a->util2[j] = 0.99f * a->util2[j] + 0.01f * a->h2[j] * wsum;
    }
    a->b3[best_a] += eff;
    for (int i = 0; i < H1; ++i) {
        float acc = 0.0f, wsum = 0.0f;
        for (int j = 0; j < H2; ++j) {
            float w = a->W2[i][j];
            acc += a->dh2[j] * w;
            wsum += fabsf(w);
            a->W2[i][j] = w + eff * a->h1[i] * a->dh2[j];
        }
        float d1 = (a->h1[i] > 0.0f) ? acc : 0.0f;
        a->b1[i] += eff * d1;
        for (int k = 0; k < OBS_DIM; ++k) a->W1[k][i] += eff * x[k] * d1;
        a->util1[i] = 0.99f * a->util1[i] + 0.01f * a->h1[i] * wsum;
    }
    return best_a;
}

int main(void) {
    const int WARMUP = 5000, SAMPLES = 10000, BATCH = 10;
    static double lat[10000];
    static float stream[1024][OBS_DIM];
    for (int i = 0; i < 1024; ++i)
        for (int d = 0; d < OBS_DIM; ++d)
            stream[i][d] = sinf((float)i * 0.05f + (float)d * 1.1f) * 0.25f;

    static SCDTv11 scdt1, scdt2;
    static StreamQ sq;
    static CBP cbp;
    scdt_init(&scdt1); scdt_init(&scdt2); streamq_init(&sq); cbp_init(&cbp);

    printf("Static SRAM Footprint (zero malloc, float32):\n");
    printf("  SCDT v1.1 (M=256, k=16):     %6zu bytes (%5.2f KB)\n", sizeof(SCDTv11), sizeof(SCDTv11)/1024.0);
    printf("  StreamQ(lam)+ObGD (64->32):  %6zu bytes (%5.2f KB)\n", sizeof(StreamQ), sizeof(StreamQ)/1024.0);
    printf("  Continual Backprop (64->32): %6zu bytes (%5.2f KB)\n\n", sizeof(CBP), sizeof(CBP)/1024.0);

    const char *names[4] = {
        "SCDT v1.1 (Exact Top-k)",
        "SCDT v1.1 (Block-WTA)",
        "StreamQ(lam)+ObGD",
        "Continual Backprop"
    };
    double means[4];
    volatile int sink = 0;

    for (int m = 0; m < 4; ++m) {
        for (int i = 0; i < WARMUP; ++i) {
            int a = i & 1023, b = (i + 1) & 1023;
            if (m == 0) sink += scdt_step(&scdt1, stream[a], stream[b], 1.0f, 0);
            if (m == 1) sink += scdt_step(&scdt2, stream[a], stream[b], 1.0f, 1);
            if (m == 2) sink += streamq_step(&sq, stream[a], stream[b], 1.0f);
            if (m == 3) sink += cbp_step(&cbp, stream[a], stream[b], 1.0f);
        }
        double tot = 0.0;
        for (int s = 0; s < SAMPLES; ++s) {
            double t0 = now_us();
            for (int k = 0; k < BATCH; ++k) {
                int idx = (s * BATCH + k);
                int a = idx & 1023, b = (idx + 1) & 1023;
                if (m == 0) sink += scdt_step(&scdt1, stream[a], stream[b], 1.0f, 0);
                if (m == 1) sink += scdt_step(&scdt2, stream[a], stream[b], 1.0f, 1);
                if (m == 2) sink += streamq_step(&sq, stream[a], stream[b], 1.0f);
                if (m == 3) sink += cbp_step(&cbp, stream[a], stream[b], 1.0f);
            }
            double us = (now_us() - t0) / (double)BATCH;
            lat[s] = us; tot += us;
        }
        qsort(lat, SAMPLES, sizeof(double), cmp_double);
        means[m] = tot / SAMPLES;
        printf("%-26s | Mean: %6.3f us | p50: %6.3f us | p99: %6.3f us | Max Freq: %7.1f kHz\n",
               names[m], means[m], lat[SAMPLES/2], lat[(int)(SAMPLES*0.99)], 1000.0 / means[m]);
    }
    printf("\nSpeedup SCDT Exact vs StreamQ: %.2fx | vs CBP: %.2fx (sink=%d)\n",
           means[2]/means[0], means[3]/means[0], sink);
    printf("Speedup SCDT Block vs StreamQ: %.2fx | vs CBP: %.2fx\n",
           means[2]/means[1], means[3]/means[1]);
    return 0;
}
