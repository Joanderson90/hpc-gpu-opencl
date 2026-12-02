/*
 * kernel.cl : Gauss-Jordan com pivotamento parcial sobre [A | I] (double), GPU.
 *
 * Quatro kernels por iteracao k (ver o guia de estudo):
 *   k1_pivo       acha a linha p do pivo na coluna k (e o valor do pivo)
 *   k2_troca_norm troca as linhas k e p e normaliza a linha k
 *   k3_copia_f    copia a coluna k para o vetor f
 *   k4_elimina    M[i][j] -= f[i] * M[k][j] para todo i != k
 *
 * M tem N linhas e W = 2N colunas, row-major: elemento (i, j) em M[i*W + j].
 *
 * Variantes escolhidas na compilacao do programa (-D no clBuildProgram):
 *   COAL      1: dimensao 0 do NDRange do K4 percorre as COLUNAS (acesso coalescido)
 *             0: dimensao 0 percorre as LINHAS (acesso com salto de W doubles)
 *   USE_LOCAL 1: K1 faz reducao em __local (K1_WG work-items) e o K4 carrega
 *                a linha k e o vetor f em __local, com barrier
 *             2: so o K1 usa __local (reducao); o K4 le tudo direto da memoria global
 *             0: K1 usa 1 work-item e o K4 le tudo direto da memoria global
 *   USE_CONST 1: f e' lido como __constant no K4
 *   K1_WG        numero de work-items do K1 (potencia de 2), definido pelo host
 *   LOCAL_MAX    maior tamanho de tile local do K4 por dimensao (<= 512)
 */
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
/* a multiplicacao e a subtracao do K4 devem ser arredondadas em separado,
   como no serial (sem fma implicito) */
#pragma OPENCL FP_CONTRACT OFF

#ifndef COAL
#define COAL 1
#endif
#ifndef USE_LOCAL
#define USE_LOCAL 0
#endif
#ifndef USE_CONST
#define USE_CONST 0
#endif
/* K1: reducao em __local (USE_LOCAL 1 ou 2); K4: tiles em __local (USE_LOCAL 1) */
#define LOC_K1 (USE_LOCAL == 1 || USE_LOCAL == 2)
#define LOC_K4 (USE_LOCAL == 1)

#ifndef K1_WG
#define K1_WG 256
#endif
#ifndef LOCAL_MAX
#define LOCAL_MAX 512
#endif

/* divisao refinada: o operador / em double e' impreciso em alguns drivers
   (Mesa). Newton com fma + correcao do resto. */
inline double div_ref(double a, double b)
{
    double x = 1.0 / b;
    x = fma(x, fma(-b, x, 1.0), x);
    x = fma(x, fma(-b, x, 1.0), x);
    double t = a * x;
    double r = fma(-b, t, a);
    return fma(r, x, t);
}

/* ------------------------------------------------------------------ K1 */
__kernel void k1_pivo(__global const double *M, __global int *pv_i,
                      __global double *pv_v, int N, int W, int k)
{
#if LOC_K1
    __local double lv[K1_WG];
    __local int li[K1_WG];
    int t = (int)get_local_id(0);
    double best = -1.0;
    int bi = N;
    for (int i = k + t; i < N; i += K1_WG) {
        double v = fabs(M[(size_t)i * W + k]);
        if (v > best) { best = v; bi = i; }       /* i cresce: empate fica com o menor */
    }
    lv[t] = best; li[t] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = K1_WG / 2; s > 0; s >>= 1) {
        if (t < s) {
            double vb = lv[t + s]; int ib = li[t + s];
            if (vb > lv[t] || (vb == lv[t] && ib < li[t])) { lv[t] = vb; li[t] = ib; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (t == 0) {
        pv_i[0] = li[0];
        pv_v[0] = M[(size_t)li[0] * W + k];
    }
#else
    /* versao simples: um unico work-item varre a coluna inteira */
    if (get_global_id(0) == 0) {
        double best = fabs(M[(size_t)k * W + k]);
        int bi = k;
        for (int i = k + 1; i < N; i++) {
            double v = fabs(M[(size_t)i * W + k]);
            if (v > best) { best = v; bi = i; }
        }
        pv_i[0] = bi;
        pv_v[0] = M[(size_t)bi * W + k];
    }
#endif
}

/* ------------------------------------------------------------------ K2 */
/* um work-item por coluna j (j = j0 + get_global_id(0)) */
__kernel void k2_troca_norm(__global double *M, __global const int *pv_i,
                            __global const double *pv_v, int W, int k, int j0)
{
    int j = j0 + (int)get_global_id(0);
    if (j >= W) return;
    int p = pv_i[0];
    double piv = pv_v[0];
    double a = M[(size_t)k * W + j];
    if (p != k) {
        double b = M[(size_t)p * W + j];
        M[(size_t)p * W + j] = a;
        a = b;
    }
    M[(size_t)k * W + j] = div_ref(a, piv);
}

/* ------------------------------------------------------------------ K3 */
/* um work-item por linha i */
__kernel void k3_copia_f(__global const double *M, __global double *f,
                         int N, int W, int k)
{
    int i = (int)get_global_id(0);
    if (i < N) f[i] = M[(size_t)i * W + k];
}

/* ------------------------------------------------------------------ K4 */
#if USE_CONST
#define FPTR __constant double *
#else
#define FPTR __global const double *
#endif

__kernel void k4_elimina(__global double *M, FPTR f, int N, int W, int k, int j0)
{
#if COAL
    int j = j0 + (int)get_global_id(0);
    int i = (int)get_global_id(1);
    int lj = (int)get_local_id(0), li = (int)get_local_id(1);
#else
    int i = (int)get_global_id(0);
    int j = j0 + (int)get_global_id(1);
    int li = (int)get_local_id(0), lj = (int)get_local_id(1);
#endif

#if LOC_K4
    /* tiles: trecho da linha k e trecho de f usados por este work-group */
    __local double rowk[LOCAL_MAX];
    __local double fl[LOCAL_MAX];
    if (li == 0) rowk[lj] = (j < W) ? M[(size_t)k * W + j] : 0.0;
#if !USE_CONST
    if (lj == 0) fl[li] = (i < N) ? f[i] : 0.0;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j >= W || i >= N || i == k) return;
    double rk = rowk[lj];
#if USE_CONST
    double fi = f[i];
#else
    double fi = fl[li];
#endif
#else
    if (j >= W || i >= N || i == k) return;
    double rk = M[(size_t)k * W + j];
    double fi = f[i];
#endif
    M[(size_t)i * W + j] -= fi * rk;
}
