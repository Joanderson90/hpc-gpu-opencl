/*
 * pico_gpu.c -- picos MEDIDOS da GPU em double (entregavel; usado pelo run_all.sh, modo "picos").
 *
 * O enunciado compara banda e GFLOPS com os picos da TITAN RTX. Como a GPU usada e' a RX 550,
 * este programa mede os picos desta placa, em double (o tipo usado pelo algoritmo):
 *  B banda efetiva da soma de vetores em double, por local size (eventos OpenCL);
 *  C taxa de multiplicacao-soma (GFLOPS) em float e em double, contra os picos teoricos;
 *  V divergencia de desvio: mesmo trabalho nos dois caminhos, com e sem divergencia na wavefront (3.5.4)
 *  D so o double da parte C (para plataformas em que o kernel float derruba o compilador)
 *  A exatidao de +, *, /, sqrt e fma em double na GPU contra a CPU, em ulps (justifica div_ref);
 *  R divisao REFINADA (inverso por Newton com fma, sem usar o operador /), em ulps.
 *
 * Compilacao:  gcc -O2 -Wall -o pico_gpu pico_gpu.c -lOpenCL -lm
 * Uso:         RUSTICL_ENABLE=radeonsi RUSTICL_FEATURES=fp64 ./pico_gpu [reps_banda=200] [pico_GB/s=96]
 *                                                                [gpu|cpu] [reps_calculo=5] [partes=ARBC] [iteracoes=4096] [variante=0]
 */
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS /* clCreateCommandQueue e' exigida pelo enunciado, mas depreciada desde o OpenCL 1.2 */
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CL(err, msg) \
    if ((err) != CL_SUCCESS) { fprintf(stderr, "ERRO OpenCL: %s (%d)\n", msg, (int)(err)); exit(EXIT_FAILURE); }

#define PASSO(...) do { fprintf(stderr, "[passo] " __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)

static const char *SRC_REFINA =
    "#ifdef cl_khr_fp64\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#endif\n"
    "__kernel void refina(__global const double *a, __global const double *b, __global double *inv, __global double *q) {\n"
    "    size_t i = get_global_id(0);\n"
    "    double bb = b[i], aa = a[i];\n"
    "    double x = 1.0 / bb;                    /* aproximacao (precisao de float) */\n"
    "    x = fma(x, fma(-bb, x, 1.0), x);        /* Newton: erro ao quadrado */\n"
    "    x = fma(x, fma(-bb, x, 1.0), x);\n"
    "    double t = aa * x;\n"
    "    double r = fma(-bb, t, aa);             /* resto */\n"
    "    inv[i] = x;\n"
    "    q[i] = fma(r, x, t);                    /* quociente corrigido */\n"
    "}\n";

static const char *SRC_OPS =
    "#ifdef cl_khr_fp64\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#endif\n"
    "__kernel void ops(__global const double *a, __global const double *b, __global double *s,\n"
    "                  __global double *p, __global double *q, __global double *r, __global double *f) {\n"
    "    size_t i = get_global_id(0);\n"
    "    s[i] = a[i] + b[i];\n"
    "    p[i] = a[i] * b[i];\n"
    "    q[i] = a[i] / b[i];\n"
    "    r[i] = sqrt(a[i]);\n"
    "    f[i] = fma(a[i], b[i], s[i]);\n"
    "}\n"
    "__kernel void soma_d(__global const double *a, __global const double *b, __global double *c) {\n"
    "    size_t i = get_global_id(0);\n"
    "    c[i] = a[i] + b[i];\n"
    "}\n";

/*
 * Gera o fonte do kernel de multiplicacao-soma. Variantes (bits de "var"), para localizar o que
 * derruba o compilador:  1 = tipo por typedef (sem -D);  2 = uma unica cadeia (em vez de 8);
 *                        4 = sem o laco (um unico fma);  8 = valor inicial constante (sem i & 7).
 */
static char *fonte_fma(int dbl, int var)
{
    int usa_typedef = var & 1, uma_cadeia = var & 2, sem_laco = var & 4, inicio_const = var & 8;
    char *s = malloc(8192);
    s[0] = 0;
    if (dbl)
    {
        if (usa_typedef) strcat(s, "#ifdef cl_khr_fp64\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#endif\n");
        else strcat(s, "#ifdef USE_FP64\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#endif\n");
    }
    if (usa_typedef) strcat(s, dbl ? "typedef double T;\n" : "typedef float T;\n");
    strcat(s, "__kernel void fma_loop(__global T *out, T x0, T a, T b, int iters) {\n    size_t i = get_global_id(0);\n");
    strcat(s, inicio_const ? "    T v = x0;\n" : "    T v = x0 + (T)((int)(i & 7));\n");
    if (uma_cadeia)
    {
        strcat(s, "    T r0 = v;\n");
        strcat(s, sem_laco ? "    r0 = fma(r0, a, b);\n" : "    for (int k = 0; k < iters; k++) { r0 = fma(r0, a, b); }\n");
        strcat(s, "    out[i] = r0 * 8;\n");
    }
    else
    {
        strcat(s, "    T r0 = v, r1 = v + 1, r2 = v + 2, r3 = v + 3, r4 = v + 4, r5 = v + 5, r6 = v + 6, r7 = v + 7;\n");
        const char *corpo = "r0 = fma(r0, a, b); r1 = fma(r1, a, b); r2 = fma(r2, a, b); r3 = fma(r3, a, b);\n"
                            "        r4 = fma(r4, a, b); r5 = fma(r5, a, b); r6 = fma(r6, a, b); r7 = fma(r7, a, b);\n";
        if (sem_laco) { strcat(s, "    "); strcat(s, corpo); }
        else { strcat(s, "    for (int k = 0; k < iters; k++) {\n        "); strcat(s, corpo); strcat(s, "    }\n"); }
        strcat(s, "    out[i] = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;\n");
    }
    strcat(s, "}\n");
    return s;
}

static cl_program constroi(cl_context ctx, cl_device_id dev, const char *src, const char *opcoes)
{
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "clCreateProgramWithSource");
    err = clBuildProgram(p, 1, &dev, opcoes, NULL, NULL);
    if (err != CL_SUCCESS)
    {
        size_t n = 0;
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
        char *log = malloc(n + 1);
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, log, NULL);
        log[n] = 0;
        fprintf(stderr, "Log de compilacao (%s):\n%s\n", opcoes, log);
    }
    CHECK_CL(err, "clBuildProgram");
    return p;
}

/* lanca o kernel e devolve T_kernel em ns (evento); -1 se o lancamento falhar */
static double lanca(cl_command_queue fila, cl_kernel k, size_t global, size_t local, cl_int *erro)
{
    cl_event ev;
    cl_int err = clEnqueueNDRangeKernel(fila, k, 1, NULL, &global, &local, 0, NULL, &ev);
    if (erro) *erro = err;
    if (err != CL_SUCCESS) return -1.0;
    err = clFinish(fila);
    CHECK_CL(err, "clFinish");
    cl_ulong t0, t1;
    err = clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, NULL); CHECK_CL(err, "profiling START");
    err = clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, NULL);   CHECK_CL(err, "profiling END");
    clReleaseEvent(ev);
    return (double)(t1 - t0);
}

static double ulps(double g, double r)
{
    if (g == r) return 0.0;
    double u = nextafter(fabs(r), INFINITY) - fabs(r);
    return fabs(g - r) / u;
}

static void estatistica(const double *v, int n, double *m, double *dp)
{
    double s = 0, s2 = 0;
    for (int i = 0; i < n; i++) { s += v[i]; s2 += v[i] * v[i]; }
    *m = s / n;
    *dp = sqrt(fmax(0.0, s2 / n - (*m) * (*m)));
}

int main(int argc, char **argv)
{
    int reps = argc > 1 ? atoi(argv[1]) : 200;
    double pico_bw = argc > 2 ? atof(argv[2]) : 96.0;
    cl_device_type tipo = (argc > 3 && !strcmp(argv[3], "cpu")) ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
    int rc = argc > 4 ? atoi(argv[4]) : 5;
    const char *partes = argc > 5 ? argv[5] : "ARBC";
    int iters = argc > 6 ? atoi(argv[6]) : 4096;
    int var = argc > 7 ? atoi(argv[7]) : 0;
    cl_int err;

    setvbuf(stdout, NULL, _IOLBF, 0); /* linha a linha: se uma parte travar, as anteriores ja foram impressas */

    cl_uint np = 0;
    err = clGetPlatformIDs(0, NULL, &np);                                                    CHECK_CL(err, "clGetPlatformIDs (contagem)");
    cl_platform_id *pl = malloc(np * sizeof *pl);
    err = clGetPlatformIDs(np, pl, NULL);                                                    CHECK_CL(err, "clGetPlatformIDs");
    cl_device_id dev = NULL;
    for (cl_uint i = 0; i < np && !dev; i++)
    {
        cl_device_id d = NULL;
        cl_uint nd = 0;
        if (clGetDeviceIDs(pl[i], tipo, 1, &d, &nd) == CL_SUCCESS && nd > 0) dev = d;
    }
    if (!dev) { fprintf(stderr, "ERRO: nenhum dispositivo do tipo pedido (verifique RUSTICL_ENABLE=radeonsi)\n"); return EXIT_FAILURE; }

    char nome[256];
    cl_uint cu, mhz;
    size_t tam_ext = 0;
    err = clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof nome, nome, NULL);                     CHECK_CL(err, "CL_DEVICE_NAME");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);           CHECK_CL(err, "MAX_COMPUTE_UNITS");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof mhz, &mhz, NULL);       CHECK_CL(err, "MAX_CLOCK_FREQUENCY");
    err = clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, NULL, &tam_ext);                     CHECK_CL(err, "EXTENSIONS (tamanho)");
    char *ext = malloc(tam_ext + 1);
    err = clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, tam_ext, ext, NULL);                    CHECK_CL(err, "EXTENSIONS");
    int tem_fp64 = strstr(ext, "cl_khr_fp64") != NULL;
    double pico32 = cu * 128.0 * mhz / 1000.0, pico64 = pico32 / 16.0; /* GFLOPS: CU x 64 x 2 x clock; FP64 = 1/16 */
    printf("Dispositivo: %s\nUnidades: %u | clock max: %u MHz | cl_khr_fp64: %s\n", nome, cu, mhz, tem_fp64 ? "SIM" : "NAO");
    printf("Picos teoricos: FP32 = %.1f GFLOPS | FP64 (1:16) = %.1f GFLOPS | banda = %.1f GB/s\n\n", pico32, pico64, pico_bw);
    if (!tem_fp64)
    {
        fprintf(stderr, "ERRO: sem cl_khr_fp64. Execute com RUSTICL_FEATURES=fp64.\n");
        return 2;
    }

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);                       CHECK_CL(err, "clCreateContext");
    cl_command_queue fila = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err); CHECK_CL(err, "clCreateCommandQueue");
    cl_int e;
    int ok = 1;
    int pA = strchr(partes, 'A') != NULL, pR = strchr(partes, 'R') != NULL, pB = strchr(partes, 'B') != NULL, pV = strchr(partes, 'V') != NULL, pD = strchr(partes, 'D') != NULL, pC = strchr(partes, 'C') != NULL || pD; /* D = so o double da parte C */

    /* dados comuns a A e R: 2^20 elementos positivos */
    const size_t NA = (size_t)1 << 20, bA = NA * sizeof(double);
    double *a = malloc(bA), *b = malloc(bA);
    for (size_t i2 = 0; i2 < NA; i2++) { a[i2] = 1.0 + (double)(i2 % 1000) * 1e-3 + 1e-9 * (double)i2; b[i2] = 2.0 + (double)(i2 % 777) * 3e-3 + 7e-10 * (double)i2; }

    /* ---------------- (A) exatidao dos operadores nativos ---------------- */
    cl_program pops = NULL;
    if (pA || pB) { PASSO("compilando o programa de operadores"); pops = constroi(ctx, dev, SRC_OPS, ""); }
    if (pA)
    {
        cl_kernel kops = clCreateKernel(pops, "ops", &err);                                  CHECK_CL(err, "clCreateKernel ops");
        double *res[5];
        for (int j = 0; j < 5; j++) res[j] = malloc(bA);
        cl_mem da = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bA, NULL, &err);                   CHECK_CL(err, "clCreateBuffer a");
        cl_mem db = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bA, NULL, &err);                   CHECK_CL(err, "clCreateBuffer b");
        cl_mem dsai[5];
        for (int j = 0; j < 5; j++) { dsai[j] = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bA, NULL, &err); CHECK_CL(err, "clCreateBuffer saida"); }
        err = clEnqueueWriteBuffer(fila, da, CL_TRUE, 0, bA, a, 0, NULL, NULL);              CHECK_CL(err, "clEnqueueWriteBuffer a");
        err = clEnqueueWriteBuffer(fila, db, CL_TRUE, 0, bA, b, 0, NULL, NULL);              CHECK_CL(err, "clEnqueueWriteBuffer b");
        err = clSetKernelArg(kops, 0, sizeof da, &da);                                       CHECK_CL(err, "arg 0");
        err = clSetKernelArg(kops, 1, sizeof db, &db);                                       CHECK_CL(err, "arg 1");
        for (int j = 0; j < 5; j++) { err = clSetKernelArg(kops, 2 + j, sizeof dsai[j], &dsai[j]); CHECK_CL(err, "arg saida"); }
        if (lanca(fila, kops, NA, 64, &e) < 0) { CHECK_CL(e, "clEnqueueNDRangeKernel ops"); }
        for (int j = 0; j < 5; j++) { err = clEnqueueReadBuffer(fila, dsai[j], CL_TRUE, 0, bA, res[j], 0, NULL, NULL); CHECK_CL(err, "clEnqueueReadBuffer"); }
        const char *ops[5] = {"a + b", "a * b", "a / b", "sqrt(a)", "fma(a,b,a+b)"};
        printf("(A) Operadores nativos em double, GPU contra CPU (%zu elementos): erro em ulps\n", NA);
        printf("%-14s %14s %18s\n", "operacao", "max (ulps)", "diferentes (de N)");
        for (int j = 0; j < 5; j++)
        {
            double mx = 0;
            size_t dif = 0;
            for (size_t i2 = 0; i2 < NA; i2++)
            {
                double ref = j == 0 ? a[i2] + b[i2] : j == 1 ? a[i2] * b[i2] : j == 2 ? a[i2] / b[i2] : j == 3 ? sqrt(a[i2]) : fma(a[i2], b[i2], a[i2] + b[i2]);
                double u = ulps(res[j][i2], ref);
                if (u > 0) dif++;
                if (u > mx) mx = u;
            }
            printf("%-14s %14.2f %18zu%s\n", ops[j], mx, dif, (j == 2 || j == 3) ? "   (informativo)" : "");
            if ((j == 0 || j == 1 || j == 4) && mx > 1.0) ok = 0; /* +, * e fma devem ser exatos */
        }
        printf("\n");
        for (int j = 0; j < 5; j++) { free(res[j]); clReleaseMemObject(dsai[j]); }
        clReleaseMemObject(da); clReleaseMemObject(db); clReleaseKernel(kops);
    }

    /* ---------------- (R) divisao refinada, sem o operador / ---------------- */
    if (pR)
    {
        PASSO("R: compilando o kernel refina");
        cl_program pr = constroi(ctx, dev, SRC_REFINA, "");
        cl_kernel kr = clCreateKernel(pr, "refina", &err);                                   CHECK_CL(err, "clCreateKernel refina");
        double *a2 = malloc(bA), *b2 = malloc(bA), *ri = malloc(bA), *rq = malloc(bA);
        cl_mem dai = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bA, NULL, &err);                  CHECK_CL(err, "clCreateBuffer a");
        cl_mem dbi = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bA, NULL, &err);                  CHECK_CL(err, "clCreateBuffer b");
        cl_mem dinv = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bA, NULL, &err);                CHECK_CL(err, "clCreateBuffer inv");
        cl_mem dq = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bA, NULL, &err);                  CHECK_CL(err, "clCreateBuffer q");
        err = clSetKernelArg(kr, 0, sizeof dai, &dai);                                       CHECK_CL(err, "arg 0");
        err = clSetKernelArg(kr, 1, sizeof dbi, &dbi);                                       CHECK_CL(err, "arg 1");
        err = clSetKernelArg(kr, 2, sizeof dinv, &dinv);                                     CHECK_CL(err, "arg 2");
        err = clSetKernelArg(kr, 3, sizeof dq, &dq);                                         CHECK_CL(err, "arg 3");
        printf("(R) Divisao refinada (inverso por Newton com fma, sem o operador /): erro em ulps contra a CPU\n");
        printf("%-30s %12s %12s %18s\n", "conjunto de dados", "inverso max", "a/b max", "a/b diferentes (N)");
        const char *nomes[2] = {"valores entre 1 e 5", "faixa ampla (2^-60 a 2^60)"};
        int refinou = 1;
        for (int c = 0; c < 2; c++)
        {
            for (size_t i2 = 0; i2 < NA; i2++)
            {
                if (c == 0) { a2[i2] = a[i2]; b2[i2] = b[i2]; }
                else
                {
                    a2[i2] = (1.0 + (double)(i2 % 1000) * 1e-3) * ldexp(1.0, (int)(i2 % 53) - 26);
                    b2[i2] = (1.0 + (double)(i2 % 777) * 3e-3) * ldexp(1.0, (int)(i2 % 61) - 30);
                }
            }
            err = clEnqueueWriteBuffer(fila, dai, CL_TRUE, 0, bA, a2, 0, NULL, NULL);        CHECK_CL(err, "clEnqueueWriteBuffer a");
            err = clEnqueueWriteBuffer(fila, dbi, CL_TRUE, 0, bA, b2, 0, NULL, NULL);        CHECK_CL(err, "clEnqueueWriteBuffer b");
            if (lanca(fila, kr, NA, 64, &e) < 0) { CHECK_CL(e, "clEnqueueNDRangeKernel refina"); }
            err = clEnqueueReadBuffer(fila, dinv, CL_TRUE, 0, bA, ri, 0, NULL, NULL);        CHECK_CL(err, "clEnqueueReadBuffer inv");
            err = clEnqueueReadBuffer(fila, dq, CL_TRUE, 0, bA, rq, 0, NULL, NULL);          CHECK_CL(err, "clEnqueueReadBuffer q");
            double mi = 0, mq = 0;
            size_t dq_dif = 0;
            for (size_t i2 = 0; i2 < NA; i2++)
            {
                double ui = ulps(ri[i2], 1.0 / b2[i2]), uq = ulps(rq[i2], a2[i2] / b2[i2]);
                if (ui > mi) mi = ui;
                if (uq > mq) mq = uq;
                if (uq > 0) dq_dif++;
            }
            printf("%-30s %12.2f %12.2f %18zu\n", nomes[c], mi, mq, dq_dif);
            if (mi > 2.0 || mq > 2.0) refinou = 0;
        }
        printf("DIVISAO REFINADA: %s\n\n", refinou ? "OK (ate 2 ulps; utilizavel no lugar do operador /)" : "FALHA (mais de 2 ulps)");
        if (!refinou) ok = 0;
        free(a2); free(b2); free(ri); free(rq);
    }

    /* ---------------- (B) banda em double ---------------- */
    if (pB)
    {
        PASSO("B: preparando a soma de vetores em double");
        const size_t NB = (size_t)1 << 23, bB = NB * sizeof(double);
        cl_kernel ksoma = clCreateKernel(pops, "soma_d", &err);                              CHECK_CL(err, "clCreateKernel soma_d");
        double *x = malloc(bB), *y = malloc(bB), *z = malloc(bB);
        for (size_t i2 = 0; i2 < NB; i2++) { x[i2] = (double)(i2 % 1000) * 0.001; y[i2] = (double)(i2 % 777) * 0.002; }
        cl_mem dx = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bB, NULL, &err);                   CHECK_CL(err, "clCreateBuffer x");
        cl_mem dy = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bB, NULL, &err);                   CHECK_CL(err, "clCreateBuffer y");
        cl_mem dz = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bB, NULL, &err);                  CHECK_CL(err, "clCreateBuffer z");
        err = clEnqueueWriteBuffer(fila, dx, CL_TRUE, 0, bB, x, 0, NULL, NULL);              CHECK_CL(err, "clEnqueueWriteBuffer x");
        err = clEnqueueWriteBuffer(fila, dy, CL_TRUE, 0, bB, y, 0, NULL, NULL);              CHECK_CL(err, "clEnqueueWriteBuffer y");
        err = clSetKernelArg(ksoma, 0, sizeof dx, &dx);                                      CHECK_CL(err, "arg 0");
        err = clSetKernelArg(ksoma, 1, sizeof dy, &dy);                                      CHECK_CL(err, "arg 1");
        err = clSetKernelArg(ksoma, 2, sizeof dz, &dz);                                      CHECK_CL(err, "arg 2");
        printf("(B) Banda da soma de vetores em double (%d repeticoes por local size; pico %.1f GB/s)\n", reps, pico_bw);
        printf("%-6s %18s %14s %12s %10s\n", "local", "T_kernel medio(ns)", "desvio(ns)", "BW (GB/s)", "% do pico");
        const size_t locais[] = {32, 64, 128, 256, 512};
        for (int j = 0; j < 5; j++)
        {
            double *t = malloc((reps > 0 ? reps : 1) * sizeof(double));
            int falhou = 0;
            for (int r = -1; r < reps; r++)
            {
                double v = lanca(fila, ksoma, NB, locais[j], &e);
                if (v < 0) { printf("%-6zu  falhou: erro %d\n", locais[j], (int)e); falhou = 1; break; }
                if (r >= 0) t[r] = v;
            }
            if (!falhou && reps > 0)
            {
                double m, dp;
                estatistica(t, reps, &m, &dp);
                double bw = 3.0 * bB / m;
                printf("%-6zu %18.0f %14.0f %12.2f %9.1f%%\n", locais[j], m, dp, bw, 100.0 * bw / pico_bw);
            }
            free(t);
        }
        err = clEnqueueReadBuffer(fila, dz, CL_TRUE, 0, bB, z, 0, NULL, NULL);               CHECK_CL(err, "clEnqueueReadBuffer z");
        double maxdif = 0;
        for (size_t i2 = 0; i2 < NB; i2++) maxdif = fmax(maxdif, fabs(z[i2] - (x[i2] + y[i2])));
        printf("VALIDACAO da soma: max|diff| = %.3e -> %s\n\n", maxdif, maxdif == 0.0 ? "OK" : "FALHA");
        free(x); free(y); free(z);
    }

    /* ---------------- (C) taxa de multiplicacao-soma (GFLOPS) ---------------- */
    if (pC)
    {
        const size_t NG = (size_t)1 << 18;
        const double flops = (double)NG * ((var & 2) ? 1.0 : 8.0) * ((var & 4) ? 1.0 : (double)iters) * 2.0;
        printf("(C) Multiplicacao-soma (FMA), %s, %s, variante %d, %d repeticoes\n", (var & 2) ? "1 cadeia" : "8 cadeias independentes",
               (var & 4) ? "sem laco" : "com laco", var, rc);
        printf("%-8s %16s %14s %12s %18s\n", "tipo", "T_kernel medio(ms)", "desvio(ms)", "GFLOPS", "% do pico teorico");
        for (int w = pD ? 1 : 0; w < 2; w++)
        {
            const char *tn = w == 0 ? "float" : "double";
            const char *opc = (var & 1) ? "" : (w == 0 ? "-DT=float" : "-DT=double -DUSE_FP64");
            char *fonte = fonte_fma(w, var);
            size_t tam = w == 0 ? sizeof(float) : sizeof(double);
            PASSO("C[%s]: compilando o kernel", tn);
            cl_program pf = constroi(ctx, dev, fonte, opc);
            free(fonte);
            PASSO("C[%s]: kernel compilado", tn);
            PASSO("C[%s]: criando kernel e buffer", tn);
            cl_kernel kf = clCreateKernel(pf, "fma_loop", &err);                             CHECK_CL(err, "clCreateKernel fma_loop");
            cl_mem dout = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, NG * tam, NULL, &err);      CHECK_CL(err, "clCreateBuffer out");
            cl_int it = iters;
            float xf = 0.0f, af = 0.5f, bf = 0.25f;
            double xd = 0.0, ad = 0.5, bd = 0.25;
            PASSO("C[%s]: argumentos", tn);
            err = clSetKernelArg(kf, 0, sizeof dout, &dout);                                 CHECK_CL(err, "arg 0");
            err = clSetKernelArg(kf, 1, tam, w == 0 ? (void *)&xf : (void *)&xd);            CHECK_CL(err, "arg 1");
            err = clSetKernelArg(kf, 2, tam, w == 0 ? (void *)&af : (void *)&ad);            CHECK_CL(err, "arg 2");
            err = clSetKernelArg(kf, 3, tam, w == 0 ? (void *)&bf : (void *)&bd);            CHECK_CL(err, "arg 3");
            err = clSetKernelArg(kf, 4, sizeof it, &it);                                     CHECK_CL(err, "arg 4");
            double *t = malloc((rc > 0 ? rc : 1) * sizeof(double));
            for (int r = -1; r < rc; r++)
            {
                PASSO("C[%s]: lancamento %d (-1 = aquecimento)", tn, r);
                double v = lanca(fila, kf, NG, 64, &e);
                CHECK_CL(e, "clEnqueueNDRangeKernel fma_loop");
                if (r >= 0) t[r] = v;
            }
            double m, dp;
            estatistica(t, rc, &m, &dp);
            double gf = flops / m; /* flops/ns = GFLOPS */
            double pico = w == 0 ? pico32 : pico64;
            printf("%-8s %16.3f %14.3f %12.1f %17.1f%%\n", tn, m / 1e6, dp / 1e6, gf, 100.0 * gf / pico);
            /* sanidade: o ponto fixo de x = 0.5*x + 0.25 e' 0.5; 8 cadeias somam 4.0 */
            double um;
            PASSO("C[%s]: lendo o resultado", tn);
            if (w == 0) { float v1; err = clEnqueueReadBuffer(fila, dout, CL_TRUE, 0, sizeof v1, &v1, 0, NULL, NULL); um = v1; }
            else { double v1; err = clEnqueueReadBuffer(fila, dout, CL_TRUE, 0, sizeof v1, &v1, 0, NULL, NULL); um = v1; }
            CHECK_CL(err, "clEnqueueReadBuffer out");
            if (iters >= 64 && !(var & 4) && fabs(um - 4.0) > 1e-3) printf("   ATENCAO: resultado inesperado %.6f (esperado 4.0): o kernel pode nao ter executado corretamente\n", um);
            free(t);
            clReleaseMemObject(dout); clReleaseKernel(kf); clReleaseProgram(pf);
        }
        printf("\nRazao FP32/FP64 = (GFLOPS float) / (GFLOPS double); 16 indica FP64 em hardware (1:16).\n");
    }


    /* ---------------- (V) divergencia de desvio dentro da wavefront ---------------- */
    if (pV)
    {
        static const char *SRC_DIV =
            "#ifdef cl_khr_fp64\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#endif\n"
            "__kernel void diverge(__global double *out, double a, double b, int iters, int modo) {\n"
            "  size_t i = get_global_id(0);\n"
            "  double r0 = (double)(i & 7), r1 = r0 + 1.0, r2 = r0 + 2.0, r3 = r0 + 3.0;\n"
            "  int c = (modo == 0) ? 0 : (modo == 1) ? (int)(i & 1) : (int)((i >> 6) & 1);\n"
            "  if (c) { for (int k = 0; k < iters; k++) { r0 = fma(r0, a, b); r1 = fma(r1, a, b); r2 = fma(r2, a, b); r3 = fma(r3, a, b); } }\n"
            "  else   { for (int k = 0; k < iters; k++) { r0 = fma(r0, b, a); r1 = fma(r1, b, a); r2 = fma(r2, b, a); r3 = fma(r3, b, a); } }\n"
            "  out[i] = r0 + r1 + r2 + r3;\n}\n";
        const size_t NG = (size_t)1 << 18;
        PASSO("V: compilando o kernel diverge");
        cl_program pdv = constroi(ctx, dev, SRC_DIV, "");
        cl_kernel kd = clCreateKernel(pdv, "diverge", &err);                                 CHECK_CL(err, "clCreateKernel diverge");
        cl_mem dout = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, NG * sizeof(double), NULL, &err); CHECK_CL(err, "clCreateBuffer out");
        double ad = 0.5, bd = 0.25;
        cl_int it = iters;
        printf("(V) Divergencia: os dois caminhos fazem o MESMO trabalho (4 cadeias FMA x %d iteracoes); muda so quem escolhe o caminho (%d repeticoes)\n", iters, rc);
        printf("%-44s %16s %14s %10s\n", "modo", "T_kernel medio(ms)", "desvio(ms)", "razao");
        const char *nomes[3] = {"0 sem desvio (todos no mesmo caminho)", "1 divergente (par/impar na mesma wavefront)", "2 uniforme por wavefront (blocos de 64)"};
        double base = 0;
        for (int modo = 0; modo < 3; modo++)
        {
            cl_int m = modo;
            err = clSetKernelArg(kd, 0, sizeof dout, &dout);                                 CHECK_CL(err, "arg 0");
            err = clSetKernelArg(kd, 1, sizeof ad, &ad);                                     CHECK_CL(err, "arg 1");
            err = clSetKernelArg(kd, 2, sizeof bd, &bd);                                     CHECK_CL(err, "arg 2");
            err = clSetKernelArg(kd, 3, sizeof it, &it);                                     CHECK_CL(err, "arg 3");
            err = clSetKernelArg(kd, 4, sizeof m, &m);                                       CHECK_CL(err, "arg 4");
            double *t = malloc((rc > 0 ? rc : 1) * sizeof(double));
            for (int r = -1; r < rc; r++)
            {
                PASSO("V[%d]: lancamento %d (-1 = aquecimento)", modo, r);
                double v = lanca(fila, kd, NG, 64, &e);
                CHECK_CL(e, "clEnqueueNDRangeKernel diverge");
                if (r >= 0) t[r] = v;
            }
            double mm, dp;
            estatistica(t, rc, &mm, &dp);
            if (modo == 0) base = mm;
            printf("%-44s %16.3f %14.3f %10.2f\n", nomes[modo], mm / 1e6, dp / 1e6, mm / base);
            free(t);
        }
        printf("razao = T(modo) / T(modo 0). Esperado: ~2 no modo 1 (os dois caminhos executam em sequencia) e ~1 no modo 2.\n\n");
        clReleaseMemObject(dout); clReleaseKernel(kd); clReleaseProgram(pdv);
    }

    free(a); free(b); free(ext); free(pl);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
