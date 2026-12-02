/*
 * ============================================================================
 * Inversao de matriz por Gauss-Jordan com pivotamento parcial, em OpenCL
 * (host em C; kernels em kernel.cl). Mesmo algoritmo de programa_serial.c.
 * ============================================================================
 *
 * A matriz aumentada [A | I] (N x 2N, double, row-major) fica na memoria da GPU.
 * O laco k = 0..N-1 e' do host; cada iteracao enfileira 4 kernels (K1 pivo,
 * K2 troca e normaliza, K3 copia a coluna k em f, K4 elimina), sem sincronizar.
 *
 * Compilacao (as bibliotecas vao DEPOIS do fonte, senao o link falha):
 *   gcc -O2 -g -o programa_opencl programa_opencl.c -lOpenCL -lm
 *
 * Uso:
 *   ./programa_opencl <N> <matriz.bin> [opcoes]
 *     --local L      tamanho do work-group: 32, 64, 128, 256 ou 512   (padrao 256)
 *     --coal 0|1     K4 com dimensao 0 = colunas (1) ou = linhas (0)  (padrao 1)
 *     --loc  0|1|2   __local: 0 nenhum, 1 no K1 e no K4, 2 so no K1   (padrao 0)
 *     --cst  0|1     vetor f em __constant no K4                      (padrao 0)
 *     --corte 0|1    K2 e K4 so nas colunas k..2N-1                   (padrao 0)
 *     --inversa F    grava a inversa (N*N doubles)
 *     --comparar F   compara com a inversa do serial (tolerancia 1e-6)
 *     --verify       calcula ||A*Ainv - I||_F no host (O(N^3), so N pequeno)
 *     --stats F      grava as medicoes (chave=valor)
 *     --tipo gpu|cpu|all   --plat i   --dev j   --kernel caminho.cl
 * ============================================================================
 */
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define CHECK_CL(err, msg) \
    if ((err) != CL_SUCCESS) { fprintf(stderr, "ERRO OpenCL: %s (%d)\n", msg, (int)(err)); exit(EXIT_FAILURE); }

static double agora(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static size_t arredonda(size_t x, size_t m) { return (x + m - 1) / m * m; }

static void falha(const char *msg)
{
    fprintf(stderr, "Erro: %s\n", msg);
    exit(EXIT_FAILURE);
}

/* ------------------------------------------------------------------ E/S */
static double *le_matriz(const char *path, int N)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Erro: nao foi possivel abrir '%s'\n", path); exit(EXIT_FAILURE); }
    size_t n = (size_t)N * N;
    double *A = (double *)malloc(n * sizeof(double));
    if (!A) falha("memoria insuficiente para A");
    if (fread(A, sizeof(double), n, f) != n) { fprintf(stderr, "Erro: '%s' nao tem %d x %d doubles\n", path, N, N); exit(EXIT_FAILURE); }
    fclose(f);
    return A;
}

static char *le_texto(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Erro: nao foi possivel abrir o kernel '%s'\n", path); exit(EXIT_FAILURE); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = (char *)malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) falha("leitura do kernel");
    s[n] = 0;
    fclose(f);
    return s;
}

static size_t pot2_abaixo(size_t x)
{
    size_t p = 1;
    while (p * 2 <= x) p *= 2;
    return p;
}

/* soma (END - START) em ns de um evento */
static double dur_ns(cl_event ev)
{
    cl_ulong t0, t1;
    cl_int e = clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL);
    CHECK_CL(e, "clGetEventProfilingInfo START");
    e = clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL);
    CHECK_CL(e, "clGetEventProfilingInfo END");
    return (double)(t1 - t0);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Uso: %s <N> <matriz.bin> [--local L] [--coal 0|1] [--loc 0|1|2] [--cst 0|1] [--corte 0|1]\n"
                        "          [--inversa F] [--comparar F] [--verify] [--stats F] [--tipo gpu|cpu|all] [--plat i] [--dev j] [--kernel k.cl]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    const char *mpath = argv[2];
    int L = 256, coal = 1, loc = 0, cst = 0, corte = 0, verify = 0, iplat = -1, idev = 0;
    const char *out_inv = NULL, *cmp_path = NULL, *stats_path = NULL, *kpath = "kernel.cl", *tipo = "gpu";
    for (int a = 3; a < argc; a++) {
        const char *s = argv[a];
        int tem = a + 1 < argc;
        if (!strcmp(s, "--local") && tem) L = atoi(argv[++a]);
        else if (!strcmp(s, "--coal") && tem) coal = atoi(argv[++a]);
        else if (!strcmp(s, "--loc") && tem) loc = atoi(argv[++a]);
        else if (!strcmp(s, "--cst") && tem) cst = atoi(argv[++a]);
        else if (!strcmp(s, "--corte") && tem) corte = atoi(argv[++a]);
        else if (!strcmp(s, "--inversa") && tem) out_inv = argv[++a];
        else if (!strcmp(s, "--comparar") && tem) cmp_path = argv[++a];
        else if (!strcmp(s, "--stats") && tem) stats_path = argv[++a];
        else if (!strcmp(s, "--kernel") && tem) kpath = argv[++a];
        else if (!strcmp(s, "--tipo") && tem) tipo = argv[++a];
        else if (!strcmp(s, "--plat") && tem) iplat = atoi(argv[++a]);
        else if (!strcmp(s, "--dev") && tem) idev = atoi(argv[++a]);
        else if (!strcmp(s, "--verify")) verify = 1;
        else { fprintf(stderr, "Opcao desconhecida: %s\n", s); return 1; }
    }
    if (N <= 0) falha("N deve ser positivo");
    if (loc < 0 || loc > 2) falha("--loc deve ser 0, 1 ou 2");
    if (L != 32 && L != 64 && L != 128 && L != 256 && L != 512) falha("--local deve ser 32, 64, 128, 256 ou 512");
    int W = 2 * N;
    size_t bytesM = (size_t)N * W * sizeof(double);

    double t_prog0 = agora();

    /* ---- matriz aumentada no host (fora do tempo OpenCL; o serial tambem monta fora da eliminacao) ---- */
    double *A = le_matriz(mpath, N);
    double *Mh = (double *)calloc((size_t)N * W, sizeof(double));
    if (!Mh) falha("memoria insuficiente para [A|I]");
    for (int i = 0; i < N; i++) {
        memcpy(Mh + (size_t)i * W, A + (size_t)i * N, (size_t)N * sizeof(double));
        Mh[(size_t)i * W + N + i] = 1.0;
    }
    if (!verify) { free(A); A = NULL; }

    cl_int err;
    /* =============================== SETUP =============================== */
    double t_setup0 = agora();

    cl_uint nplat = 0;
    err = clGetPlatformIDs(0, NULL, &nplat);
    CHECK_CL(err, "clGetPlatformIDs (contagem)");
    if (nplat == 0) falha("nenhuma plataforma OpenCL encontrada");
    cl_platform_id *plats = (cl_platform_id *)malloc(nplat * sizeof(cl_platform_id));
    err = clGetPlatformIDs(nplat, plats, NULL);
    CHECK_CL(err, "clGetPlatformIDs");

    cl_device_type dtype = !strcmp(tipo, "cpu") ? CL_DEVICE_TYPE_CPU : !strcmp(tipo, "all") ? CL_DEVICE_TYPE_ALL : CL_DEVICE_TYPE_GPU;
    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    for (cl_uint p = 0; p < nplat && !dev; p++) {
        if (iplat >= 0 && (int)p != iplat) continue;
        cl_uint nd = 0;
        err = clGetDeviceIDs(plats[p], dtype, 0, NULL, &nd);
        if (err == CL_DEVICE_NOT_FOUND || nd == 0) continue;
        CHECK_CL(err, "clGetDeviceIDs (contagem)");
        cl_device_id *ds = (cl_device_id *)malloc(nd * sizeof(cl_device_id));
        err = clGetDeviceIDs(plats[p], dtype, nd, ds, NULL);
        CHECK_CL(err, "clGetDeviceIDs");
        if ((cl_uint)idev < nd) { plat = plats[p]; dev = ds[idev]; }
        free(ds);
    }
    if (!dev) falha("nenhum dispositivo do tipo pedido (use --tipo, --plat, --dev)");

    char nome[256] = "", vend[256] = "", ver[256] = "", pnome[256] = "";
    char *ext = (char *)calloc(1, 32768);
    cl_uint cus = 0, mhz = 0;
    size_t maxwg = 0, maxwi[3] = {0, 0, 0};
    cl_ulong lmem = 0, gmem = 0, maxalloc = 0, cmem = 0;
    err = clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pnome), pnome, NULL);                       CHECK_CL(err, "clGetPlatformInfo NAME");
    err = clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(nome), nome, NULL);                              CHECK_CL(err, "clGetDeviceInfo NAME");
    err = clGetDeviceInfo(dev, CL_DEVICE_VENDOR, sizeof(vend), vend, NULL);                            CHECK_CL(err, "clGetDeviceInfo VENDOR");
    err = clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(ver), ver, NULL);                             CHECK_CL(err, "clGetDeviceInfo VERSION");
    err = clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 32768, ext, NULL);                                CHECK_CL(err, "clGetDeviceInfo EXTENSIONS");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);                  CHECK_CL(err, "clGetDeviceInfo MAX_COMPUTE_UNITS");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);                CHECK_CL(err, "clGetDeviceInfo MAX_CLOCK_FREQUENCY");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(maxwg), &maxwg, NULL);            CHECK_CL(err, "clGetDeviceInfo MAX_WORK_GROUP_SIZE");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(maxwi), maxwi, NULL);             CHECK_CL(err, "clGetDeviceInfo MAX_WORK_ITEM_SIZES");
    err = clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);                   CHECK_CL(err, "clGetDeviceInfo LOCAL_MEM_SIZE");
    err = clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);                  CHECK_CL(err, "clGetDeviceInfo GLOBAL_MEM_SIZE");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(maxalloc), &maxalloc, NULL);       CHECK_CL(err, "clGetDeviceInfo MAX_MEM_ALLOC_SIZE");
    err = clGetDeviceInfo(dev, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof(cmem), &cmem, NULL);         CHECK_CL(err, "clGetDeviceInfo MAX_CONSTANT_BUFFER_SIZE");

    printf("=== Dispositivo OpenCL ===\n");
    printf("Plataforma              : %s\nDispositivo             : %s (%s)\nVersao                  : %s\n", pnome, nome, vend, ver);
    printf("Unidades de computacao  : %u\nClock maximo            : %u MHz\n", cus, mhz);
    printf("Work-group maximo       : %zu\nWork-item sizes maximos : %zu x %zu x %zu\n", maxwg, maxwi[0], maxwi[1], maxwi[2]);
    printf("Memoria local           : %llu KiB\nMemoria global          : %.2f GiB\n", (unsigned long long)(lmem / 1024), (double)gmem / (1024.0 * 1024 * 1024));
    printf("Maior buffer            : %.1f MiB\nMemoria constante maxima: %llu KiB\n", (double)maxalloc / (1024.0 * 1024), (unsigned long long)(cmem / 1024));
    if (!strstr(ext, "cl_khr_fp64")) falha("o dispositivo nao tem cl_khr_fp64 (precisao dupla). Na Mesa/rusticl use RUSTICL_FEATURES=fp64");
    free(ext);

    if ((cl_ulong)bytesM > maxalloc) {
        fprintf(stderr, "Erro: [A|I] ocupa %.1f MiB e o maior buffer do dispositivo e' %.1f MiB (use N menor)\n",
                (double)bytesM / (1024.0 * 1024), (double)maxalloc / (1024.0 * 1024));
        return EXIT_FAILURE;
    }
    if ((size_t)L > maxwg) falha("--local maior que CL_DEVICE_MAX_WORK_GROUP_SIZE");
    if (cst && (cl_ulong)N * sizeof(double) > cmem) falha("f nao cabe em __constant neste dispositivo (--cst 0)");

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "clCreateContext");
    cl_command_queue q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    CHECK_CL(err, "clCreateCommandQueue");

    char *fonte = le_texto(kpath);
    const char *fontes[1] = {fonte};
    cl_program prog = clCreateProgramWithSource(ctx, 1, fontes, NULL, &err);
    CHECK_CL(err, "clCreateProgramWithSource");
    size_t k1wg = pot2_abaixo(maxwg < 256 ? maxwg : 256);
    char opts[256];
    snprintf(opts, sizeof(opts), "-DCOAL=%d -DUSE_LOCAL=%d -DUSE_CONST=%d -DK1_WG=%zu -DLOCAL_MAX=512", coal, loc, cst, k1wg);
    err = clBuildProgram(prog, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t n = 0;
        cl_int e2 = clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
        CHECK_CL(e2, "clGetProgramBuildInfo (tamanho do log)");
        char *log = (char *)calloc(1, n + 1);
        e2 = clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, n, log, NULL);
        CHECK_CL(e2, "clGetProgramBuildInfo (log)");
        fprintf(stderr, "--- log de compilacao do kernel ---\n%s\n", log);
        CHECK_CL(err, "clBuildProgram");
    }
    cl_kernel k1 = clCreateKernel(prog, "k1_pivo", &err);        CHECK_CL(err, "clCreateKernel k1_pivo");
    cl_kernel k2 = clCreateKernel(prog, "k2_troca_norm", &err);  CHECK_CL(err, "clCreateKernel k2_troca_norm");
    cl_kernel k3 = clCreateKernel(prog, "k3_copia_f", &err);     CHECK_CL(err, "clCreateKernel k3_copia_f");
    cl_kernel k4 = clCreateKernel(prog, "k4_elimina", &err);     CHECK_CL(err, "clCreateKernel k4_elimina");

    /* recursos de cada kernel (para a analise de ocupacao) */
    cl_kernel ks[4] = {k1, k2, k3, k4};
    const char *kn[4] = {"K1", "K2", "K3", "K4"};
    size_t kwg[4], kpref[4];
    cl_ulong klocal[4], kpriv[4];
    printf("\n=== Recursos dos kernels (clGetKernelWorkGroupInfo) ===\n");
    for (int i = 0; i < 4; i++) {
        err = clGetKernelWorkGroupInfo(ks[i], dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size_t), &kwg[i], NULL);                       CHECK_CL(err, "clGetKernelWorkGroupInfo WORK_GROUP_SIZE");
        err = clGetKernelWorkGroupInfo(ks[i], dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), &kpref[i], NULL);  CHECK_CL(err, "clGetKernelWorkGroupInfo PREFERRED_MULTIPLE");
        err = clGetKernelWorkGroupInfo(ks[i], dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(cl_ulong), &klocal[i], NULL);                   CHECK_CL(err, "clGetKernelWorkGroupInfo LOCAL_MEM_SIZE");
        err = clGetKernelWorkGroupInfo(ks[i], dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(cl_ulong), &kpriv[i], NULL);                  CHECK_CL(err, "clGetKernelWorkGroupInfo PRIVATE_MEM_SIZE");
        printf("%s: work-group max %zu, multiplo preferido %zu, memoria local %llu B, memoria privada %llu B\n",
               kn[i], kwg[i], kpref[i], (unsigned long long)klocal[i], (unsigned long long)kpriv[i]);
    }
    size_t Lx = (size_t)L < 64 ? (size_t)L : 64, Ly = (size_t)L / Lx;
    if (Lx * Ly > kwg[3]) falha("o K4 nao aceita esse tamanho de work-group neste dispositivo (registradores); use --local menor");
    if ((size_t)L > kwg[1] || (size_t)L > kwg[2]) falha("K2/K3 nao aceitam esse tamanho de work-group");
    size_t k1_local = loc ? k1wg : 1;
    if (k1_local > kwg[0]) falha("o K1 nao aceita o work-group pedido");

    cl_mem dM = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytesM, NULL, &err);                 CHECK_CL(err, "clCreateBuffer M");
    cl_mem dpi = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int), NULL, &err);           CHECK_CL(err, "clCreateBuffer pv_i");
    cl_mem dpv = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(double), NULL, &err);        CHECK_CL(err, "clCreateBuffer pv_v");
    cl_mem df = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)N * sizeof(double), NULL, &err); CHECK_CL(err, "clCreateBuffer f");

    /* argumentos fixos */
    err = clSetKernelArg(k1, 0, sizeof(cl_mem), &dM);   CHECK_CL(err, "clSetKernelArg k1 M");
    err = clSetKernelArg(k1, 1, sizeof(cl_mem), &dpi);  CHECK_CL(err, "clSetKernelArg k1 pv_i");
    err = clSetKernelArg(k1, 2, sizeof(cl_mem), &dpv);  CHECK_CL(err, "clSetKernelArg k1 pv_v");
    err = clSetKernelArg(k1, 3, sizeof(int), &N);       CHECK_CL(err, "clSetKernelArg k1 N");
    err = clSetKernelArg(k1, 4, sizeof(int), &W);       CHECK_CL(err, "clSetKernelArg k1 W");
    err = clSetKernelArg(k2, 0, sizeof(cl_mem), &dM);   CHECK_CL(err, "clSetKernelArg k2 M");
    err = clSetKernelArg(k2, 1, sizeof(cl_mem), &dpi);  CHECK_CL(err, "clSetKernelArg k2 pv_i");
    err = clSetKernelArg(k2, 2, sizeof(cl_mem), &dpv);  CHECK_CL(err, "clSetKernelArg k2 pv_v");
    err = clSetKernelArg(k2, 3, sizeof(int), &W);       CHECK_CL(err, "clSetKernelArg k2 W");
    err = clSetKernelArg(k3, 0, sizeof(cl_mem), &dM);   CHECK_CL(err, "clSetKernelArg k3 M");
    err = clSetKernelArg(k3, 1, sizeof(cl_mem), &df);   CHECK_CL(err, "clSetKernelArg k3 f");
    err = clSetKernelArg(k3, 2, sizeof(int), &N);       CHECK_CL(err, "clSetKernelArg k3 N");
    err = clSetKernelArg(k3, 3, sizeof(int), &W);       CHECK_CL(err, "clSetKernelArg k3 W");
    err = clSetKernelArg(k4, 0, sizeof(cl_mem), &dM);   CHECK_CL(err, "clSetKernelArg k4 M");
    err = clSetKernelArg(k4, 1, sizeof(cl_mem), &df);   CHECK_CL(err, "clSetKernelArg k4 f");
    err = clSetKernelArg(k4, 2, sizeof(int), &N);       CHECK_CL(err, "clSetKernelArg k4 N");
    err = clSetKernelArg(k4, 3, sizeof(int), &W);       CHECK_CL(err, "clSetKernelArg k4 W");

    double t_setup1 = agora();

    /* ============================ HOST -> DEVICE ============================ */
    cl_event ev_w;
    double t_w0 = agora();
    err = clEnqueueWriteBuffer(q, dM, CL_TRUE, 0, bytesM, Mh, 0, NULL, &ev_w);
    CHECK_CL(err, "clEnqueueWriteBuffer M");
    double t_w1 = agora();
    double t_write_ev = dur_ns(ev_w) / 1e9;

    /* =============================== KERNELS =============================== */
    cl_event *ev = (cl_event *)malloc((size_t)4 * N * sizeof(cl_event));
    if (!ev) falha("memoria para eventos");
    double t_l0 = agora();
    for (int k = 0; k < N; k++) {
        int j0 = corte ? k : 0;
        size_t cols = (size_t)(W - j0);

        err = clSetKernelArg(k1, 5, sizeof(int), &k);  CHECK_CL(err, "clSetKernelArg k1 k");
        err = clSetKernelArg(k2, 4, sizeof(int), &k);  CHECK_CL(err, "clSetKernelArg k2 k");
        err = clSetKernelArg(k2, 5, sizeof(int), &j0); CHECK_CL(err, "clSetKernelArg k2 j0");
        err = clSetKernelArg(k3, 4, sizeof(int), &k);  CHECK_CL(err, "clSetKernelArg k3 k");
        err = clSetKernelArg(k4, 4, sizeof(int), &k);  CHECK_CL(err, "clSetKernelArg k4 k");
        err = clSetKernelArg(k4, 5, sizeof(int), &j0); CHECK_CL(err, "clSetKernelArg k4 j0");

        size_t g1 = k1_local, l1 = k1_local;
        err = clEnqueueNDRangeKernel(q, k1, 1, NULL, &g1, &l1, 0, NULL, &ev[4 * (size_t)k + 0]);
        CHECK_CL(err, "clEnqueueNDRangeKernel k1");

        size_t g2 = arredonda(cols, (size_t)L), l2 = (size_t)L;
        err = clEnqueueNDRangeKernel(q, k2, 1, NULL, &g2, &l2, 0, NULL, &ev[4 * (size_t)k + 1]);
        CHECK_CL(err, "clEnqueueNDRangeKernel k2");

        size_t g3 = arredonda((size_t)N, (size_t)L), l3 = (size_t)L;
        err = clEnqueueNDRangeKernel(q, k3, 1, NULL, &g3, &l3, 0, NULL, &ev[4 * (size_t)k + 2]);
        CHECK_CL(err, "clEnqueueNDRangeKernel k3");

        size_t g4[2], l4[2] = {Lx, Ly};
        if (coal) { g4[0] = arredonda(cols, Lx); g4[1] = arredonda((size_t)N, Ly); }
        else      { g4[0] = arredonda((size_t)N, Lx); g4[1] = arredonda(cols, Ly); }
        err = clEnqueueNDRangeKernel(q, k4, 2, NULL, g4, l4, 0, NULL, &ev[4 * (size_t)k + 3]);
        CHECK_CL(err, "clEnqueueNDRangeKernel k4");
    }
    err = clFinish(q);
    CHECK_CL(err, "clFinish");
    double t_l1 = agora();

    double tk[4] = {0, 0, 0, 0};
    for (int k = 0; k < N; k++)
        for (int w = 0; w < 4; w++) {
            tk[w] += dur_ns(ev[4 * (size_t)k + w]);
            err = clReleaseEvent(ev[4 * (size_t)k + w]);
            CHECK_CL(err, "clReleaseEvent");
        }
    free(ev);
    double t_kernel_ns = tk[0] + tk[1] + tk[2] + tk[3];

    /* ============================ DEVICE -> HOST ============================ */
    cl_event ev_r;
    double t_r0 = agora();
    err = clEnqueueReadBuffer(q, dM, CL_TRUE, 0, bytesM, Mh, 0, NULL, &ev_r);
    CHECK_CL(err, "clEnqueueReadBuffer M");
    double t_r1 = agora();
    double t_read_ev = dur_ns(ev_r) / 1e9;
    err = clReleaseEvent(ev_w);  CHECK_CL(err, "clReleaseEvent (escrita)");
    err = clReleaseEvent(ev_r);  CHECK_CL(err, "clReleaseEvent (leitura)");

    /* ---- tempos ---- */
    double t_setup = t_setup1 - t_setup0, t_write = t_w1 - t_w0, t_loop = t_l1 - t_l0, t_read = t_r1 - t_r0;
    double t_total = t_r1 - t_setup0;             /* setup + write + laco + read, medido no relogio */
    double t_kernel = t_kernel_ns / 1e9;
    double t_soma = t_setup + t_write + t_kernel + t_read;   /* formula do enunciado */

    /* ---- trabalho do K4 (elementos atualizados, bytes e FLOP) ---- */
    double elem = 0;
    for (int k = 0; k < N; k++) elem += (double)(N - 1) * (double)(W - (corte ? k : 0));
    double bytes4 = elem * 16.0, flop4 = elem * 2.0;
    double bw4 = bytes4 / (tk[3] / 1e9) / 1e9, bwk = bytes4 / t_kernel / 1e9;
    double gf4 = flop4 / (tk[3] / 1e9) / 1e9, gfk = flop4 / t_kernel / 1e9;

    /* ---- inversa ---- */
    double *Inv = (double *)malloc((size_t)N * N * sizeof(double));
    if (!Inv) falha("memoria para a inversa");
    for (int i = 0; i < N; i++) memcpy(Inv + (size_t)i * N, Mh + (size_t)i * W + N, (size_t)N * sizeof(double));
    free(Mh);

    double maxdif = -1.0;
    size_t iguais = 0;
    int valida = -1;
    if (cmp_path) {
        double *S = le_matriz(cmp_path, N);
        maxdif = 0.0;
        for (size_t e = 0; e < (size_t)N * N; e++) {
            double d = fabs(S[e] - Inv[e]);
            if (S[e] == Inv[e]) iguais++;
            if (d > maxdif || d != d) maxdif = d;
        }
        free(S);
        valida = maxdif <= 1e-6;
    }
    double resid = -1.0;
    if (verify) {
        double r2 = 0.0;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                double s = 0.0;
                for (int p = 0; p < N; p++) s += A[(size_t)i * N + p] * Inv[(size_t)p * N + j];
                double d = s - (i == j ? 1.0 : 0.0);
                r2 += d * d;
            }
        resid = sqrt(r2);
    }
    if (out_inv) {
        FILE *f = fopen(out_inv, "wb");
        if (!f || fwrite(Inv, sizeof(double), (size_t)N * N, f) != (size_t)N * N) fprintf(stderr, "Aviso: falha ao gravar '%s'\n", out_inv);
        if (f) fclose(f);
    }

    /* ---- relatorio ---- */
    printf("\n=== OpenCL N=%d local=%d coal=%d loc=%d cst=%d corte=%d ===\n", N, L, coal, loc, cst, corte);
    printf("T_setup (contexto, fila, build, buffers)  : %.6f s\n", t_setup);
    printf("T_write HtoD (%.0f MB)                    : %.6f s (relogio)  %.6f s (evento)\n", (double)bytesM / 1e6, t_write, t_write_ev);
    printf("T_kernel (soma END-START dos eventos)     : %.0f ns = %.6f s\n", t_kernel_ns, t_kernel);
    printf("   K1 pivo %.6f | K2 troca/norm %.6f | K3 copia f %.6f | K4 elimina %.6f\n", tk[0] / 1e9, tk[1] / 1e9, tk[2] / 1e9, tk[3] / 1e9);
    printf("T_laco (enfileirar + clFinish, relogio)   : %.6f s (diferenca p/ T_kernel: %.6f s)\n", t_loop, t_loop - t_kernel);
    printf("T_read DtoH                               : %.6f s (relogio)  %.6f s (evento)\n", t_read, t_read_ev);
    printf("T_total (relogio, setup..read)            : %.6f s\n", t_total);
    printf("T_setup+T_write+T_kernel+T_read           : %.6f s\n", t_soma);
    printf("Custo transf/setup = T_total - T_kernel   : %.6f s\n", t_total - t_kernel);
    printf("K4: %.4e elementos, %.4e bytes, %.4e FLOP\n", elem, bytes4, flop4);
    printf("Banda efetiva K4 (bytes/T_K4)             : %.2f GB/s\n", bw4);
    printf("Banda efetiva (bytes K4 / T_kernel)       : %.2f GB/s\n", bwk);
    printf("GFLOPS K4 (FLOP/T_K4)                     : %.3f\n", gf4);
    printf("GFLOPS (FLOP K4 / T_kernel)               : %.3f\n", gfk);
    if (valida >= 0)
        printf("VALIDACAO vs serial: max|diff| = %.3e ; elementos identicos: %zu de %zu -> %s (tolerancia 1e-6)\n",
               maxdif, iguais, (size_t)N * N, valida ? "OK" : "FALHA");
    if (verify) printf("||A * A^-1 - I||_F = %.6e\n", resid);

    printf("RESULT opencl N=%d local=%d coal=%d loc=%d cst=%d corte=%d t_setup=%.6f t_write=%.6f t_kernel=%.6f t_kernel_ns=%.0f "
           "t_k1=%.6f t_k2=%.6f t_k3=%.6f t_k4=%.6f t_laco=%.6f t_read=%.6f t_total=%.6f bw_k4=%.3f bw_total=%.3f gflops_k4=%.4f gflops_total=%.4f maxdif=%.3e\n",
           N, L, coal, loc, cst, corte, t_setup, t_write, t_kernel, t_kernel_ns, tk[0] / 1e9, tk[1] / 1e9, tk[2] / 1e9, tk[3] / 1e9,
           t_loop, t_read, t_total, bw4, bwk, gf4, gfk, maxdif);

    if (stats_path) {
        FILE *f = fopen(stats_path, "w");
        if (f) {
            fprintf(f, "N=%d\nlocal=%d\ncoal=%d\nloc=%d\ncst=%d\ncorte=%d\n", N, L, coal, loc, cst, corte);
            fprintf(f, "dispositivo=%s\nunidades_computacao=%u\nwork_group_max=%zu\nmemoria_local_B=%llu\nmemoria_global_B=%llu\n",
                    nome, cus, maxwg, (unsigned long long)lmem, (unsigned long long)gmem);
            for (int i = 0; i < 4; i++)
                fprintf(f, "%s_wg_max=%zu\n%s_local_B=%llu\n%s_privada_B=%llu\n", kn[i], kwg[i], kn[i], (unsigned long long)klocal[i], kn[i], (unsigned long long)kpriv[i]);
            fprintf(f, "t_setup_s=%.6f\nt_write_s=%.6f\nt_kernel_s=%.6f\nt_k1_s=%.6f\nt_k2_s=%.6f\nt_k3_s=%.6f\nt_k4_s=%.6f\n", t_setup, t_write, t_kernel, tk[0] / 1e9, tk[1] / 1e9, tk[2] / 1e9, tk[3] / 1e9);
            fprintf(f, "t_laco_s=%.6f\nt_read_s=%.6f\nt_total_s=%.6f\nbw_k4_GBps=%.3f\nbw_total_GBps=%.3f\ngflops_k4=%.4f\ngflops_total=%.4f\n",
                    t_loop, t_read, t_total, bw4, bwk, gf4, gfk);
            if (valida >= 0) fprintf(f, "maxdif=%.3e\nvalidacao=%s\n", maxdif, valida ? "OK" : "FALHA");
            if (verify) fprintf(f, "residual_frobenius=%.6e\n", resid);
            fclose(f);
        }
    }

    free(Inv);
    free(fonte);
    err = clReleaseMemObject(dM);   CHECK_CL(err, "clReleaseMemObject M");
    err = clReleaseMemObject(dpi);  CHECK_CL(err, "clReleaseMemObject pv_i");
    err = clReleaseMemObject(dpv);  CHECK_CL(err, "clReleaseMemObject pv_v");
    err = clReleaseMemObject(df);   CHECK_CL(err, "clReleaseMemObject f");
    for (int i = 0; i < 4; i++) { err = clReleaseKernel(ks[i]); CHECK_CL(err, "clReleaseKernel"); }
    err = clReleaseProgram(prog);       CHECK_CL(err, "clReleaseProgram");
    err = clReleaseCommandQueue(q);     CHECK_CL(err, "clReleaseCommandQueue");
    err = clReleaseContext(ctx);        CHECK_CL(err, "clReleaseContext");
    (void)t_prog0;
    return 0;
}
