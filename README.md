# Inversão de Matriz por Eliminação de Gauss-Jordan em GPU (OpenCL)

**TEC508 - Computação de Alto Desempenho** · UEFS · Prof. Angelo Duarte  
**Integrante:** Joanderson Santos  
**Algoritmo sorteado:** Inversão de Matriz por Eliminação de Gauss-Jordan com pivotamento parcial

Este trabalho leva para a GPU, com OpenCL, o mesmo algoritmo dos trabalhos anteriores (OpenMP e MPI). A matriz aumentada [A | I] fica na memória da GPU e, a cada iteração, o host lança quatro kernels: busca do pivô, troca e normalização da linha pivô, cópia dos fatores e eliminação. Os experimentos rodam em uma AMD Radeon RX 550 (8 compute units, 2 GiB, driver Mesa rusticl) em um Intel Core i7-3770, com N = 5000, o que dá um tempo serial de 221,8 s.

## Resultados principais

- **Corretude:** a inversa calculada na GPU é idêntica, elemento a elemento, à do serial em todas as 122 execuções.
- **Speedup (N = 5000):** a versão final leva **46,65 s**, contra 221,76 s do serial: **4,75×** no tempo total e **5,52×** só no kernel. A versão ingênua fica em 1,36×.
- **O limite é a memória.** O kernel de eliminação concentra mais de 99% do tempo de GPU e opera a **75,0 GB/s** (78% do pico teórico de 96 GB/s), mas faz só 9,37 GFLOPS (12% do pico FP64): com 0,125 FLOP por byte, ele fica no teto da banda.
- **Otimizações:** a coalescência reduziu a eliminação em **2,78×** e a redução em `__local` acelerou a busca do pivô em **75×**. Os tiles em `__local` na eliminação **pioraram** o tempo (+5,6%) e o `__constant` não teve efeito.
- **Custo fora do kernel:** 13,8% do tempo total, quase todo nos intervalos entre os 20000 lançamentos de kernel; o PCIe custa 1,0%.
- **Crossover:** a GPU passa o serial no tempo total a partir de N ≈ 826.
- **Comparação:** sobre o serial de cada ambiente, OpenMP com 4 threads chegou a 1,22×, MPI com 13 processos a 4,85× e a GPU a 4,75×.
- **Limitações declaradas:** o pico FP32 não foi medido (o teste em `float` derruba o driver); a GPU é AMD, então o monitoramento usou o sysfs do driver no lugar do `nvidia-smi`, e não há Nsight; o driver não informa os registradores dos kernels.

## Sumário

- [1. Algoritmo, volume de dados e decomposição](#1-algoritmo-volume-de-dados-e-decomposição)
- [2. Código-fonte e ambiente de teste](#2-código-fonte-e-ambiente-de-teste)
- [3. Medições de tempo](#3-medições-de-tempo)
- [4. Variação do local size](#4-variação-do-local-size)
- [5. Ocupação teórica](#5-ocupação-teórica)
- [6. Otimizações de memória](#6-otimizações-de-memória)
- [7. Bandwidth efetiva e GFLOPS](#7-bandwidth-efetiva-e-gflops)
- [8. Profiling e monitoramento](#8-profiling-e-monitoramento)
- [9. Comparação com os trabalhos anteriores](#9-comparação-com-os-trabalhos-anteriores)
- [10. Otimização proposta](#10-otimização-proposta)
- [11. Conclusões](#11-conclusões)
- [12. Reprodutibilidade e dados](#12-reprodutibilidade-e-dados)

## 1. Algoritmo, volume de dados e decomposição

### 1.1 O algoritmo

```
para k = 0 ... N-1:
    p = linha i >= k com o maior |M[i][k]|           (pivotamento parcial)
    trocar as linhas k e p
    M[k][:] = M[k][:] / M[k][k]                      (normalização)
    para cada linha i != k:
        M[i][:] = M[i][:] - M[i][k] * M[k][:]        (eliminação)
```

O laço em k é sequencial, mas dentro de cada iteração todos os elementos M[i][j] com i ≠ k podem ser atualizados ao mesmo tempo: até N × 2N operações independentes. Cada atualização lê e escreve um `double` (16 bytes) para fazer 2 operações de ponto flutuante, o que torna o algoritmo limitado por memória.

### 1.2 Volume de dados

A entrada vem de [`gerador_matriz.c`](gerador_matriz.c), o mesmo dos trabalhos anteriores (semente 42, matriz não diagonalmente dominante). Calibração do serial nesta máquina (`gcc -O2`):

| N              | 1000 | 2500  | 4000   | 5000   |
| -------------- | ---- | ----- | ------ | ------ |
| Eliminação (s) | 1,90 | 27,83 | 112,12 | 221,76 |

Com **N = 5000** o serial leva **221,76 s** (acima dos 200 s exigidos) e a matriz aumentada ocupa 400 MB na GPU.

### 1.3 Decomposição na GPU (4 kernels por iteração)

O host faz o laço em k e enfileira quatro kernels por iteração em uma fila em ordem. A fila garante a sequência entre eles, e o host só espera no `clFinish` final: são 4N = 20000 lançamentos em N = 5000.

![Uma iteração k](figs/fig_iteracao.png)

| Kernel | O que faz                                                            | NDRange                           |
| ------ | -------------------------------------------------------------------- | --------------------------------- |
| K1     | acha a linha p com o maior \|M[i][k]\|, i ≥ k (empate: menor índice) | 1 work-group de 256 work-items    |
| K2     | troca as linhas k e p e divide a linha k pelo pivô                   | 1 work-item por coluna            |
| K3     | copia a coluna k para o vetor f (os fatores de cada linha)           | 1 work-item por linha             |
| K4     | M[i][j] −= f[i] · M[k][j] para i ≠ k (eliminação)                    | 2D, N × 2N, colunas na dimensão 0 |

O K4 tem até 50 milhões de work-items por iteração, que formam cerca de 196 mil work-groups de 256 para só 8 compute units. O NDRange global de cada kernel é arredondado para múltiplo do local size, e os kernels testam os limites. O paralelismo sobra: o local size decide quantos work-items cada CU mantém ativos (seção 5) e como a memória é acessada (seção 6).

![NDRange do K4](figs/fig_ndrange_k4.png)

### 1.4 Versões avaliadas

Todas as versões vêm do mesmo `kernel.cl`, com as variantes escolhidas na compilação. Cada uma é detalhada na seção 6.

| Versão   | Em uma linha                                                     |
| -------- | ---------------------------------------------------------------- |
| V0       | ingênua: acesso não coalescido no K4 e K1 com um único work-item |
| V1       | V0 com acesso coalescido no K4                                   |
| V2       | V1 com memória `__local` no K1 e no K4                           |
| V2b      | V1 com memória `__local` só no K1                                |
| V3 / V3b | V1 / V2 com o vetor f em memória `__constant`                    |
| V4       | V2 com corte das colunas nulas (seção 10)                        |
| **V5**   | **V2b com corte das colunas nulas (versão final)**               |

### 1.5 Decisões de projeto e validação

- **Resultado idêntico ao serial:** `#pragma OPENCL FP_CONTRACT OFF` impede que o compilador funda a multiplicação e a subtração em um fma, e o K2 usa uma divisão refinada (Newton com fma), porque o operador `/` em `double` deste driver erra até 399 milhões de ulps.
- **Sem sincronização no laço:** o pivô fica em buffers da GPU, que o K2 lê; o host não lê nada entre as iterações.
- **Validação:** o programa compara a inversa com a do serial (`--comparar`). A diferença máxima foi **zero** em todas as variantes (N = 300), local sizes e execuções com N = 5000, contra a tolerância de 1e-6 pedida.

## 2. Código-fonte e ambiente de teste

### 2.1 Arquivos

| Arquivo                                  | Descrição                                                                                                  |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| [`programa_serial.c`](programa_serial.c) | Versão serial (linha de base), sem paralelização, com medição interna por `clock_gettime(CLOCK_MONOTONIC)` |
| [`programa_opencl.c`](programa_opencl.c) | Host: as 12 chamadas obrigatórias com `CHECK_CL`, eventos, métricas e validação                            |
| [`kernel.cl`](kernel.cl)                 | Os 4 kernels, com as variantes por opção de compilação                                                     |
| [`gerador_matriz.c`](gerador_matriz.c)   | Gerador da matriz de entrada                                                                               |
| [`pico_gpu.c`](pico_gpu.c)               | Micro-testes: banda, pico FP64 e divergência                                                               |
| [`run_all.sh`](run_all.sh)               | Compila, valida e executa todas as medições                                                                |

### 2.2 Compilação e execução

```bash
export RUSTICL_ENABLE=radeonsi RUSTICL_FEATURES=fp64    # liga a GPU e a precisão dupla no rusticl
gcc -O2 -g -o programa_serial programa_serial.c -lm
gcc -O2 -g -o programa_opencl programa_opencl.c -lOpenCL
./programa_opencl 5000 m5000.bin --local 256 --coal 1 --loc 2 --cst 0 --corte 1 --comparar inv_serial_5000.bin
```

`-lOpenCL` vem depois do fonte porque o `ld` do Ubuntu 24.04 resolve os símbolos na ordem dos argumentos. O programa recebe N, o local size e a variante como argumentos, porque eles variam nos experimentos.

### 2.3 Ambiente de teste

- **CPU (`lscpu`):** Intel Core i7-3770, 4 núcleos / 8 threads, 3,4 GHz (máximo 3,9 GHz); Ubuntu 24.04, gcc 13.3.0.
- **GPU (`clinfo`):** AMD Radeon RX 550 (Polaris 12), 8 compute units, 1206 MHz, 2 GiB; Mesa rusticl 25.2.8, OpenCL 3.0, `cl_khr_fp64`; PCIe 8 GT/s x8.

## 3. Medições de tempo

### 3.1 Instrumentação

A fila usa `CL_QUEUE_PROFILING_ENABLE` e cada lançamento tem o seu `cl_event`. **T_kernel** é a soma de END − START dos eventos (separada por kernel). **T_total** é medido no host com `clock_gettime`, da criação do contexto à leitura do resultado. Cada configuração rodou 3 vezes: as tabelas mostram média ± desvio padrão.

### 3.2 Classificação dos custos (V5, N = 5000)

| Parcela                                         | Tempo (s) | % de T_total |
| ----------------------------------------------- | --------- | ------------ |
| T_kernel                                        | 40,19     | 86,2%        |
| Intervalos entre kernels                        | 5,94      | 12,7%        |
| T_read + T_write (PCIe, 400 MB em cada sentido) | 0,46      | 1,0%         |
| T_setup (contexto e compilação do kernel)       | 0,06      | 0,1%         |
| **T_total**                                     | **46,65** | 100%         |
| **Custo_transf/setup = T_total − T_kernel**     | **6,46**  | **13,8%**    |

Dos 6,46 s de custo fora do kernel, só 0,52 s são PCIe e setup. A soma T_setup + T_write + T_kernel + T_read fica 5,9 s abaixo do T_total: entre um kernel e o seguinte há intervalos em que a GPU espera o próximo lançamento (cerca de 0,0003 s cada). O tempo de CPU do host (user + system, abaixo) tem o mesmo valor desses intervalos, o que sugere que enfileirar os kernels é o que deixa a GPU ociosa; é uma correlação, não comprovada.

### 3.3 Tempo externo com `/usr/bin/time -v` (N = 5000, todas as versões)

| Versão | T_total interno (s) | wall-clock (s) | user (s) | system (s) | RSS máximo (MiB) |
| ------ | ------------------- | -------------- | -------- | ---------- | ---------------- |
| Serial | 221,76              | 219,82         | 219,48   | 0,31       | 765              |
| V0     | 162,77 ± 0,68       | 163,27 ± 0,68  | 3,27     | 3,01       | 711              |
| V1     | 67,18 ± 0,15        | 67,67 ± 0,15   | 3,18     | 2,97       | 711              |
| V3     | 67,13 ± 0,10        | 67,62 ± 0,10   | 3,27     | 2,93       | 711              |
| V2     | 63,40 ± 0,06        | 63,89 ± 0,06   | 3,27     | 2,75       | 711              |
| V3b    | 61,43 ± 0,09        | 61,91 ± 0,09   | 3,29     | 2,78       | 711              |
| V2b    | 60,57 ± 0,58        | 61,08 ± 0,58   | 3,30     | 2,70       | 711              |
| V4     | 48,77 ± 0,16        | 49,25 ± 0,16   | 3,18     | 2,70       | 711              |
| V5     | 46,65 ± 0,10        | 47,16 ± 0,09   | 3,17     | 2,77       | 711              |

O wall-clock é cerca de 0,5 s maior que o T_total por causa da leitura dos arquivos e da comparação, que ficam fora da medição interna. Na GPU o host quase não calcula (user + system de 5,9 s em 47 s).

## 4. Variação do local size

N = 5000, versão V4, 3 execuções por L (média ± desvio). Os eventos medem em nanossegundos; os tempos estão em segundos para facilitar a leitura:

| L   | T_kernel (s)  | T_total (s)   | BW efetiva do K4 (GB/s) | Speedup total |
| --- | ------------- | ------------- | ----------------------- | ------------- |
| 32  | 168,07 ± 1,63 | 174,67 ± 1,64 | 17,9                    | 1,27          |
| 64  | 88,61 ± 0,04  | 95,27 ± 0,04  | 33,9                    | 2,33          |
| 128 | 57,01 ± 0,25  | 63,65 ± 0,21  | 52,8                    | 3,48          |
| 256 | 43,01 ± 0,81  | 49,35 ± 0,61  | 70,2                    | 4,49          |
| 512 | 41,97 ± 0,07  | 48,50 ± 0,18  | 71,8                    | 4,57          |

Para separar o efeito do local size do efeito dos tiles em `__local`, o K4 também foi medido sem tiles (N = 2500, gráfico do meio):

![Local size](figs/local_size.png)

### Discussão

**Melhor local size:** com tiles, L = 512 (41,97 s), com L = 256 a 2,5%; L = 32 é 4× mais lento. Sem tiles, qualquer L de 64 a 512 dá o mesmo tempo (5,5 a 5,6 s no K4).

**Por quê:** há sempre muito mais work-groups do que CUs, então o local size não muda o paralelismo disponível, e sim quantos work-items cada CU mantém ativos. Com poucos work-items por CU não há wavefronts suficientes para esconder a latência da memória e a banda cai. Com L = 32, metade das 64 lanes de cada wavefront fica ociosa. A ocupação sozinha não explica tudo: sem tiles o K4 já chega a 68 GB/s com 40% de ocupação teórica (L = 64), e com tiles a mesma ocupação (L = 128) rende 53 GB/s. Parte da sensibilidade vem do custo dos tiles (barreira e 8 KiB de memória local por grupo).

## 5. Ocupação teórica

### 5.1 Limites do dispositivo

| Parâmetro                   | RX 550 (`clGetDeviceInfo`: `MAX_COMPUTE_UNITS`, `MAX_WORK_GROUP_SIZE`, `MAX_WORK_ITEM_SIZES`, `LOCAL_MEM_SIZE`) | TITAN RTX              |
| --------------------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Compute units               | 8                                                                                                               | 72                     |
| Work-group máximo           | 1024 (512 por kernel)                                                                                           | -                      |
| Max work-item sizes         | 1024 × 1024 × 1024                                                                                              | -                      |
| Memória local por CU        | 64 KiB                                                                                                          | -                      |
| Tamanho da wavefront / warp | 64                                                                                                              | 32                     |
| Núcleos                     | 512                                                                                                             | 4608 CUDA cores        |
| Memória global              | 2 GiB                                                                                                           | 24 GB                  |
| Pico FP32 / banda teórica   | 1234,9 GFLOPS / 96 GB/s                                                                                         | 16,3 TFLOPS / 672 GB/s |

### 5.2 Cálculo

Ocupação = work-items ativos por CU / máximo suportado. O driver não informa os limites por CU nem os registradores, então o cálculo usa os limites da arquitetura GCN (não verificados nesta máquina): até 40 wavefronts de 64 por CU (2560 work-items) e até 16 work-groups por CU. Grupos por CU = mínimo de { 16 ; 40 / ⌈L/64⌉ ; 64 KiB / memória local do grupo }.

| L                                  | 32  | 64  | 128 | 256  | 512  |
| ---------------------------------- | --- | --- | --- | ---- | ---- |
| K4 sem `__local`                   | 20% | 40% | 80% | 100% | 100% |
| K4 com `__local` (8 KiB por grupo) | 10% | 20% | 40% | 80%  | 100% |

Os 8 KiB de memória local por grupo limitam a 8 grupos por CU, e por isso a versão com tiles tem metade da ocupação até L = 256. Sem os registradores, os valores são **limites superiores**. O K1 usa um único work-group (1 das 8 CUs) por projeto: ele dura 0,08 s dos 40 s.

## 6. Otimizações de memória

Detalhe das versões da seção 1.4 (flags do programa: `--coal`, `--loc`, `--cst`, `--corte`):

| Versão | Coalescência | `__local`                 | `__constant` | Corte |
| ------ | ------------ | ------------------------- | ------------ | ----- |
| V0     | não          | não (K1 com 1 work-item)  | não          | não   |
| V1     | sim          | não                       | não          | não   |
| V2     | sim          | K1 (redução) e K4 (tiles) | não          | não   |
| V2b    | sim          | só K1                     | não          | não   |
| V3     | sim          | não                       | f no K4      | não   |
| V3b    | sim          | K1 e K4                   | f no K4      | não   |
| V4     | sim          | K1 e K4                   | não          | sim   |
| **V5** | sim          | só K1                     | não          | sim   |

Resultados (N = 5000, L = 256, 3 execuções, média ± desvio; speedup sobre 221,76 s):

| Versão | T_kernel (s)     | T_K1 (s)  | T_K4 (s)  | T_total (s)      | Speedup total | Speedup kernel | BW do K4 (GB/s) |
| ------ | ---------------- | --------- | --------- | ---------------- | ------------- | -------------- | --------------- |
| V0     | 155,73 ± 0,80    | 6,610     | 148,97    | 162,77 ± 0,68    | 1,36          | 1,42           | 26,8            |
| V1     | 60,30 ± 0,10     | 6,595     | 53,59     | 67,18 ± 0,15     | 3,30          | 3,68           | 74,6            |
| V3     | 60,24 ± 0,01     | 6,595     | 53,53     | 67,13 ± 0,10     | 3,30          | 3,68           | 74,7            |
| V2     | 56,78 ± 0,07     | 0,083     | 56,57     | 63,40 ± 0,06     | 3,50          | 3,91           | 70,7            |
| V3b    | 54,74 ± 0,11     | 0,084     | 54,54     | 61,43 ± 0,09     | 3,61          | 4,05           | 73,3            |
| V2b    | 54,06 ± 0,67     | 0,088     | 53,84     | 60,57 ± 0,58     | 3,66          | 4,10           | 74,3            |
| V4     | 42,38 ± 0,03     | 0,083     | 42,19     | 48,77 ± 0,16     | 4,55          | 5,23           | 71,1            |
| **V5** | **40,19 ± 0,00** | **0,082** | **40,00** | **46,65 ± 0,10** | **4,75**      | **5,52**       | **75,0**        |

![Escada de otimizações](figs/escada.png)

### 6.1 Coalescência (V0 → V1)

Na V0, work-items vizinhos percorrem **linhas** diferentes e acessam endereços separados por 80.000 bytes: cada lane toca uma linha de cache. Na V1 eles percorrem **colunas** vizinhas, e as 64 lanes de uma wavefront leem 64 doubles contíguos. O layout dos dados (row-major) não mudou; mudou só a ordem dos work-items. O K4 caiu de 148,97 s para 53,59 s (**2,78×**), e a banda subiu de 26,8 para 74,6 GB/s.

![Coalescência](figs/fig_coalescencia.png)

### 6.2 Memória local (`__local`)

**No K1, ganho grande.** Na V0/V1 um único work-item percorre a coluna inteira. Com `__local`, 256 work-items percorrem a coluna em paralelo e uma redução em árvore com barreiras escolhe o pivô. O K1 caiu de 6,60 s para 0,088 s (**75×**).

![Redução do K1](figs/fig_reducao_k1.png)

**No K4, resultado negativo.** O tile guarda a linha k e o vetor f para o grupo, mas cada elemento de M é lido e escrito uma única vez, sem reuso; a linha k e f já vêm do cache. O tile só acrescenta a carga, a barreira e os 8 KiB por grupo: o K4 piorou **5,6%** (V1 → V2). Por isso a versão final usa `__local` só no K1.

### 6.3 Memória constante (`__constant`)

Com f em `__constant` (V3), o K4 levou 53,53 s contra 53,59 s na V1: diferença de 0,1%, dentro do ruído. O K4 é limitado pelo fluxo de M, e a leitura de f é desprezível.

### 6.4 Divergência

O único desvio do K4 é `i == k`; com as colunas na dimensão 0, todas as lanes de uma wavefront têm o mesmo i, então o desvio é uniforme e não custa nada. Um micro-teste (`pico_gpu.c`) mediu o custo da divergência com o mesmo trabalho nos dois caminhos:

| Modo                                             | T_kernel (s) | Razão    |
| ------------------------------------------------ | ------------ | -------- |
| Sem desvio                                       | 0,1152       | 1,00     |
| Desvio por work-item (divergente na wavefront)   | 0,2303       | **2,00** |
| Desvio por blocos de 64 (uniforme por wavefront) | 0,1152       | 1,00     |

A divergência dentro da wavefront custa o dobro, porque os dois caminhos executam em sequência.

## 7. Bandwidth efetiva e GFLOPS

O Nsight Compute não suporta OpenCL; as métricas vêm dos eventos. Os picos de comparação foram medidos nesta máquina com o `pico_gpu.c`: uma **soma de vetores** em `double` para a banda (66,9 a 84,1 GB/s em três rodadas, de 70% a 88% dos 96 GB/s teóricos e de 10% a 13% dos 672 GB/s da TITAN RTX) e cadeias de FMA para o pico FP64. **Banda efetiva** = bytes lidos e escritos / T_K4, com 16 B por elemento; **GFLOPS** = 2 FLOP por elemento / T_K4.

| Métrica (K4 da V5) | Valor     | Referência                                      | %          |
| ------------------ | --------- | ----------------------------------------------- | ---------- |
| Banda efetiva      | 75,0 GB/s | teórico RX 550: 96 GB/s                         | 78%        |
|                    |           | pico medido (soma de vetores): 66,9 a 84,1 GB/s | 89% a 112% |
|                    |           | TITAN RTX: 672 GB/s                             | 11%        |
| GFLOPS             | 9,37      | pico FP64 medido: 75,8 GFLOPS                   | 12%        |
|                    |           | FP32 teórico RX 550: 1234,9 GFLOPS              | 0,8%       |
|                    |           | TITAN RTX: 16,3 TFLOPS                          | 0,06%      |

![Bandwidth e roofline](figs/metricas.png)

**Análise.** Com 0,125 FLOP/byte, o K4 está oito vezes abaixo do ponto de virada do roofline (cerca de 1 FLOP/byte): o teto é 75 GB/s × 0,125 = 9,4 GFLOPS, e os 9,37 GFLOPS medidos estão sobre ele. Por isso só ajudaram as otimizações que reduzem ou organizam o tráfego de memória. O pico de banda medido variou entre execuções (66,9 a 84,1 GB/s), e por isso os percentuais são dados contra a faixa e contra o teórico.

**Speedup e Speedup_kernel.** Na V5, 4,75× (T_total) e 5,52× (T_kernel). A diferença é o custo fora do kernel (6,46 s, seção 3.2), que pesa muito em N pequeno (seção 9.3).

## 8. Profiling e monitoramento

**`clinfo`** ([`resultados/clinfo.txt`](resultados/clinfo.txt)): plataforma rusticl (Mesa 25.2.8); dispositivo AMD Radeon RX 550 / 550 Series (Polaris 12); OpenCL 3.0; max compute units 8; max work-group size 1024; local memory size 64 KiB; global memory size 2 GiB; `cl_khr_fp64`.

**Monitoramento (no lugar do `nvidia-smi dmon`).** O `run_all.sh` lê o sysfs do driver amdgpu a cada ~0,5 s durante a execução: utilização, memória, potência, temperatura e clocks.

| Execução (N = 5000) | Uso médio com a GPU ocupada | Potência média | Temperatura máxima | Clock máximo |
| ------------------- | --------------------------- | -------------- | ------------------ | ------------ |
| V4                  | 90,9%                       | 24,9 W         | 79 °C              | 1206 MHz     |
| V5                  | 91,6%                       | 26,4 W         | 81 °C              | 1206 MHz     |

![Monitoramento](figs/monitor_v5.png)

A GPU ficou ocupada a maior parte do tempo, com quedas curtas compatíveis com os intervalos entre lançamentos. O núcleo chegou ao clock máximo (1206 MHz) e ficou nele até o fim, sem redução por temperatura; a memória foi para 1500 MHz. A potência subiu de 4,4 W em repouso para 26,4 W, e a memória de vídeo usada subiu de cerca de 600 MiB para cerca de 1000 MiB (a matriz ocupa 381,5 MiB).

**Limitação.** Não há contadores de hardware para esta GPU com este driver: o Radeon GPU Profiler só suporta OpenCL em GPUs RDNA ([gpuopen.com/rgp](https://gpuopen.com/rgp/)) e o ROCm deixou de suportar a arquitetura Polaris. Por isso a ocupação é teórica e a explicação do resultado dos tiles é inferência a partir das medidas.

## 9. Comparação com os trabalhos anteriores

### 9.1 Comparação conceitual

| Aspecto                 | OpenMP                         | MPI                              | OpenCL (GPU)                         |
| ----------------------- | ------------------------------ | -------------------------------- | ------------------------------------ |
| Memória                 | Compartilhada                  | Distribuída, por mensagens       | Própria da GPU, cópia pelo PCIe      |
| Paralelismo             | Linhas entre 4 a 8 threads     | Blocos de linhas entre processos | Um work-item por elemento            |
| Gargalo neste algoritmo | Banda de memória compartilhada | Rede (`Bcast` da linha pivô)     | Banda da GPU e lançamentos           |
| Dificuldade do código   | Baixa (diretivas)              | Alta (partição, coletivas)       | Alta (API do host, kernels, NDRange) |

### 9.2 Tabela final comparativa

| Versão                         | Ambiente         | N    | Wall-clock (s) | Speedup vs C serial | Observações                                      |
| ------------------------------ | ---------------- | ---- | -------------- | ------------------- | ------------------------------------------------ |
| C serial (Trabalho 2)          | i7-3770          | 2500 | 29,82          | 1,00                | linha de base do OpenMP                          |
| OpenMP, 4 threads (Trabalho 2) | i7-3770          | 2500 | 24,44          | 1,22                | limitado pela banda de memória compartilhada     |
| C serial (Trabalho 3)          | cluster i3-3240  | 4000 | 241,64         | 1,00                | linha de base do MPI                             |
| MPI, 4 processos (Trabalho 3)  | cluster i3-3240  | 4000 | 74,47          | 3,24                | 1 processo por nó; 18,8% do tempo em comunicação |
| MPI, 13 processos (Trabalho 3) | cluster i3-3240  | 4000 | 49,81          | 4,85                | saturado pela rede (63,6% em comunicação)        |
| C serial (este trabalho)       | i7-3770          | 2500 | 27,83          | 1,00                | linha de base da GPU em N = 2500                 |
| OpenCL V4 (este trabalho)      | i7-3770 + RX 550 | 2500 | 7,74           | 3,60                | tempo total, com setup e PCIe                    |
| C serial (este trabalho)       | i7-3770          | 5000 | 221,76         | 1,00                | volume exigido (≥ 200 s)                         |
| OpenCL V1 (este trabalho)      | i7-3770 + RX 550 | 5000 | 67,18          | 3,30                | mesmo trabalho que o serial                      |
| **OpenCL V5 (este trabalho)**  | i7-3770 + RX 550 | 5000 | **46,65**      | **4,75**            | versão final; 25% menos trabalho (corte)         |

Os ambientes e os N são diferentes, então a comparação é de **speedup sobre o serial de cada ambiente**, não de tempo absoluto. O par mais direto é OpenMP e GPU, no mesmo i7 com N = 2500: 1,22× contra 3,60×.

### 9.3 Crossover

![Crossover](figs/crossover.png)

| N                | 100    | 400   | 800   | 1000 | 2500  | 5000   |
| ---------------- | ------ | ----- | ----- | ---- | ----- | ------ |
| Serial (s)       | 0,0017 | 0,081 | 0,77  | 1,90 | 27,83 | 221,76 |
| GPU, T_total (s) | 0,135  | 0,408 | 0,859 | 1,14 | 7,74  | 49,01  |
| Speedup total    | 0,01   | 0,20  | 0,89  | 1,67 | 3,60  | 4,52   |

A GPU passa o serial no tempo total entre N = 800 e 1000 (**N ≈ 826**, por interpolação) e, só no kernel, a partir de N ≈ 259. **Em N pequeno a GPU perde** por causa do custo fixo (compilação do kernel, cerca de 0,07 s) e dos 4N lançamentos, enquanto o trabalho útil cresce com N³: em N = 100 o serial leva 0,0017 s e a GPU 0,135 s, dos quais 0,070 s são setup, 0,058 s são intervalos entre lançamentos, 0,004 s são kernel e só 0,003 s são transferência PCIe. O overhead das transferências não é o que domina em N pequeno: em N = 5000 elas custam 1,0% do total. A partir de N ≈ 1200 o speedup do kernel estabiliza em cerca de 5,2×, e o speedup total só cresce porque o custo fixo pesa cada vez menos.

### 9.4 Discussão

**Por que a GPU ganhou do OpenMP:** o algoritmo é limitado pela banda de memória. O serial move dados a cerca de 18 GB/s e o K4 a 75 GB/s; como os bytes são os mesmos, a razão das bandas é a razão dos tempos. As 4 threads do OpenMP disputavam o mesmo barramento, e a GPU tem o seu próprio, mais largo.

**Quando a GPU compensa:** em algoritmos com muito paralelismo independente (embaraçosamente paralelos, como Monte Carlo), limitados por banda com acesso regular, ou aritmeticamente intensos (multiplicação de matrizes). Não compensa em algoritmos com dependências seriais longas ou em problemas pequenos. Gauss-Jordan é intermediário: muito paralelismo em cada iteração, mas N iterações sequenciais e baixa intensidade aritmética, o que limita o ganho a 4 a 5 vezes.

## 10. Otimização proposta

### 10.1 Justificativa

Depois da coalescência e do `__local` no K1, o K4 ficou com 99,6% do tempo de kernel e já perto do teto da banda (74,3 GB/s): a saída é mover menos bytes. Como no Trabalho 3, **na iteração k as colunas 0 a k − 1 da linha pivô são zeros exatos**, e M[i][j] −= f[i] · 0 não muda nada. Basta processar as colunas k a 2N − 1: em média 25% menos trabalho.

### 10.2 O que muda no código

```c
/* host: o NDRange do K2 e do K4 começa na coluna k */
int j0 = corte ? k : 0;
g4[0] = arredonda((size_t)(W - j0), Lx);

/* kernel.cl, K4 */
int j = j0 + (int)get_global_id(0);
int i = (int)get_global_id(1);
if (j >= W || i >= N || i == k) return;
M[(size_t)i * W + j] -= f[i] * M[(size_t)k * W + j];
```

O resultado continua idêntico ao do serial.

### 10.3 Resultados (N = 5000)

| Comparação | K4 antes (s) | K4 depois (s) | Variação | T_total antes (s) | T_total depois (s) |
| ---------- | ------------ | ------------- | -------- | ----------------- | ------------------ |
| V2b → V5   | 53,84        | 40,00         | −25,7%   | 60,57             | 46,65              |
| V2 → V4    | 56,57        | 42,19         | −25,4%   | 63,40             | 48,77              |

O ganho bate com os 25% previstos, e a banda do K4 continua em 75 GB/s. **Atenção:** a V5 faz 25% menos trabalho que o serial, então parte dos 4,75× é ganho de algoritmo. A comparação de GPU contra CPU com o mesmo trabalho é a V1 (3,30×) ou a V2b (3,66×).

## 11. Conclusões

- **A GPU compensa, mas pouco, para este algoritmo:** 4,75× no tempo total em N = 5000 (3,30× a 3,66× com o mesmo trabalho do serial).
- **O gargalo é a memória.** A coalescência foi a otimização que mais rendeu (2,78× no K4); depois dela o K4 opera no teto da banda e a 12% do pico FP64.
- **Nem toda otimização de memória ajuda.** O `__local` acelerou o K1 em 75×, mas os tiles no K4 pioraram o tempo e o `__constant` não teve efeito, porque não há reuso de dados entre work-items.
- **O crossover vem do custo fixo.** A GPU só passa a CPU a partir de N ≈ 826; em N = 5000, 13,8% do tempo ainda é gasto fora do kernel, quase todo nos lançamentos e não no PCIe. Fundir os kernels pequenos reduziria esse custo (não testado).
- **O gargalo muda de lugar com a arquitetura:** banda compartilhada no OpenMP (1,22×), rede no MPI (4,85×) e banda da própria GPU (4,75×).

## 12. Reprodutibilidade e dados

### 12.1 Como reproduzir

```bash
export RUSTICL_ENABLE=radeonsi RUSTICL_FEATURES=fp64
BEST="--coal 1 --loc 1 --cst 0 --corte 1" bash run_all.sh completo   # serial, escada, local size, N, time -v, monitor (~2 h)
bash run_all.sh picos                                                # banda, pico FP64 e divergência (~2 min)
bash run_all.sh minimo                                               # versão final V5 e monitoramento (~12 min)
```

As varreduras de local size e de N usaram a configuração V4 (`BEST` acima); o padrão atual do script é a V5.

### 12.2 Dados

| Arquivo                                                                | Conteúdo                          |
| ---------------------------------------------------------------------- | --------------------------------- |
| [`resultados/clinfo.txt`](resultados/clinfo.txt)                       | Saída do `clinfo`                 |
| [`resultados/lscpu.txt`](resultados/lscpu.txt)                         | Saída do `lscpu`                  |
| [`resultados/monitor_gpu_V5.csv`](resultados/monitor_gpu_V5.csv)       | Monitoramento da GPU durante a V5 |
| [`resultados/monitor_gpu_V4.csv`](resultados/monitor_gpu_V4.csv)       | Monitoramento da GPU durante a V4 |
| [`resultados/resumo_monitor_V5.txt`](resultados/resumo_monitor_V5.txt) | Médias do monitoramento da V5     |
