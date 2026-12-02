#!/usr/bin/env bash
# ============================================================================
# run_all.sh : compila, executa e coleta as medicoes do Trabalho 4 (GPU, OpenCL)
#
# Uso:   ./run_all.sh rapido      verificacao rapida (poucos minutos, N pequenos)
#        ./run_all.sh completo    todas as medicoes do relatorio (dezenas de minutos)
#        ./run_all.sh otimo       repete o OpenCL com a configuracao final (loc 2) e completa o que falta (serial, OpenMP,
#                                 divergencia, picos, monitor); reaproveita as medicoes do modo completo; saida em resultados_otimo/
#        ./run_all.sh minimo      so o essencial do otimo (~10 min): validacao, V2k1, V5, monitor, divergencia e picos
#        ./run_all.sh picos       so os picos medidos da GPU (banda e GFLOPS em double), ~2 min
#
# Variaveis opcionais (valores padrao entre parenteses):
#   N_BASE   (5000)  tamanho da matriz do experimento principal; o serial precisa de >= 200 s
#   REPS     (3)     repeticoes de cada configuracao OpenCL
#   BEST     ("--coal 1 --loc 2 --cst 0 --corte 1")  configuracao usada nas varreduras
#                    (ajuste depois de ver a escada de otimizacoes)
#   TIPO     (gpu)   gpu | cpu    (cpu so serve para testar o programa sem GPU)
#
# Requisitos: gcc, cabecalho CL/cl.h, libOpenCL (ocl-icd), driver OpenCL com
# precisao dupla. Na Mesa/rusticl (AMD) a precisao dupla vem de RUSTICL_FEATURES=fp64.
# Saidas em resultados/ : ambiente/, logs/, dados em *.txt e monitor_gpu.csv
# ============================================================================
set -u
cd "$(dirname "$0")" || exit 1
MODO=${1:-rapido}
if [ "$MODO" = "minimo" ]; then MODO=otimo; PULAR_SERIAL=1; PULAR_LOCAL=1; PULAR_CTL=1; PULAR_N=1; fi
RESDIR=resultados; [ "$MODO" = "otimo" ] && RESDIR=resultados_otimo
N_BASE=${N_BASE:-5000}
NS=${NS:-"100 200 400 600 800 1000 1200 1600 2500 4000"}   # tamanhos da varredura de N (crossover)
REPS=${REPS:-3}
BEST=${BEST:-"--coal 1 --loc 2 --cst 0 --corte 1"}
TIPO=${TIPO:-gpu}
export RUSTICL_ENABLE=${RUSTICL_ENABLE:-radeonsi}
export RUSTICL_FEATURES=${RUSTICL_FEATURES:-fp64}

R=$RESDIR; mkdir -p $R/ambiente $R/logs dados
RES_CL=$R/opencl_resultados.txt; RES_SE=$R/serial_resultados.txt
if [ "$MODO" = "picos" ]; then :          # so mede os picos: nao mexe nos resultados ja coletados
elif [ "$MODO" = "otimo" ]; then            # reaproveita as medicoes do serial feitas no modo completo
  : > $RES_CL
  [ -s resultados/serial_resultados.txt ] || { echo "ERRO: resultados/serial_resultados.txt ausente ou vazio (restaure o arquivo do modo completo)"; exit 1; }
  cp resultados/serial_resultados.txt $RES_SE
else : > $RES_CL; : > $RES_SE; fi

echo "== 1. Compilacao"
gcc -O2 -g -o programa_serial programa_serial.c -lm              || exit 1
gcc -O2 -g -o gerador_matriz gerador_matriz.c -lm                || exit 1
# as bibliotecas vao depois do fonte (com -lOpenCL antes do fonte o link falha)
gcc -O2 -g -o programa_opencl programa_opencl.c -lOpenCL -lm     || exit 1
gcc -O2 -g -o pico_gpu pico_gpu.c -lOpenCL -lm                   || exit 1
[ -f programa_openmp.c ] && { gcc -O2 -g -fopenmp -o programa_openmp programa_openmp.c -lm || exit 1; }

echo "== 2. Ambiente"
{ lscpu; } > $R/ambiente/lscpu.txt 2>&1
{ uname -a; gcc --version | head -1; lspci 2>/dev/null | grep -i -E "vga|display"; } > $R/ambiente/sistema.txt 2>&1
if command -v clinfo >/dev/null; then clinfo > $R/clinfo.txt 2>&1; else echo "clinfo nao instalado" > $R/clinfo.txt; fi

# ---- monitoramento da GPU AMD por sysfs (no lugar do nvidia-smi) ----
GPU_DEV=""
for d in /sys/class/drm/card*/device; do
  if [ "$(cat $d/vendor 2>/dev/null)" = "0x1002" ] && [ -r $d/gpu_busy_percent ]; then GPU_DEV=$d; fi
done
if [ -n "$GPU_DEV" ]; then   # enlace PCIe da GPU (relevante para o custo das transferencias)
  { echo "link atual: $(cat $GPU_DEV/current_link_speed 2>/dev/null) x$(cat $GPU_DEV/current_link_width 2>/dev/null)"
    echo "link maximo: $(cat $GPU_DEV/max_link_speed 2>/dev/null) x$(cat $GPU_DEV/max_link_width 2>/dev/null)"
    lspci -vv -s "$(basename "$(readlink -f $GPU_DEV)")" 2>/dev/null | grep -E "LnkCap:|LnkSta:"; } > $R/ambiente/pcie_link.txt 2>&1
fi
MON_PID=""
monitor_start() {   # $1 = arquivo csv
  [ -z "$GPU_DEV" ] && return
  local hw; hw=$(ls -d $GPU_DEV/hwmon/hwmon* 2>/dev/null | head -1)
  { echo "GPU_DEV=$GPU_DEV"; ls "$GPU_DEV" | tr '\n' ' '; echo; echo "hwmon=$hw"; ls "$hw" 2>/dev/null | tr '\n' ' '; echo; } > $R/ambiente/sysfs_gpu.txt
  echo "epoch_s,gpu_busy_pct,vram_used_MiB,power_W,temp_C,sclk_MHz,mclk_MHz" > "$1"
  ( while :; do
      b=$(cat $GPU_DEV/gpu_busy_percent 2>/dev/null)
      v=$(( $(cat $GPU_DEV/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 ))
      pw=$(cat $hw/power1_average 2>/dev/null || cat $hw/power1_input 2>/dev/null || echo 0)
      tp=$(cat $hw/temp1_input 2>/dev/null || echo 0)
      sc=$(cat $hw/freq1_input 2>/dev/null)
      [ -z "$sc" ] && sc=$(( $(awk '/\*/{gsub("Mhz","",$2); print $2}' $GPU_DEV/pp_dpm_sclk 2>/dev/null | head -1 | tr -dc 0-9) * 1000000 ))
      mc=$(cat $hw/freq2_input 2>/dev/null || echo 0)
      echo "$(date +%s.%N),$b,$v,$(awk "BEGIN{print $pw/1e6}"),$(awk "BEGIN{print $tp/1000}"),$(awk "BEGIN{print $sc/1e6}"),$(awk "BEGIN{print $mc/1e6}")" >> "$1"
      sleep 0.5
    done ) &
  MON_PID=$!
}
monitor_stop() { [ -n "$MON_PID" ] && kill $MON_PID 2>/dev/null; wait $MON_PID 2>/dev/null; MON_PID=""; }
trap monitor_stop EXIT


resumo() {
  # media e desvio padrao amostral (n-1) por configuracao; speedup contra a media do serial do mesmo N
  { echo -e "configuracao\tN\tlocal\treps\tT_kernel_ns(media)\tdesvio\tT_total_ms(media)\tdesvio\tBW_K4_GBps(media)\tdesvio\tGFLOPS_K4(media)\tdesvio\tT_K1_s\tT_K4_s\tspeedup_total\tspeedup_kernel"
    awk '
    function sd(sm,sq,m,   vv){ vv=sq-sm*sm/m; if(vv<0)vv=0; return m>1 ? sqrt(vv/(m-1)) : 0 }
    FNR==NR { if ($1=="serial") { for(i=1;i<=NF;i++){ split($i,kv,"="); if(kv[1]=="N") sn=kv[2]; if(kv[1]=="tempo_eliminacao_s") se=kv[2] }
              sc[sn]++; ss[sn]+=se } ; next }
    /RESULT/ { delete v; for(i=1;i<=NF;i++){ if(split($i,kv,"=")==2) v[kv[1]]=kv[2] }
      tag=$1; if(!(tag in n)){ order[++no]=tag; NN[tag]=v["N"]; LL[tag]=v["local"] }
      n[tag]++; nk=split("t_kernel_ns t_total bw_k4 gflops_k4 t_k1 t_k4",ks," ");
      for(j=1;j<=nk;j++){ k=ks[j]; x=v[k]+0; if(k=="t_total") x*=1000; S[tag,k]+=x; Q[tag,k]+=x*x } }
    END { for(a=1;a<=no;a++){ t=order[a]; m=n[t];
        mk=S[t,"t_kernel_ns"]/m; mt=S[t,"t_total"]/m; sm=(NN[t] in sc)? ss[NN[t]]/sc[NN[t]] : 0;
        printf "%s\t%s\t%s\t%d\t%.0f\t%.0f\t%.1f\t%.1f\t%.2f\t%.2f\t%.3f\t%.3f\t%.4f\t%.3f\t%s\t%s\n", t,NN[t],LL[t],m,
          mk, sd(S[t,"t_kernel_ns"],Q[t,"t_kernel_ns"],m), mt, sd(S[t,"t_total"],Q[t,"t_total"],m),
          S[t,"bw_k4"]/m, sd(S[t,"bw_k4"],Q[t,"bw_k4"],m), S[t,"gflops_k4"]/m, sd(S[t,"gflops_k4"],Q[t,"gflops_k4"],m),
          S[t,"t_k1"]/m, S[t,"t_k4"]/m,
          (sm>0)? sprintf("%.3f", sm/(mt/1000)) : "n/d", (sm>0)? sprintf("%.3f", sm/(mk/1e9)) : "n/d" } }' $RES_SE $RES_CL
  } > $R/resumo_opencl.tsv
  { echo -e "N\treps\tT_eliminacao_s(media)\tdesvio"
    awk '
    { for(i=1;i<=NF;i++){ split($i,kv,"="); if(kv[1]=="N") sn=kv[2]; if(kv[1]=="tempo_eliminacao_s") se=kv[2] }
      c[sn]++; s[sn]+=se; q[sn]+=se*se }
    END { for(n in c){ v=q[n]-s[n]*s[n]/c[n]; if(v<0)v=0; printf "%s\t%d\t%.4f\t%.4f\n", n, c[n], s[n]/c[n], (c[n]>1? sqrt(v/(c[n]-1)) : 0) } }' $RES_SE | sort -n
  } > $R/resumo_serial.tsv
  echo; echo "== Resumo OpenCL (media e desvio por configuracao) =="; tabela $R/resumo_opencl.tsv
  echo; echo "== Resumo serial =="; tabela $R/resumo_serial.tsv
  if [ -s $R/openmp_resultados.txt ]; then
    { echo -e "N\tthreads\treps\tT_eliminacao_s(media)\tdesvio\tspeedup_vs_serial"
      awk '
      FNR==NR { for(i=1;i<=NF;i++){ split($i,kv,"="); if(kv[1]=="N") sn=kv[2]; if(kv[1]=="tempo_eliminacao_s") se=kv[2] } sc[sn]++; ss[sn]+=se; next }
      { for(i=1;i<=NF;i++){ split($i,kv,"="); if(kv[1]=="N") n=kv[2]; if(kv[1]=="T") th=kv[2]; if(kv[1]=="tempo_eliminacao_s") e=kv[2] } c[n]++; s[n]+=e; q[n]+=e*e; T[n]=th }
      END { for(n in c){ v=q[n]-s[n]*s[n]/c[n]; if(v<0)v=0; m=s[n]/c[n]; sm=(n in sc)? ss[n]/sc[n] : 0;
            printf "%s\t%s\t%d\t%.4f\t%.4f\t%s\n", n, T[n], c[n], m, (c[n]>1? sqrt(v/(c[n]-1)) : 0), (sm>0? sprintf("%.3f", sm/m) : "n/d") } }' $RES_SE $R/openmp_resultados.txt | sort -n
    } > $R/resumo_openmp.tsv
    echo; echo "== Resumo OpenMP (media e desvio; speedup contra a media do serial) =="; tabela $R/resumo_openmp.tsv
  fi
  if [ -f $R/monitor_gpu.csv ]; then
    echo; echo "== Monitor da GPU (amostras a cada 0,5 s) =="
    awk -F, 'NR>1 { n++; b+=$2; p+=$4; if($2>0){nb++; bb+=$2; pb+=$4}; if($6>mx)mx=$6; if($5>tm)tm=$5 }
      END { if(n>0) printf "amostras=%d  uso medio=%.1f%%  potencia media=%.1f W  clock maximo=%.0f MHz  temp maxima=%.0f C\n", n, b/n, p/n, mx, tm;
            if(nb>0) printf "com GPU ocupada (>0%%): amostras=%d  uso medio=%.1f%%  potencia media=%.1f W\n", nb, bb/nb, pb/nb }' $R/monitor_gpu.csv | tee $R/resumo_monitor.txt
  fi
}

# /usr/bin/time -v se existir (o enunciado pede); sem ele, roda direto e avisa no arquivo
tv() { local out=$1; shift; if [ -x /usr/bin/time ]; then /usr/bin/time -v -o "$out" "$@"; else echo "/usr/bin/time ausente" > "$out"; "$@"; fi; }
tabela() { if command -v column >/dev/null; then column -t -s$'\t' "$1"; else cat "$1"; fi; }

gera() { [ -f dados/m$1.bin ] || ./gerador_matriz $1 dados/m$1.bin > /dev/null; }

run_serial() {   # N reps [rep_inicial] -> deixa dados/inv_serial_N.bin
  local n=$1 reps=$2 r0=${3:-1}
  gera $n
  for r in $(seq $r0 $((r0 + reps - 1))); do
    ./programa_serial $n dados/m$n.bin linha dados/inv_serial_$n.bin $R/logs/serial_N${n}_r$r.stats > $R/logs/serial_N${n}_r$r.txt 2>&1
    echo "serial N=$n rep=$r $(grep tempo_eliminacao_s $R/logs/serial_N${n}_r$r.stats) $(grep tempo_total_s $R/logs/serial_N${n}_r$r.stats)" | tee -a $RES_SE
  done
}

run_omp() {      # N reps -> OpenMP com OMP_T threads (padrao 4), orientacao linha, mesma interface do serial
  local n=$1 reps=$2 T=${OMP_T:-4}
  gera $n
  for r in $(seq 1 $reps); do
    OMP_NUM_THREADS=$T ./programa_openmp $n dados/m$n.bin linha dados/inv_omp_$n.bin $R/logs/omp_N${n}_r$r.stats > $R/logs/omp_N${n}_r$r.txt 2>&1
    echo "openmp T=$T N=$n rep=$r $(grep tempo_eliminacao_s $R/logs/omp_N${n}_r$r.stats) $(grep tempo_total_s $R/logs/omp_N${n}_r$r.stats)" | tee -a $R/openmp_resultados.txt
  done
  rm -f dados/inv_omp_$n.bin
}

ensure_serial() {   # N : completa ate 3 repeticoes do serial (e a inversa para validar) sem repetir as que ja existem
  local n=$1 have need
  have=$(grep -c "^serial N=$n " $RES_SE); need=$((3 - have)); [ $need -lt 0 ] && need=0
  [ $need -eq 0 ] && [ ! -f dados/inv_serial_$n.bin ] && need=1
  [ $need -gt 0 ] && run_serial $n $need $((have + 1))
  return 0
}

run_cl() {       # TAG N reps flags...
  local tag=$1 n=$2 reps=$3; shift 3
  gera $n
  local cmp=""; [ -f dados/inv_serial_$n.bin ] && cmp="--comparar dados/inv_serial_$n.bin"
  for r in $(seq 1 $reps); do
    tv $R/logs/time_${tag}_r$r.txt ./programa_opencl $n dados/m$n.bin --tipo $TIPO "$@" $cmp > $R/logs/cl_${tag}_r$r.txt 2>&1
    local line; line=$(grep '^RESULT' $R/logs/cl_${tag}_r$r.txt)
    local val;  val=$(grep -o 'VALIDACAO.*-> [A-Z]*' $R/logs/cl_${tag}_r$r.txt | grep -o '[A-Z]*$')
    echo "$tag rep=$r valid=${val:-n/d} ${line:-FALHOU (ver $R/logs/cl_${tag}_r$r.txt)}" | tee -a $RES_CL
  done
}


run_picos() {   # picos medidos da GPU (usados como referencia no lugar dos picos da TITAN RTX)
  echo "== Picos medidos da GPU (pico teorico de banda: ${PICO_BW:-96} GB/s)"
  : > $R/logs/pico_gpu.stderr
  # partes A, R e B (exatidao, divisao refinada, banda); depois D (FMA so em double) em separado:
  # na Mesa/rusticl 25.2.8 o kernel FMA em float derruba o compilador (SIGSEGV), entao o pico FP32 nao e' medido
  RUSTICL_ENABLE=$RUSTICL_ENABLE RUSTICL_FEATURES=$RUSTICL_FEATURES ./pico_gpu 200 ${PICO_BW:-96} $TIPO 5 ARB 4096 0 2>> $R/logs/pico_gpu.stderr | tee $R/pico_gpu.txt
  [ ${PIPESTATUS[0]} -ne 0 ] && echo "AVISO: partes A/R/B terminaram com erro (ver $R/logs/pico_gpu.stderr)" | tee -a $R/pico_gpu.txt
  RUSTICL_ENABLE=$RUSTICL_ENABLE RUSTICL_FEATURES=$RUSTICL_FEATURES ./pico_gpu 200 ${PICO_BW:-96} $TIPO 5 D 4096 0 2>> $R/logs/pico_gpu.stderr | tee -a $R/pico_gpu.txt
  [ ${PIPESTATUS[0]} -ne 0 ] && echo "AVISO: parte D (GFLOPS em double) terminou com erro (ver $R/logs/pico_gpu.stderr)" | tee -a $R/pico_gpu.txt
  RUSTICL_ENABLE=$RUSTICL_ENABLE RUSTICL_FEATURES=$RUSTICL_FEATURES ./pico_gpu 200 ${PICO_BW:-96} $TIPO 5 V 4096 0 2>> $R/logs/pico_gpu.stderr | tee -a $R/pico_gpu.txt
  [ ${PIPESTATUS[0]} -ne 0 ] && echo "AVISO: parte V (divergencia) terminou com erro (ver $R/logs/pico_gpu.stderr)" | tee -a $R/pico_gpu.txt
  return 0
}

if [ "$MODO" = "picos" ]; then
  run_picos
  echo; echo "Concluido (modo picos). Saida em $R/pico_gpu.txt"; exit 0
fi

if [ "$MODO" = "otimo" ]; then
  NSO=${NS_OTIMO:-"100 200 400 500 600 700 800 900 1000 1200 1600 2500 4000"}
  [ -n "$GPU_DEV" ] && { echo "vram_usada_antes_MiB=$(( $(cat $GPU_DEV/mem_info_vram_used) / 1048576 ))"; echo "vram_total_MiB=$(( $(cat $GPU_DEV/mem_info_vram_total) / 1048576 ))"; } > $R/ambiente/vram_baseline.txt
  echo "== O1. Serial: completa 3 repeticoes por N (inclui N novos) e gera as inversas para validar"
  [ "${PULAR_SERIAL:-0}" = 1 ] || for n in $NSO ${SERIAL_EXTRA:-$N_BASE}; do ensure_serial $n; done
  [ -f dados/inv_serial_300.bin ] || run_serial 300 1 $(( $(grep -c "^serial N=300 " $RES_SE) + 1 ))
  echo "== O2. Validacao das variantes com --loc 2 (N=300)"
  for cst in 0 1; do for corte in 0 1; do
    run_cl "val_c1l2k${cst}x${corte}" 300 1 --coal 1 --loc 2 --cst $cst --corte $corte --local 256
  done; done
  echo "== O3. Escada, passos novos (N=$N_BASE, local 256, $REPS repeticoes)"
  run_cl V2k1_local_k1 $N_BASE $REPS --coal 1 --loc 2 --cst 0 --corte 0 --local 256
  run_cl V5_final      $N_BASE $REPS --coal 1 --loc 2 --cst 0 --corte 1 --local 256
  echo "== O4. Variacao do local size (config: $BEST)"
  [ "${PULAR_LOCAL:-0}" = 1 ] || for L in 32 64 128 256 512; do run_cl "local_L$L" $N_BASE $REPS $BEST --local $L; done
  echo "== O5. Controle: local size com --loc 0, 1 e 2 (N=${N_CTL:-2500}, coal 1, corte 1)"
  [ "${PULAR_CTL:-0}" = 1 ] || for loc in 0 1 2; do for L in 32 64 128 256 512; do
    run_cl "ctl_loc${loc}_L$L" ${N_CTL:-2500} $REPS --coal 1 --loc $loc --cst 0 --corte 1 --local $L
  done; done
  echo "== O6. Varredura de N (config: $BEST, local 256)"
  [ "${PULAR_N:-0}" = 1 ] || { for n in $NSO; do run_cl "n_N$n" $n $REPS $BEST --local 256; done; run_cl "n_N$N_BASE" $N_BASE $REPS $BEST --local 256; }
  echo "== O7. OpenMP (${OMP_T:-4} threads), opcional: so roda se programa_openmp.c estiver nesta pasta"
  if [ -x ./programa_openmp ]; then
    for n in $NSO $N_BASE; do run_omp $n 3; done
  else echo "OpenMP: etapa pulada (opcional); a comparacao reaproveita os numeros do Trabalho 2"; fi
  echo "== O8. /usr/bin/time -v e monitoramento da GPU (N=$N_BASE, config: $BEST), com 3 s ociosos antes e depois"
  monitor_start $R/monitor_gpu.csv
  RT_PID=""; if command -v radeontop >/dev/null; then radeontop -b 01 -d $R/radeontop.txt -t 2 -l 100000 >/dev/null 2>&1 & RT_PID=$!; fi
  sleep 3
  tv $R/logs/time_opencl_N$N_BASE.txt ./programa_opencl $N_BASE dados/m$N_BASE.bin --tipo $TIPO $BEST --local 256 > $R/logs/cl_monitorada.txt 2>&1
  sleep 3
  if [ -n "$RT_PID" ]; then kill $RT_PID 2>/dev/null; wait $RT_PID 2>/dev/null; fi
  monitor_stop
  echo "monitor: $(wc -l < $R/monitor_gpu.csv 2>/dev/null) amostras; radeontop: $([ -s $R/radeontop.txt ] && echo sim || echo nao)"
  echo "== O9. Estatisticas dos shaders (tentativa com AMD_DEBUG=cs; sai vazio se o driver nao suportar)"
  AMD_DEBUG=cs ./programa_opencl 300 dados/m300.bin --tipo $TIPO $BEST --local 256 > /dev/null 2> $R/logs/shader_dump.txt || true
  grep -i -E "vgpr|sgpr|lds|scratch|waves|occupancy" $R/logs/shader_dump.txt > $R/shader_stats.txt 2>/dev/null || true
  echo "shader_stats: $(wc -l < $R/shader_stats.txt) linhas"
  echo "== O10. Picos medidos da GPU e divergencia"
  run_picos
  resumo
  # um unico arquivo de texto com tudo (para enviar/arquivar): tabelas, brutos, picos, ambiente e os tempos do /usr/bin/time -v
  { for f in $R/*.txt $R/*.tsv $R/ambiente/pcie_link.txt $R/ambiente/vram_baseline.txt; do
      [ -f "$f" ] || continue; [ "$(basename $f)" = clinfo.txt ] && continue
      echo "##### $f"; cat "$f"; done
    grep -H -E "Command being timed|User time|System time|Elapsed|Maximum resident" $R/logs/time_*.txt; } > $R/resumo_otimo.txt 2>/dev/null
  echo; echo "Concluido (modo otimo). Resultados em $R/ ; arquivo unico: $R/resumo_otimo.txt"; exit 0
fi

if [ "$MODO" = "rapido" ]; then
  echo "== 3. Validacao rapida (N=300, todas as variantes e local sizes)"
  run_serial 300 1
  for coal in 0 1; do for loc in 0 1 2; do for cst in 0 1; do for corte in 0 1; do
    run_cl "val_c${coal}l${loc}k${cst}x${corte}" 300 1 --coal $coal --loc $loc --cst $cst --corte $corte --local 256
  done; done; done; done
  for L in 32 64 128 256 512; do run_cl "val_L$L" 300 1 $BEST --local $L; done
  echo "== 4. Mini varredura de N (serial x OpenCL)"
  for n in 100 200 400 800 1600; do run_serial $n 1; run_cl "n_N$n" $n 3 $BEST --local 256; done
  resumo
  echo; echo "Concluido (modo rapido). Resultados em $R/"; exit 0
fi

echo "== 3. Validacao (N=300, 16 variantes)"
run_serial 300 1
for coal in 0 1; do for loc in 0 1 2; do for cst in 0 1; do for corte in 0 1; do
  run_cl "val_c${coal}l${loc}k${cst}x${corte}" 300 1 --coal $coal --loc $loc --cst $cst --corte $corte --local 256
done; done; done; done

echo "== 4. Serial de referencia (N=$N_BASE; precisa de >= 200 s)"
run_serial $N_BASE ${REPS_SERIAL:-1}
tv $R/logs/time_serial_N$N_BASE.txt ./programa_serial $N_BASE dados/m$N_BASE.bin linha > /dev/null 2>&1

echo "== 5. Escada de otimizacoes (N=$N_BASE, local 256, $REPS repeticoes)"
run_cl V0_ingenua      $N_BASE $REPS --coal 0 --loc 0 --cst 0 --corte 0 --local 256
run_cl V1_coalescencia $N_BASE $REPS --coal 1 --loc 0 --cst 0 --corte 0 --local 256
run_cl V2_local        $N_BASE $REPS --coal 1 --loc 1 --cst 0 --corte 0 --local 256
run_cl V3_constante    $N_BASE $REPS --coal 1 --loc 0 --cst 1 --corte 0 --local 256
run_cl V3b_local_const $N_BASE $REPS --coal 1 --loc 1 --cst 1 --corte 0 --local 256
run_cl V4_corte        $N_BASE $REPS --coal 1 --loc 1 --cst 0 --corte 1 --local 256
run_cl V2k1_local_k1   $N_BASE $REPS --coal 1 --loc 2 --cst 0 --corte 0 --local 256
run_cl V5_final         $N_BASE $REPS --coal 1 --loc 2 --cst 0 --corte 1 --local 256

echo "== 6. Variacao do local size (config: $BEST)"
for L in 32 64 128 256 512; do run_cl "local_L$L" $N_BASE $REPS $BEST --local $L; done

echo "== 7. Varredura de N (crossover): serial x OpenCL (config: $BEST, local 256)"
for n in $NS; do
  run_serial $n $([ $n -le 1600 ] && echo 3 || echo 1)
  run_cl "n_N$n" $n $REPS $BEST --local 256
  [ $n -ge 2500 ] && rm -f dados/inv_serial_$n.bin
done
run_cl "n_N$N_BASE" $N_BASE $REPS $BEST --local 256

echo "== 8. /usr/bin/time -v e monitoramento da GPU (N=$N_BASE, config: $BEST)"
monitor_start $R/monitor_gpu.csv
tv $R/logs/time_opencl_N$N_BASE.txt ./programa_opencl $N_BASE dados/m$N_BASE.bin --tipo $TIPO $BEST --local 256 > $R/logs/cl_monitorada.txt 2>&1
monitor_stop
echo "monitor: $(wc -l < $R/monitor_gpu.csv 2>/dev/null) amostras em $R/monitor_gpu.csv"

echo "== 9. Picos medidos da GPU"
run_picos

resumo
echo; echo "Concluido (modo completo). Envie a pasta $R/ para a analise."
