# plot_speedup_efficiency.py

import os
import re
import subprocess
import matplotlib.pyplot as plt
import numpy as np

# ===== Config =====

THREADS = [1, 2, 4, 8, 16] # Ajusta a los hilos de tu máquina
LIMIT   = 400_000_000       
PYTHON  = "python3"        
NUMBA_SCRIPT = "primes_numba.py"    # el script de Numba
OMP_EXE = "./primes_omp"            # binario C++ OpenMP compilado

# (En Windows, el ejecutable podría ser "primes_omp.exe")
if os.name == 'nt' and not OMP_EXE.endswith('.exe'):
    OMP_EXE += '.exe'

# ===== Regex de parseo =====
RE_TIME   = re.compile(r"Tiempo:\s*([0-9.]+)")                 # Numba
RE_COUNT  = re.compile(r"Primos encontrados:\s*([0-9]+)")      # Numba

RE_OMP_BLOCKS = re.compile(
    r"===\s*(.+?)\s*===\s*Primos encontrados:\s*([0-9]+)\s*Tiempo:\s*([0-9.]+)\s*segundos",
    re.DOTALL
)

# Para mantener el orden de impresión del C++
SCHEDULE_ORDER = [
    "static, chunk=1",
    "static, chunk=1000",
    "dynamic, chunk=1",
    "dynamic, chunk=1000",
    "guided, chunk=1",
    "guided, chunk=1000",
]

# ===== Acumuladores =====
numba_times = []
numba_counts = []
omp_times = {name: [] for name in SCHEDULE_ORDER}
omp_counts = {name: [] for name in SCHEDULE_ORDER}

print(f"Iniciando benchmark para Speedup y Eficiencia (Límite={LIMIT:,})...")

# ===== Benchmark loop =====
for th in THREADS:
    print(f"\n>>> Hilos = {th}")

    # Definimos el entorno para AMBOS subprocesos aquí
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(th)
    env["NUMBA_NUM_THREADS"] = str(th) # Esto forza a Numba

    # --- Numba ---
    print(f"Corriendo Numba con {th} hilos...")
    cmd_numba = [PYTHON, NUMBA_SCRIPT, "--limit", str(LIMIT), "--threads", str(th)]
    
    try:
        proc = subprocess.run(cmd_numba, capture_output=True, text=True, env=env, check=True)
        out = proc.stdout
        
        m_t = RE_TIME.search(out)
        m_c = RE_COUNT.search(out)
        
        if not m_t or not m_c:
            print(f"No se pudo leer salida Numba:\n{out}")
            numba_times.append(np.nan)
            numba_counts.append(0)
        else:
            t_numba = float(m_t.group(1))
            c_numba = int(m_c.group(1))
            numba_times.append(t_numba)
            numba_counts.append(c_numba)
            print(f"  Numba => tiempo {t_numba:.3f}s, primos {c_numba}")
            
    except subprocess.CalledProcessError as e:
        print(f"Error al ejecutar Numba:\nSTDOUT:\n{e.stdout}\nSTDERR:\n{e.stderr}")
        numba_times.append(np.nan)
        numba_counts.append(0)


    # --- OpenMP ---
    print(f"Corriendo OpenMP con {th} hilos (todas las políticas)...")
    cmd_omp = [OMP_EXE, str(LIMIT)]
    
    try:
        proc2 = subprocess.run(cmd_omp, capture_output=True, text=True, env=env, check=True)
        out2 = proc2.stdout
        
        blocks = RE_OMP_BLOCKS.findall(out2)
        if not blocks:
            print(f"No se pudieron parsear bloques OMP en:\n{out2}")
            raise Exception("Parseo OMP fallido")

        found = {name: (int(cnt), float(t)) for (name, cnt, t) in blocks}

        for sched in SCHEDULE_ORDER:
            if sched not in found:
                print(f"El ejecutable OMP no imprimió resultados para '{sched}'.\nSalida:\n{out2}")
                omp_times[sched].append(np.nan)
                omp_counts[sched].append(0)
            else:
                cnt, tt = found[sched]
                omp_times[sched].append(tt)
                omp_counts[sched].append(cnt)
                print(f"  OMP [{sched}] => tiempo {tt:.3f}s, primos {cnt}")

    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        if isinstance(e, FileNotFoundError):
             print(f"Error: No se encontró el ejecutable '{OMP_EXE}'. ¿Compilaste el C++?")
        else:
             print(f"Error al ejecutar OpenMP:\nSTDOUT:\n{e.stdout}\nSTDERR:\n{e.stderr}")
        
        # Llenar con NaNs si falla
        for sched in SCHEDULE_ORDER:
            omp_times[sched].append(np.nan)
            omp_counts[sched].append(0)
        continue 

print("\nBenchmark finalizado. Calculando Speedup y Eficiencia...")

# ===== Cálculos (Speedup y Eficiencia) =====
p = np.array(THREADS)

# Filtramos NaNs (tiempos fallidos) antes de calcular
valid_numba_times = np.array(numba_times)
valid_numba_times[np.isnan(valid_numba_times)] = np.inf # Evitar división por cero
ts_numba = numba_times[0] if len(numba_times) > 0 and not np.isnan(numba_times[0]) else 1.0
speedup_numba = ts_numba / valid_numba_times

# Hacemos lo mismo para OMP
speedup_omp = {}
ts_omp = {}
for sched in SCHEDULE_ORDER:
    ts_omp[sched] = omp_times[sched][0] if len(omp_times[sched]) > 0 and not np.isnan(omp_times[sched][0]) else 1.0
    valid_omp_times = np.array(omp_times[sched])
    valid_omp_times[np.isnan(valid_omp_times)] = np.inf
    speedup_omp[sched] = ts_omp[sched] / valid_omp_times

# Eficiencia = Speedup / p
efficiency_numba = speedup_numba / p
efficiency_omp = {
    sched: speedup_omp[sched] / p for sched in SCHEDULE_ORDER
}

# ===== Gráficos (Speedup y Eficiencia) =====
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)

# --- Gráfico 1: Speedup ---
ax1.set_title(f"Speedup vs #threads (limit={LIMIT:,})")
ax1.set_ylabel("Speedup ($S_p = T_s / T_p$)")

ax1.plot(p, p, 'k:', linewidth=2, label="Ideal (Lineal)")
ax1.plot(p, speedup_numba, marker="o", linewidth=2.5, label="Numba (parallel)")
for sched in SCHEDULE_ORDER:
    ax1.plot(p, speedup_omp[sched], marker="o", linestyle="--", label=f"OMP {sched}")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(title="Implementación / Schedule", fontsize=9, loc='upper left')
ax1.set_xticks(p)

# --- Gráfico 2: Eficiencia ---
ax2.set_title(f"Eficiencia vs #threads (limit={LIMIT:,})")
ax2.set_ylabel("Eficiencia ($E_p = S_p / p$)")
ax2.set_xlabel("Número de hilos (threads)")

ax2.axhline(1.0, color='k', linestyle=':', linewidth=2, label="Ideal (1.0)")
ax2.plot(p, efficiency_numba, marker="o", linewidth=2.5, label="Numba (parallel)")
for sched in SCHEDULE_ORDER:
    ax2.plot(p, efficiency_omp[sched], marker="o", linestyle="--", label=f"OMP {sched}")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.set_xticks(p)
ax2.set_ylim(bottom=0, top=max(1.1, np.nanmax(speedup_numba / p) * 1.05)) # Ajuste dinámico de ylim

# --- Guardar Figura ---
plt.tight_layout()
plt.savefig("speedup_eficiencia.png", dpi=150)

print(f"\n✅ Gráfico generado: speedup_eficiencia.png")
