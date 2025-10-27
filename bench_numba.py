# bench_numba_vs_omp.py
import os
import re
import subprocess
import matplotlib.pyplot as plt

# ===== Config =====
THREADS = [1, 2, 4, 8]          # ajusta según tu máquina
LIMIT   = 400_000_000
PYTHON  = "python"                  # o "python3"
NUMBA_SCRIPT = "primes_numba.py"    # tu script de Numba
OMP_EXE = "./primes_omp"            # binario C++ OpenMP compilado

# ===== Regex de parseo =====
RE_TIME   = re.compile(r"Tiempo:\s*([0-9.]+)")                 # Numba
RE_COUNT  = re.compile(r"Primos encontrados:\s*([0-9]+)")      # Numba

# Bloques repetidos del C++:
# === static, chunk=1 ===
# Primos encontrados: 2038074743
# Tiempo: 12.3456 segundos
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

# ===== Benchmark loop =====
for th in THREADS:
    print(f"\n>>> Hilos = {th}")

    # --- Numba ---
    print(f"Corriendo Numba con {th} hilos...")
    cmd_numba = [PYTHON, NUMBA_SCRIPT, "--limit", str(LIMIT), "--threads", str(th)]
    proc = subprocess.run(cmd_numba, capture_output=True, text=True)
    out = proc.stdout
    if proc.returncode != 0 or not out:
        raise RuntimeError(f"Error al ejecutar Numba:\nSTDOUT:\n{out}\nSTDERR:\n{proc.stderr}")

    m_t = RE_TIME.search(out)
    m_c = RE_COUNT.search(out)
    if not m_t or not m_c:
        raise RuntimeError(f"No se pudo leer salida Numba:\n{out}")

    t_numba = float(m_t.group(1))
    c_numba = int(m_c.group(1))
    numba_times.append(t_numba)
    numba_counts.append(c_numba)
    print(f"  Numba => tiempo {t_numba:.3f}s, primos {c_numba}")

    # --- OpenMP (vía OMP_NUM_THREADS) ---
    print(f"Corriendo OpenMP con {th} hilos (todas las políticas)...")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(th)
    proc2 = subprocess.run([OMP_EXE], capture_output=True, text=True, env=env)
    out2 = proc2.stdout
    if proc2.returncode != 0 or not out2:
        raise RuntimeError(f"Error al ejecutar OpenMP:\nSTDOUT:\n{out2}\nSTDERR:\n{proc2.stderr}")

    blocks = RE_OMP_BLOCKS.findall(out2)
    if not blocks:
        raise RuntimeError(f"No se pudieron parsear bloques OMP en:\n{out2}")

    # Mapeamos lo encontrado por nombre para no depender del orden exacto de print
    found = {name: (int(cnt), float(t)) for (name, cnt, t) in blocks}

    # Aseguramos registrar en el orden esperado y detectar faltantes
    for sched in SCHEDULE_ORDER:
        if sched not in found:
            raise RuntimeError(f"El ejecutable OMP no imprimió resultados para '{sched}'.\nSalida:\n{out2}")
        cnt, tt = found[sched]
        omp_times[sched].append(tt)
        omp_counts[sched].append(cnt)
        print(f"  OMP [{sched}] => tiempo {tt:.3f}s, primos {cnt}")

    # Sanidad: chequear consistencia de conteo entre Numba y OMP (mismo límite)
    mismatches = [
        (sched, omp_counts[sched][-1]) for sched in SCHEDULE_ORDER if omp_counts[sched][-1] != c_numba
    ]
    if mismatches:
        detalle = ", ".join([f"{s}:{v}" for s, v in mismatches])
        print(f"⚠️  Conteos distintos a Numba (Numba={c_numba}). OMP => {detalle}")

# ====== Gráfico ======
plt.figure(figsize=(9, 6))

# Línea Numba
plt.plot(THREADS, numba_times, marker="o", linewidth=2, label="Numba (parallel)")

# Líneas OMP por schedule
for sched in SCHEDULE_ORDER:
    plt.plot(THREADS, omp_times[sched], marker="o", linestyle="--", label=f"OMP {sched}")

plt.xlabel("Número de hilos (threads)")
plt.ylabel("Tiempo (s)")
plt.title(f"Tiempo vs #threads — Numba vs OpenMP (limit={LIMIT:,})")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(title="Implementación / Schedule", fontsize=9)
plt.tight_layout()
plt.savefig("tiempos_numba_vs_omp.png", dpi=150)

print("\n✅ Gráfico generado: tiempos_numba_vs_omp.png")