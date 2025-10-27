import time
import argparse
from numba import njit, prange, set_num_threads

@njit(cache=True)
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True

@njit(parallel=True, cache=True)
def count_primes_numba(limit: int) -> int:
    c = 0
    for n in prange(2, limit):   # EXACTO como el C++ (2..limit-1)
        if is_prime(n):
            c += 1
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=400_000_000)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    # warm-up (no contar compilación)
    is_prime(17)
    set_num_threads(max(1, args.threads))
    count_primes_numba(10_000)

    t0 = time.perf_counter()
    cnt = count_primes_numba(args.limit)
    t1 = time.perf_counter()

    print("=== Versión Numba (paralela) ===")
    print(f"Rango: 2 a {args.limit}")
    print(f"Hilos: {args.threads}")
    print(f"Primos encontrados: {cnt}")
    print(f"Tiempo: {t1 - t0:.6f} segundos")

if __name__ == "__main__":
    main()