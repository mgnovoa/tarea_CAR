#include <iostream> 
#include <chrono> 
#include <omp.h> 
 

bool is_prime(int n) { 
    if (n < 2) return false; 
    if (n == 2) return true; 
    if (n % 2 == 0) return false; 
 

    for (int i = 3; i * i <= n; i += 2) { 
        if (n % i == 0) 
            return false; 
    } 
    return true; 
} 
 

int main() { 
    int limit = 400000000;
    int count = 0; 
 

    struct ScheduleConfig { 
        std::string name; 
        omp_sched_t type; 
        int chunk; 
    }; 
 

    ScheduleConfig configs[] = { 
        {"static, chunk=1", omp_sched_static, 1}, 
        {"static, chunk=1000", omp_sched_static, 1000}, 
        {"dynamic, chunk=1", omp_sched_dynamic, 1}, 
        {"dynamic, chunk=1000", omp_sched_dynamic, 1000}, 
        {"guided, chunk=1", omp_sched_guided, 1}, 
        {"guided, chunk=1000", omp_sched_guided, 1000} 
    }; 
 

    for (auto cfg : configs) { 
        count = 0; 
        omp_set_schedule(cfg.type, cfg.chunk); 
 

        // Iniciar medición de tiempo 
        auto start = std::chrono::high_resolution_clock::now(); 
 

        #pragma omp parallel for schedule(runtime) reduction(+:count) 
        for (int n = 2; n < limit; n++) { 
            if (is_prime(n)) 
                count++; 
        } 
 

        // Terminar medición de tiempo 
        auto end = std::chrono::high_resolution_clock::now(); 
        std::chrono::duration<double> duration = end - start; 
 

        // Imprimir resultados 
        std::cout << "=== " << cfg.name << " ===" << std::endl; 
        std::cout << "Primos encontrados: " << count << std::endl; 
        std::cout << "Tiempo: " << duration.count() << " segundos" << std::endl; 
        std::cout << "---------------------------" << std::endl; 
    } 
 

    return 0; 
} 
