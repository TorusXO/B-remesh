#pragma once

#ifdef _OPENMP
#include <algorithm>
#include <cstdlib>
#include <omp.h>

namespace bremesh {

inline int worker_count(int items, int items_per_worker) {
    const int available = omp_get_num_procs();
    int limit = std::min(available, 8);
    if (const char *value = std::getenv("BREMESH_THREADS")) {
        char *end;
        const long count = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && count > 0)
            limit = static_cast<int>(std::min(count, static_cast<long>(available)));
    }
    return std::max(1, std::min(limit, items / items_per_worker));
}

}
#endif
