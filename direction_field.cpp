#include "direction_field.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
// xremeshlib 1.4.1.3852 uses a single-precision pi/2 promoted to double.
constexpr double quarterTurn = 1.5707963705062866;
constexpr double turnsPerRadian = 0.6366197546520227;
using Values = std::vector<double>;

int solve(int count, int edges, const int *pairs, const double *transport,
          const unsigned char *fixed, double *angles) {
    if (count <= 0 || edges < 0 || !fixed || !angles || (edges && (!pairs || !transport)))
        return 1;
    for (int i = 0; i < count; ++i)
        if (!std::isfinite(angles[i]))
            return 1;

    std::vector<int> degree(count), parent(count);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (int e = 0; e < edges; ++e) {
        int a = pairs[2 * e], b = pairs[2 * e + 1];
        if (a < 0 || a >= count || b < 0 || b >= count || a == b || !std::isfinite(transport[e]))
            return 1;
        parent[root(b)] = root(a);
        ++degree[a];
        ++degree[b];
    }
    std::vector<unsigned char> pinned(fixed, fixed + count), anchored(count);
    for (int i = 0; i < count; ++i)
        if (pinned[i])
            anchored[root(i)] = 1;
    for (int i = 0; i < count; ++i) {
        int component = root(i);
        if (!anchored[component]) {
            pinned[i] = 1;
            anchored[component] = 1;
        }
    }

    // Each edge contributes [1,-1;-1,1]. Fixed neighbors move to the RHS.
    // This is the unit-weight branch of xremeshlib 0x1807a48f0. The negative
    // off-diagonal is visible in xmm8 in the DLL, lost in the Ghidra C output.
    auto multiply = [&](const Values &x, Values &out) {
        for (int i = 0; i < count; ++i)
            out[i] = pinned[i] ? 0.0 : degree[i] * x[i];
        for (int e = 0; e < edges; ++e) {
            int a = pairs[2 * e], b = pairs[2 * e + 1];
            if (!pinned[a] && !pinned[b]) {
                out[a] -= x[b];
                out[b] -= x[a];
            }
        }
    };
    auto dot = [](const Values &a, const Values &b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
    };
    Values x(angles, angles + count), rhs(count), residual(count), step(count), product(count);
    Values jumps(edges);
    // B-remesh uses alternating jump selection and conjugate gradients.
    for (int pass = 0; pass < 8; ++pass) {
        std::fill(rhs.begin(), rhs.end(), 0.0);
        bool changed = false;
        for (int e = 0; e < edges; ++e) {
            int a = pairs[2 * e], b = pairs[2 * e + 1];
            // Recovered jump selection rounds ties away from zero.
            double jump = std::round((x[b] - x[a] + transport[e]) * turnsPerRadian);
            changed |= jump != jumps[e];
            jumps[e] = jump;
            double difference = transport[e] - jump * quarterTurn;
            if (!pinned[a])
                rhs[a] += difference + (pinned[b] ? x[b] : 0.0);
            if (!pinned[b])
                rhs[b] += -difference + (pinned[a] ? x[a] : 0.0);
        }
        if (pass && !changed)
            break;
        multiply(x, product);
        for (int i = 0; i < count; ++i)
            residual[i] = rhs[i] - product[i];
        step = residual;
        double squared = dot(residual, residual);
        double tolerance = 1e-18 * std::max(1.0, squared);
        for (int iteration = 0; squared > tolerance; ++iteration) {
            if (iteration >= std::min(count + 8, 4096))
                return 2;
            multiply(step, product);
            double curvature = dot(step, product);
            if (!(curvature > 0))
                return 2;
            double alpha = squared / curvature;
            for (int i = 0; i < count; ++i) {
                x[i] += alpha * step[i];
                residual[i] -= alpha * product[i];
            }
            double next = dot(residual, residual);
            if (!std::isfinite(next))
                return 2;
            for (int i = 0; i < count; ++i)
                step[i] = residual[i] + (next / squared) * step[i];
            squared = next;
        }
    }
    std::copy(x.begin(), x.end(), angles);
    return 0;
}
} // namespace
int bremesh_solve_field(int count, int edges, const int *pairs, const double *transport,
                        const unsigned char *fixed, double *angles) noexcept {
    try {
        return solve(count, edges, pairs, transport, fixed, angles);
    } catch (...) {
        return 3;
    }
}
