#include "direction_field.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

// Reverse one all-quad subdivision level. Across a shared edge, the two
// incident faces must agree on the roles of both vertices (corner, midpoint
// or center). This determines the neighboring face's center uniquely.
extern "C" BREMESH_FIELD_API int bremesh_coarsen_quads(
    const float* xyz, int vertex_count, const int* vertices, const int* edges,
    int edge_count, int faces, int* out) noexcept {
    try {
        if (!xyz || !vertices || !edges || !out || vertex_count <= 0 || edge_count <= 0 ||
            faces <= 0 || faces % 4 || faces > 0x1fffffff) return 0;
        const int loops = faces * 4;
        std::vector<int> first(edge_count, -1), mate(loops, -1), degree(vertex_count);
        std::vector<char> boundary(vertex_count);
        auto next = [](int loop) { return (loop & ~3) + ((loop + 1) & 3); };
        for (int i = 0; i < loops; ++i) {
            int edge = edges[i], v = vertices[i];
            if (edge < 0 || edge >= edge_count || v < 0 || v >= vertex_count) return 0;
            ++degree[v];
            int j = first[edge];
            if (j < 0) first[edge] = i;
            else {
                if (mate[j] >= 0 || vertices[next(j)] != v || vertices[next(i)] != vertices[j]) return 0;
                mate[i] = j;
                mate[j] = i;
            }
        }
        for (int i = 0; i < loops; ++i)
            if (mate[i] < 0) boundary[vertices[i]] = boundary[vertices[next(i)]] = true;

        std::vector<signed char> centers(faces, -1);
        std::vector<int> queue;
        for (int seed = 0; seed < faces; ++seed) {
            if (centers[seed] >= 0) continue;
            bool valid = false;
            for (int guess = 0; guess < 4 && !valid; ++guess) {
                queue.assign(1, seed);
                centers[seed] = guess;
                valid = true;
                for (size_t pos = 0; valid && pos < queue.size(); ++pos) {
                    int f = queue[pos], center = centers[f];
                    for (int k = 0; k < 4; ++k) {
                        int i = 4*f+k, v = vertices[i], role = (k-center+4) & 3;
                        if ((role == 0 && (boundary[v] || degree[v] != 4)) ||
                            ((role & 1) && degree[v] != (boundary[v] ? 2 : 4))) {
                            valid = false;
                            break;
                        }
                        int j = mate[i];
                        if (j < 0) continue;
                        // The neighbor traverses this edge in reverse order.
                        int expected = ((j & 3) + 1 + role) & 3;
                        if (centers[j/4] < 0) {
                            centers[j/4] = static_cast<signed char>(expected);
                            queue.push_back(j/4);
                        } else if (centers[j/4] != expected) {
                            valid = false;
                            break;
                        }
                    }
                }
                if (!valid) for (int f : queue) centers[f] = -1;
            }
            if (!valid) return 0;
        }
        double span = 0;
        for (int axis = 0; axis < 3; ++axis) {
            double low = std::numeric_limits<double>::infinity(), high = -low;
            for (int v = 0; v < vertex_count; ++v) {
                double x = xyz[3LL*v + axis];
                low = std::min(low, x);
                high = std::max(high, x);
            }
            span = std::max(span, high-low);
        }
        std::vector<char> emitted(vertex_count);
        int count = 0;
        for (int f = 0; f < faces; ++f) {
            int center = vertices[4*f+centers[f]];
            if (emitted[center]) continue;
            emitted[center] = true;
            std::array<int, 4> corners, mids;
            int current = f;
            for (int k = 0; k < 4; ++k) {
                int c = centers[current], base = 4*current;
                corners[k] = vertices[base + ((c+2)&3)];
                int edge = base + ((c+3)&3);
                mids[k] = vertices[edge];
                if (mate[edge] < 0) return 0;
                current = mate[edge]/4;
            }
            if (current != f || count >= faces/4) return 0;
            // A curved edge must stay close to its chord. Allow unequal sample
            // spacing near extraordinary vertices, with an absolute error cap.
            double largest_edge2 = 0, error2 = 0, chord_error2 = 0;
            auto coord = [&](int v, int axis) { return double(xyz[3LL*v + axis]); };
            std::array<double, 3> diagonal_a, diagonal_b;
            for (int axis = 0; axis < 3; ++axis) {
                diagonal_a[axis] = coord(corners[2], axis) - coord(corners[0], axis);
                diagonal_b[axis] = coord(corners[3], axis) - coord(corners[1], axis);
            }
            double normal2 = 0, height = 0;
            for (int axis = 0; axis < 3; ++axis) {
                int a = (axis+1)%3, b = (axis+2)%3;
                double normal = diagonal_a[a]*diagonal_b[b] - diagonal_a[b]*diagonal_b[a];
                normal2 += normal*normal;
                height += normal*(coord(center, axis) - .5*(coord(corners[0], axis)+coord(corners[2], axis)));
            }
            for (int k = 0; k < 4; ++k) {
                double edge2 = 0, mid2 = 0, center2 = 0, along = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    double a = coord(corners[k], axis), b = coord(corners[(k+1)&3], axis);
                    double edge = a-b, mid = coord(mids[k], axis) - .5*(a+b);
                    double dev = coord(center, axis) - .5*(a+coord(corners[(k+2)&3], axis));
                    edge2 += edge*edge;
                    mid2 += mid*mid;
                    along += mid*edge;
                    center2 += dev*dev;
                }
                largest_edge2 = std::max(largest_edge2, edge2);
                error2 = std::max({error2, mid2, center2});
                if (edge2 == 0 || std::abs(along) > .5*edge2) return 0;
                chord_error2 = std::max(chord_error2, mid2 - along*along/edge2);
            }
            if (error2 > .15*.15*largest_edge2 || error2 > .0002*.0002*span*span ||
                chord_error2 > .025*.025*largest_edge2 || normal2 == 0 ||
                height*height > .025*.025*largest_edge2*normal2) return 0;
            std::copy(corners.begin(), corners.end(), out + 4*count++);
        }
        return count == faces/4 ? count : 0;
    } catch (...) {
        return 0;
    }
}
