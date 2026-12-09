#include "direction_field.h"
#include "third_party/meshoptimizer/meshoptimizer.h"
#include <utility>
#include <vector>

namespace {
class Components {
public:
    explicit Components(size_t vertex_count) : parents(vertex_count, -1) {}

    int root(int vertex)
    {
        int component = vertex;
        while (parents[component] >= 0)
            component = parents[component];
        while (vertex != component) {
            const int next = parents[vertex];
            parents[vertex] = component;
            vertex = next;
        }
        return component;
    }

    void join(int a, int b)
    {
        a = root(a);
        b = root(b);
        if (a == b)
            return;
        if (parents[a] > parents[b])
            std::swap(a, b);
        parents[a] += parents[b];
        parents[b] = a;
    }

private:
    std::vector<int> parents;
};

struct Shell {
    int euler = 0;
    int boundary_loops = 0;
};
}

extern "C" BREMESH_FIELD_API int bremesh_surface_topology(
    int vertex_count, const int* edges, const unsigned char* edge_uses, int edge_count,
    const int* corner_edges, const int* face_starts, int face_count, int* output,
    int* vertex_shells) noexcept
{
    try {
        Components surface(vertex_count), boundary(vertex_count);
        std::vector<unsigned char> boundary_degree(vertex_count);
        std::vector<Shell> shells(vertex_count);
        for (int edge = 0; edge < edge_count; ++edge) {
            const int a = edges[2 * edge], b = edges[2 * edge + 1];
            surface.join(a, b);
            if (edge_uses[edge] == 1) {
                boundary.join(a, b);
                if (++boundary_degree[a] > 2 || ++boundary_degree[b] > 2)
                    return -1;
            }
        }
        for (int vertex = 0; vertex < vertex_count; ++vertex) {
            Shell& shell = shells[surface.root(vertex)];
            ++shell.euler;
            if (boundary_degree[vertex] == 1)
                return -1;
            if (boundary_degree[vertex] == 2 && boundary.root(vertex) == vertex)
                ++shell.boundary_loops;
        }
        for (int edge = 0; edge < edge_count; ++edge)
            --shells[surface.root(edges[2 * edge])].euler;
        for (int face = 0; face < face_count; ++face) {
            const int edge = corner_edges[face_starts[face]];
            ++shells[surface.root(edges[2 * edge])].euler;
        }
        int count = 0;
        for (int vertex = 0; vertex < vertex_count; ++vertex) {
            const int root = surface.root(vertex);
            vertex_shells[vertex] = root;
            if (root != vertex)
                continue;
            output[2 * count] = shells[vertex].euler;
            output[2 * count + 1] = shells[vertex].boundary_loops;
            ++count;
        }
        return count;
    } catch (...) {
        return -1;
    }
}

extern "C" BREMESH_FIELD_API size_t bremesh_simplify_surface(
    unsigned int* triangles, size_t index_count, const float* positions, size_t vertex_count,
    size_t target_index_count, float relative_error) noexcept
{
    try {
        return meshopt_simplify(triangles, triangles, index_count, positions, vertex_count,
                                3 * sizeof(float), target_index_count, relative_error,
                                meshopt_SimplifyRegularize, nullptr);
    } catch (...) {
        return 0;
    }
}
// Join triangle corners across shared edges only. Coincident but disconnected
// vertex fans then acquire independent position indices in the working mesh.
extern "C" BREMESH_FIELD_API int bremesh_split_fans(
    int* faces, int corner_count, const int* edge_order, int* positions) noexcept
{
    try {
        Components fans(corner_count);
        auto next = [](int c) { return c % 3 == 2 ? c - 2 : c + 1; };
        for (int row = 1; row < corner_count; ++row) {
            int a = edge_order[row - 1], b = edge_order[row];
            int an = next(a), bn = next(b);
            if (faces[a] == faces[b] && faces[an] == faces[bn]) {
                fans.join(a, b);
                fans.join(an, bn);
            } else if (faces[a] == faces[bn] && faces[an] == faces[b]) {
                fans.join(a, bn);
                fans.join(an, b);
            }
        }
        std::vector<int> ids(corner_count, -1);
        int count = 0;
        for (int c = 0; c < corner_count; ++c) {
            int& id = ids[fans.root(c)];
            if (id < 0) {
                id = count++;
                positions[id] = faces[c];
            }
            faces[c] = id;
        }
        return count;
    } catch (...) {
        return -1;
    }
}
