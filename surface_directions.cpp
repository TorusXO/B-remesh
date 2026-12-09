#include "direction_field.h"
#include "mesh.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

// Frames and boundary conditions for B-remesh's triangle-pairing path.
std::vector<QVector3D> surfaceDirections(const SurfaceMesh &mesh) {
    const int count = int(mesh.faces.size());
    std::vector<QVector3D> u(count), v(count);
    std::vector<double> angles(count), transport;
    std::vector<std::complex<double>> anchors(count);
    std::vector<unsigned char> fixed(count);
    std::vector<int> pairs;
    for (int i = 0; i < count; ++i) {
        const auto &corners = mesh.faces[i].corners;
        if (corners.size() != 3)
            continue;
        const auto &p = mesh.vertices[corners[0].vertex];
        u[i] = (mesh.vertices[corners[1].vertex] - p).normalized();
        auto normal =
            QVector3D::crossProduct(u[i], mesh.vertices[corners[2].vertex] - p).normalized();
        v[i] = QVector3D::crossProduct(normal, u[i]);
    }
    auto angle = [&](int face, QVector3D direction) {
        return std::atan2(double(QVector3D::dotProduct(v[face], direction)),
                          double(QVector3D::dotProduct(u[face], direction)));
    };
    for (const auto &[edge, faces] : mesh.incidentFaces) {
        const auto delta = mesh.vertices[edge.second] - mesh.vertices[edge.first];
        if (delta.isNull())
            continue;
        bool smooth = faces.size() == 2 && !mesh.markedCreases.count(edge) &&
                      !mesh.guideEdges.count(edge) && !mesh.materialBorders.count(edge);
        if (smooth) {
            const int a = faces[0], b = faces[1];
            const auto &first = mesh.faces[a];
            const auto &second = mesh.faces[b];
            auto continuous = [&](int vertex) {
                const auto &corner =
                    *std::find_if(first.corners.begin(), first.corners.end(),
                                  [vertex](const Corner &c) { return c.vertex == vertex; });
                return std::find(second.corners.begin(), second.corners.end(), corner) !=
                       second.corners.end();
            };
            if (!v[a].isNull() && !v[b].isNull() && first.context == second.context &&
                continuous(edge.first) && continuous(edge.second)) {
                pairs.push_back(a);
                pairs.push_back(b);
                transport.push_back(angle(a, delta) - angle(b, delta));
                continue;
            }
        }
        for (int f : faces)
            if (!v[f].isNull())
                anchors[f] += std::polar(double(delta.length()), 4 * angle(f, delta));
    }
    for (int i = 0; i < count; ++i) {
        fixed[i] = std::abs(anchors[i]) > 1e-15;
        if (fixed[i])
            angles[i] = std::arg(anchors[i]) * 0.25;
    }
    if (bremesh_solve_field(count, int(transport.size()), pairs.data(), transport.data(),
                            fixed.data(), angles.data()) != 0)
        throw std::runtime_error("Could not solve the triangle direction field.");
    std::vector<QVector3D> result(count);
    for (int i = 0; i < count; ++i)
        result[i] = u[i] * float(std::cos(angles[i])) + v[i] * float(std::sin(angles[i]));
    return result;
}
