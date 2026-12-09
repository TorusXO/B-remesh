#include "mesh.h"
#include <cmath>
#include <optional>

// An exported grid records the original patch ID and its sampled boundary
// chains. Recover a flat cage only when those records still agree with the
// actual mesh. All new positions come from the current file.
std::optional<SurfaceMesh> recoverGrid(const SurfaceMesh &mesh) {
    std::vector<int> parents;
    std::vector<std::vector<int>> chains;
    bool generated = false;
    int parent = -1;
    for (const auto &row : mesh.lines) {
        if (row == "# fr-refined 1")
            generated = true;
        if (row.startsWith("# fr-parent "))
            parent = row.section(' ', -1).toInt();
        if (row.startsWith("f "))
            parents.push_back(parent);
        if (row.startsWith("# fr-edge ")) {
            std::vector<int> path;
            for (const auto &s : row.mid(10).split(' ', Qt::SkipEmptyParts)) {
                bool ok = false;
                int v = s.toInt(&ok) - 1;
                if (!ok || v < 0 || v >= int(mesh.vertices.size()))
                    return {};
                path.push_back(v);
            }
            if (path.size() < 2)
                return {};
            chains.push_back(std::move(path));
        }
    }
    if (!generated || parents.size() != mesh.faces.size() || chains.empty())
        return {};
    SurfaceMesh base;
    base.path = mesh.path;
    base.adaptCount = mesh.adaptCount;
    base.adaptive = mesh.adaptive;
    base.symmetry = mesh.symmetry;
    std::map<int, int> corners;
    auto index = [&](int vertex) {
        auto [it, added] = corners.emplace(vertex, int(corners.size()));
        if (added)
            base.vertices.push_back(mesh.vertices[vertex]);
        return it->second;
    };
    std::set<MeshEdge> retainedCreases, retainedGuides;
    for (auto &chain : chains) {
        int a = chain.front(), b = chain.back();
        auto orig = meshEdge(index(a), index(b));
        QVector3D delta = mesh.vertices[b] - mesh.vertices[a];
        if (delta.lengthSquared() == 0)
            return {};
        int creases = 0, guides = 0;
        for (size_t i = 1; i < chain.size(); ++i) {
            auto segment = meshEdge(chain[i - 1], chain[i]);
            if (!mesh.incidentFaces.count(segment))
                return {};
            if (mesh.markedCreases.count(segment)) {
                ++creases;
                retainedCreases.insert(segment);
            }
            if (mesh.guideEdges.count(segment)) {
                ++guides;
                retainedGuides.insert(segment);
            }
            if (QVector3D::crossProduct(mesh.vertices[chain[i]] - mesh.vertices[a], delta).length() >
                1e-5f * delta.lengthSquared())
                return {};
        }
        if (creases && creases != int(chain.size() - 1))
            return {};
        if (guides && guides != int(chain.size() - 1))
            return {};
        if (creases)
            base.markedCreases.insert(orig);
        if (guides)
            base.guideEdges.insert(orig);
    }
    if (retainedCreases != mesh.markedCreases || retainedGuides != mesh.guideEdges)
        return {};
    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < int(parents.size()); ++i) {
        if (parents[i] < 0)
            return {};
        groups[parents[i]].push_back(i);
    }
    if (groups.size() >= mesh.faces.size())
        return {};
    for (const auto &row : mesh.lines)
        if (row.startsWith("mtllib "))
            base.lines << row;
    for (const auto &[id, group] : groups) {
        const auto &first = mesh.faces[group.front()];
        std::map<int, int> next;
        std::map<int, Corner> values;
        QVector3D origin = mesh.vertices[first.corners[0].vertex];
        auto u = mesh.vertices[first.corners[1].vertex] - origin,
             v = mesh.vertices[first.corners.back().vertex] - origin;
        auto normal = QVector3D::crossProduct(u, v).normalized();
        if (normal.isNull())
            return {};
        for (int f : group) {
            const auto &face = mesh.faces[f];
            if (face.context != first.context || face.material != first.material)
                return {};
            for (int i = 0; i < int(face.corners.size()); ++i) {
                auto c = face.corners[i];
                int b = face.corners[(i + 1) % face.corners.size()].vertex;
                auto d = mesh.vertices[c.vertex] - origin;
                if (std::abs(QVector3D::dotProduct(d, normal)) >
                    1e-5f * std::max({d.length(), u.length(), v.length()}))
                    return {};
                const auto &adj = mesh.incidentFaces.at(meshEdge(c.vertex, b));
                if (adj.size() == 2 && parents[adj[0]] == parents[adj[1]])
                    continue;
                if (!next.emplace(c.vertex, b).second)
                    return {};
                values[c.vertex] = c;
            }
        }
        if (next.empty())
            return {};
        int start = next.begin()->first, current = start;
        MeshFace recovered{{}, first.material, first.context, 0};
        do {
            auto it = next.find(current);
            if (it == next.end())
                return {};
            if (corners.count(current)) {
                Corner c = values.at(current);
                c.vertex = corners.at(current);
                if (c.uv >= 0) {
                    base.uvs.push_back(mesh.uvs[c.uv]);
                    c.uv = int(base.uvs.size() - 1);
                }
                if (c.normal >= 0) {
                    base.normals.push_back(mesh.normals[c.normal]);
                    c.normal = int(base.normals.size() - 1);
                }
                recovered.corners.push_back(c);
            }
            current = it->second;
            next.erase(it);
        } while (current != start);
        if (!next.empty() || recovered.corners.size() != 4)
            return {};
        if (!first.material.isEmpty())
            base.lines << "usemtl " + first.material;
        recovered.line = base.lines.size();
        QStringList tokens{"f"};
        for (const auto &corner : recovered.corners)
            tokens << corner.objToken();
        base.lines << tokens.join(' ');
        for (int i = 0; i < 4; ++i)
            base.incidentFaces[meshEdge(recovered.corners[i].vertex,
                                        recovered.corners[(i + 1) % 4].vertex)]
                .push_back(int(base.faces.size()));
        base.faces.push_back(std::move(recovered));
    }
    for (const auto &[e, group] : base.incidentFaces) {
        if (group.size() == 1)
            base.boundaryEdges.insert(e);
        for (int i : group)
            if (base.faces[i].material != base.faces[group.front()].material)
                base.materialBorders.insert(e);
    }
    return base;
}
