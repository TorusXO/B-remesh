#include "mesh.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace {
using Vec = QVector3D;
using Ring = std::array<int, 4>;
struct Patch {
    int parent;
    Ring vertices;
    std::array<Vec, 4> uv, normal;
    bool hasUV, hasNormal;
};
struct Sets {
    std::vector<int> parent;
    int add() {
        int i = parent.size();
        parent.push_back(i);
        return i;
    }
    int root(int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    void join(int a, int b) { parent[root(a)] = root(b); }
};

Vec sample(const std::array<Vec, 4> &v, float u, float t) {
    return (1 - t) * ((1 - u) * v[0] + u * v[1]) + t * ((1 - u) * v[3] + u * v[2]);
}
QString point(const QString &prefix, Vec v) {
    return prefix + " " + QString::number(v.x(), 'g', 9) + " " + QString::number(v.y(), 'g', 9) + " " +
           QString::number(v.z(), 'g', 9);
}

struct Strip {
    double weight = 0;
    int edges = 0, cuts = 1;
};
// Opposite edges of every quad must have equal segment counts. All incidents
// share each edge's samples, including UV seams and nonmanifold boundaries.
void sizeStrips(std::vector<Strip> &strips, const std::vector<MeshEdge> &axes, int target) {
    double sum = 0;
    for (const auto &[a, b] : axes)
        sum += strips[a].weight * strips[b].weight;
    const double scale = std::sqrt(target / std::max(sum, 1e-30));
    std::vector<double> ideal;
    for (auto &s : strips) {
        ideal.push_back(std::clamp(s.weight * scale, 1., double(target)));
        s.cuts = int(std::round(ideal.back()));
    }
    std::map<MeshEdge, int> pairs;
    for (auto [a, b] : axes)
        ++pairs[meshEdge(a, b)];
    auto count = [&]() {
        long long total = 0;
        for (const auto &[ab, n] : pairs)
            total += 1LL * n * strips[ab.first].cuts * strips[ab.second].cuts;
        return total;
    };
    std::vector<std::vector<std::pair<int, int>>> neighbors(strips.size());
    for (const auto &[ab, n] : pairs) {
        neighbors[ab.first].push_back({ab.second, n});
        if (ab.first != ab.second)
            neighbors[ab.second].push_back({ab.first, n});
    }
    auto bestCut = [&](int i, long long total) {
        long long linear = 0, square = 0;
        for (auto [j, n] : neighbors[i]) {
            if (i == j)
                square += n;
            else
                linear += 1LL * n * strips[j].cuts;
        }
        int old = strips[i].cuts;
        long long rest = total - linear * old - square * old * old;
        double delta = std::max(0., double(target - rest));
        double x =
            square
                ? 2 * delta / (linear + std::sqrt(double(linear) * linear + 4. * square * delta) + 1e-30)
                : delta / linear;
        int lo = std::max(1, int(std::floor(x)));
        auto value = [&](int k) { return rest + linear * k + square * k * k; };
        int best = std::abs(value(lo) - target) <= std::abs(value(lo + 1) - target) ? lo : lo + 1;
        return std::make_pair(best, value(best));
    };
    long long total = count();
    for (int pass = 0; pass < 3 && total != target; ++pass)
        for (int i = 0; i < int(strips.size()) && total != target; ++i) {
            auto [cuts, newTotal] = bestCut(i, total);
            if (std::abs(newTotal - target) < std::abs(total - target)) {
                strips[i].cuts = cuts;
                total = newTotal;
            }
        }
    // Around painted regions, adding a strip on one side and removing one
    // elsewhere can meet the budget even when either change alone overshoots.
    if (strips.size() > 3 && strips.size() <= 128 && total != target) {
        auto best = strips;
        auto bestError = std::abs(total - target);
        double bestDistortion = 1e100;
        for (int i = 0; i < int(strips.size()); ++i) {
            const int original = strips[i].cuts;
            for (int trial = std::max(1, original - 2); trial <= original + 2; ++trial) {
                strips[i].cuts = trial;
                const auto trialTotal = count();
                for (int j = 0; j < int(strips.size()); ++j) {
                    if (j == i) continue;
                    const auto [cuts, faces] = bestCut(j, trialTotal);
                    const auto error = std::abs(faces - target);
                    if (error >= std::abs(total - target) || error > bestError) continue;
                    const double distortion = std::pow(std::log(trial / ideal[i]), 2) +
                                              std::pow(std::log(cuts / ideal[j]), 2);
                    if (error < bestError || distortion < bestDistortion) {
                        best = strips;
                        best[j].cuts = cuts;
                        bestError = error;
                        bestDistortion = distortion;
                    }
                }
            }
            strips[i].cuts = original;
        }
        strips = best;
    }
    // Three strip families occur on a box. Search nearby integer grids jointly:
    // a single greedy adjustment can miss an exact count on a closed surface.
    if (strips.size() == 3) {
        auto best = strips;
        auto score = [&](long long faces) {
            double distortion = 0;
            for (int i = 0; i < 3; ++i)
                distortion += std::pow(std::log(strips[i].cuts / ideal[i]), 2);
            return std::make_pair(std::abs(faces - target), distortion);
        };
        auto bestScore = score(total);
        auto radius = [&](int i) { return std::min(64, std::max(3, int(std::ceil(.6 * ideal[i])))); };
        for (int a = std::max(1, int(ideal[0]) - radius(0)); a <= ideal[0] + radius(0); ++a)
            for (int b = std::max(1, int(ideal[1]) - radius(1)); b <= ideal[1] + radius(1); ++b) {
                strips[0].cuts = a;
                strips[1].cuts = b;
                auto [c, n] = bestCut(2, count());
                strips[2].cuts = c;
                auto trial = score(n);
                if (trial < bestScore) {
                    bestScore = trial;
                    best = strips;
                }
            }
        strips = best;
    }
}
// A closed ring of radial edge midpoints gives three quads per incident face.
// It can add detail locally when a long strip would create very narrow cells.
struct LocalRefinement {
    std::vector<int> center;
    std::set<MeshEdge> bisected;
};

std::optional<LocalRefinement> localRefinement(const SurfaceMesh &src, int target) {
    LocalRefinement plan;
    plan.center.assign(src.faces.size(), -1);
    std::vector<std::vector<int>> incident(src.vertices.size());
    std::vector<double> priority(src.vertices.size()), faceArea(src.faces.size());
    for (int f = 0; f < int(src.faces.size()); ++f) {
        const auto &c = src.faces[f].corners;
        Vec a = src.vertices[c[2].vertex] - src.vertices[c[0].vertex];
        Vec b = src.vertices[c[3].vertex] - src.vertices[c[1].vertex];
        double area = Vec::crossProduct(a,b).length() * 0.5;
        if (src.density.count(f)) area *= src.density.at(f);
        faceArea[f] = area;
        for (auto corner : c) {
            incident[corner.vertex].push_back(f);
            priority[corner.vertex] += area;
        }
    }
    std::vector<int> order(src.vertices.size());
    std::iota(order.begin(), order.end(), 0);
    for (int i : order) priority[i] /= std::max<size_t>(1,incident[i].size());
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return priority[a]>priority[b];});
    int remainder = target-int(src.faces.size());
    for (int vertex : order) {
        const auto &group = incident[vertex];
        const int cost = 2*int(group.size());
        if (group.empty() || cost > remainder || remainder-cost==2 ||
            std::any_of(group.begin(),group.end(),[&](int f){return plan.center[f]!=-1;})) continue;
        for (int f : group) {
            plan.center[f] = vertex;
            const auto &c = src.faces[f].corners;
            for (int k=0;k<4;++k) if (c[k].vertex==vertex) {
                plan.bisected.insert(meshEdge(vertex,c[(k+1)%4].vertex));
                plan.bisected.insert(meshEdge(vertex,c[(k+3)%4].vertex));
            }
        }
        remainder -= cost;
        if (!remainder) return plan;
    }
    if (remainder%4) return {};
    // A five-quad inset changes the count by four without splitting any border.
    order.resize(src.faces.size());
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return faceArea[a]>faceArea[b];});
    for (int f : order) if (remainder && plan.center[f]==-1) {
        plan.center[f]=-2;
        remainder-=4;
    }
    if (remainder) return {};
    return plan;
}
} // namespace

std::shared_ptr<SurfaceMesh> refineQuads(const SurfaceMesh &src, int target) {
    if (target > 1000000)
        throw std::runtime_error("Refinement supports up to 1,000,000 target quads.");
    auto out = std::make_shared<SurfaceMesh>();
    out->path = src.path;
    auto &positions = out->vertices;
    positions = src.vertices;
    auto add = [&](Vec p) {
        int index = positions.size();
        positions.push_back(p);
        return index;
    };
    std::vector<Patch> patches;
    std::map<MeshEdge, int> midpoints;
    Sets components;
    for (size_t i = 0; i < src.faces.size(); ++i) components.add();
    for (const auto& entry : src.incidentFaces) {
        const auto& incident = entry.second;
        for (size_t j = 1; j < incident.size(); ++j)
            components.join(incident.front(), incident[j]);
    }
    std::set<int> splitComponents;
    std::vector<int> concaveCorner(src.faces.size(), -1);
    for (int id = 0; id < int(src.faces.size()); ++id) {
        const auto& c = src.faces[id].corners;
        if (c.size() == 4) {
            std::array<Vec, 4> turns;
            Vec reference;
            for (int k = 0; k < 4; ++k) {
                Vec v = positions[c[k].vertex];
                turns[k] = Vec::crossProduct(positions[c[(k+1)%4].vertex] - v,
                                              positions[c[(k+3)%4].vertex] - v);
                reference += turns[k];
            }
            for (int k = 0; k < 4; ++k) {
                double sign = Vec::dotProduct(turns[k], reference);
                if (sign == 0 || (sign < 0 && concaveCorner[id] >= 0))
                    throw std::runtime_error("Triangulate degenerate or crossed quads before refining.");
                if (sign < 0) concaveCorner[id] = k;
            }
        }
        if (c.size() != 4 || concaveCorner[id] >= 0) splitComponents.insert(components.root(id));
    }
    auto buildPatches = [&](int id, const std::vector<Corner>& corners) {
        int n = corners.size();
        std::vector<Vec> uv(n), normal(n);
        Vec center, centerUV, centerNormal;
        bool hasUV = true, hasNormal = true;
        for (int i = 0; i < n; ++i) {
            auto c = corners[i];
            center += positions[c.vertex];
            if (c.uv < 0)
                hasUV = false;
            else
                uv[i] = src.uvs[c.uv];
            if (c.normal < 0)
                hasNormal = false;
            else
                normal[i] = src.normals[c.normal];
            centerUV += uv[i];
            centerNormal += normal[i];
        }
        if (!splitComponents.count(components.root(id))) {
            Patch patch{id, {}, {}, {}, hasUV, hasNormal};
            for (int i = 0; i < 4; ++i) {
                patch.vertices[i] = corners[i].vertex;
                patch.uv[i] = uv[i];
                patch.normal[i] = normal[i];
            }
            patches.push_back(patch);
            return;
        }
        // The centroid fan is valid for convex polygons. Concave polygons need
        // an explicit triangulation before constructing corner patches.
        if (n > 3) {
            Vec reference;
            for (int i = 0; i < n; ++i) {
                Vec a = positions[corners[i].vertex], b = positions[corners[(i + 1) % n].vertex],
                    c = positions[corners[(i + 2) % n].vertex];
                Vec turn = Vec::crossProduct(b - a, c - b);
                if (reference.isNull())
                    reference = turn;
                if (Vec::dotProduct(reference, turn) < 0)
                    throw std::runtime_error(
                        "Triangulate concave faces before increasing the quad count.");
            }
        }
        int middle = add(center / n);
        std::vector<int> mids(n);
        for (int i = 0; i < n; ++i) {
            auto edge = meshEdge(corners[i].vertex, corners[(i + 1) % n].vertex);
            if (!midpoints.count(edge))
                midpoints[edge] = add((positions[edge.first] + positions[edge.second]) * .5f);
            mids[i] = midpoints[edge];
        }
        for (int i = 0; i < n; ++i) {
            int prev = (i + n - 1) % n, next = (i + 1) % n;
            patches.push_back({id,
                               {corners[i].vertex, mids[i], middle, mids[prev]},
                               {uv[i], (uv[i] + uv[next]) * .5f, centerUV / n, (uv[i] + uv[prev]) * .5f},
                               {normal[i], (normal[i] + normal[next]) * .5f, centerNormal / n,
                                (normal[i] + normal[prev]) * .5f},
                               hasUV,
                               hasNormal});
        }
    };
    for (int id = 0; id < int(src.faces.size()); ++id) {
        const auto& c = src.faces[id].corners;
        const int k = concaveCorner[id];
        if (k < 0) {
            buildPatches(id, c);
        } else {
            buildPatches(id, {c[k], c[(k+1)%4], c[(k+2)%4]});
            buildPatches(id, {c[k], c[(k+2)%4], c[(k+3)%4]});
        }
    }
    Sets sets;
    std::map<MeshEdge, int> edgeIds;
    std::vector<Ring> patchEdges;
    for (const auto &p : patches) {
        Ring ids;
        for (int i = 0; i < 4; ++i) {
            auto e = meshEdge(p.vertices[i], p.vertices[(i + 1) % 4]);
            if (!edgeIds.count(e))
                edgeIds[e] = sets.add();
            ids[i] = edgeIds[e];
        }
        sets.join(ids[0], ids[2]);
        sets.join(ids[1], ids[3]);
        patchEdges.push_back(ids);
    }
    // Couple segment counts across matching mirrored edges in local space.
    using Key = std::tuple<float, float, float>;
    std::map<std::pair<Key, Key>, int> spatialEdges;
    auto key = [](Vec v) { return Key{v.x(), v.y(), v.z()}; };
    for (const auto &[e, i] : edgeIds)
        spatialEdges[std::minmax(key(positions[e.first]), key(positions[e.second]))] = i;
    for (int axis = 0; axis < 3; ++axis)
        if (src.symmetry.contains(QString("XYZ")[axis])) {
            for (const auto &[e, i] : edgeIds) {
                Vec a = positions[e.first], b = positions[e.second];
                a[axis] *= -1;
                b[axis] *= -1;
                auto match = spatialEdges.find(std::minmax(key(a), key(b)));
                if (match != spatialEdges.end())
                    sets.join(i, match->second);
            }
        }
    std::map<int, int> groupIds;
    std::vector<Strip> strips;
    auto group = [&](int id) { return groupIds.at(sets.root(id)); };
    for (const auto &[e, id] : edgeIds)
        if (!groupIds.count(sets.root(id))) {
            groupIds[sets.root(id)] = strips.size();
            strips.emplace_back();
        }
    std::vector<MeshEdge> axes;
    for (int p = 0; p < int(patches.size()); ++p) {
        const auto &patch = patches[p];
        auto &ids = patchEdges[p];
        double density = src.density.count(patch.parent) ? src.density.at(patch.parent) : 1.;
        for (int i = 0; i < 4; ++i) {
            auto &s = strips[group(ids[i])];
            double length =
                (positions[patch.vertices[i]] - positions[patch.vertices[(i + 1) % 4]]).length();
            s.weight += std::pow(std::max(1e-12, length), src.adaptive) * std::sqrt(density);
            ++s.edges;
        }
        axes.push_back({group(ids[0]), group(ids[1])});
    }
    for (auto &s : strips)
        s.weight /= s.edges;
    sizeStrips(strips, axes, target);
    long long achieved = 0;
    for (auto [a, b] : axes)
        achieved += 1LL * strips[a].cuts * strips[b].cuts;
    std::optional<LocalRefinement> local;
    if (splitComponents.empty() && src.symmetry.isEmpty() && src.faces.size() >= 32 &&
        target > int(src.faces.size()) && target <= 2*int(src.faces.size()) &&
        (std::abs(achieved-target)>4 || std::any_of(strips.begin(),strips.end(),
                [](const Strip &strip){return strip.cuts>2;}))) {
        local = localRefinement(src,target);
        if (local) achieved=target;
    }
    if (achieved > 1000000 || (!src.adaptCount && achieved != target))
        throw std::runtime_error(QString("Conforming grid gives %1 quads for target %2. Adjust Quad "
                                         "Count or enable Adapt Quad Count.")
                                     .arg(achieved)
                                     .arg(target)
                                     .toStdString());
    std::map<MeshEdge, std::vector<int>> boundaries;
    for (const auto &[e, id] : edgeIds) {
        int count = local ? 1 + int(local->bisected.count(e)) : strips[group(id)].cuts;
        auto &chain = boundaries[e];
        chain.push_back(e.first);
        for (int s = 1; s < count; ++s) {
            float u = float(s) / count;
            chain.push_back(add((1 - u) * positions[e.first] + u * positions[e.second]));
        }
        chain.push_back(e.second);
    }
    auto edgePoint = [&](int a, int b, int step) {
        auto &c = boundaries.at(meshEdge(a, b));
        return c[a < b ? step : c.size() - 1 - step];
    };
    QStringList faces;
    int lastParent = -1;
    std::vector<QStringList> contextLines(src.faces.size());
    QStringList pending;
    int nextFace = 0;
    for (const auto &line : src.lines) {
        QString row = line.simplified();
        if (row.startsWith("mtllib "))
            out->lines << row;
        else if (row.startsWith("g ") || row.startsWith("o ") || row.startsWith("s ") ||
                 row.startsWith("usemtl "))
            pending << row;
        else if (row.startsWith("f ") && nextFace < int(contextLines.size())) {
            contextLines[nextFace++] = pending;
            pending.clear();
        }
    }
    for (int id = 0; id < int(patches.size()); ++id) {
        auto &p = patches[id];
        auto v = p.vertices;
        int width = strips[axes[id].first].cuts, height = strips[axes[id].second].cuts;
        if (p.parent != lastParent) {
            faces << contextLines[p.parent] << QString("# fr-parent %1").arg(p.parent);
            lastParent = p.parent;
        }
        std::array<Vec, 4> coords{positions[v[0]], positions[v[1]], positions[v[2]], positions[v[3]]};
        auto corner = [&](int vertex, float u, float t) {
                Corner c{vertex, -1, -1};
                if (p.hasUV) {
                    c.uv = out->uvs.size();
                    out->uvs.push_back(sample(p.uv, u, t));
                }
                if (p.hasNormal) {
                    c.normal = out->normals.size();
                    out->normals.push_back(sample(p.normal, u, t).normalized());
                }
            return c;
        };
        auto emitFace = [&](Corner a, Corner b, Corner c, Corner d) {
            const auto &parentFace = src.faces[p.parent];
            MeshFace f{{a,b,c,d},parentFace.material,parentFace.context,int(faces.size())};
            faces << ("f " + a.objToken()+" "+b.objToken()+" "+c.objToken()+" "+d.objToken());
            out->faces.push_back(std::move(f));
        };
        if (local) {
            constexpr float us[4]={0,1,1,0}, ts[4]={0,0,1,1};
            std::array<Corner,4> outer;
            for(int k=0;k<4;++k) outer[k]=corner(v[k],us[k],ts[k]);
            const int center=local->center[id];
            if(center==-1) emitFace(outer[0],outer[1],outer[2],outer[3]);
            else if(center==-2) {
                std::array<Corner,4> inner;
                for(int k=0;k<4;++k) {
                    float u=.25f+.5f*us[k], t=.25f+.5f*ts[k];
                    inner[k]=corner(add(sample(coords,u,t)),u,t);
                }
                for(int k=0;k<4;++k) {
                    int n=(k+1)%4;
                    emitFace(outer[k],outer[n],inner[n],inner[k]);
                }
                emitFace(inner[0],inner[1],inner[2],inner[3]);
            } else {
                int k=int(std::find(v.begin(),v.end(),center)-v.begin());
                int next=(k+1)%4, opposite=(k+2)%4, prev=(k+3)%4;
                auto midpoint=[&](int n) {
                    return corner(edgePoint(v[k],v[n],1),(us[k]+us[n])*.5f,(ts[k]+ts[n])*.5f);
                };
                auto a=midpoint(next), b=midpoint(prev);
                auto middle=corner(add(sample(coords,.5f,.5f)),.5f,.5f);
                emitFace(outer[k],a,middle,b);
                emitFace(a,outer[next],outer[opposite],middle);
                emitFace(middle,outer[opposite],outer[prev],b);
            }
            continue;
        }
        std::vector<Corner> grid((width + 1) * (height + 1));
        for (int y = 0; y <= height; ++y)
            for (int x = 0; x <= width; ++x) {
                float u = float(x) / width, t = float(y) / height;
                int vertex;
                if (y == 0)
                    vertex = edgePoint(v[0], v[1], x);
                else if (y == height)
                    vertex = edgePoint(v[3], v[2], x);
                else if (x == 0)
                    vertex = edgePoint(v[0], v[3], y);
                else if (x == width)
                    vertex = edgePoint(v[1], v[2], y);
                else
                    vertex = add(sample(coords, u, t));
                grid[y * (width + 1) + x] = corner(vertex,u,t);
            }
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                int i = y * (width + 1) + x;
                emitFace(grid[i],grid[i+1],grid[i+width+2],grid[i+width+1]);
            }
    }
    out->lines << "# fr-refined 1";
    for (auto p : positions)
        out->lines << point("v", p);
    for (auto uv : out->uvs)
        out->lines << point("vt", uv);
    for (auto n : out->normals)
        out->lines << point("vn", n);
    for (const auto &[e, unused] : src.incidentFaces) {
        std::vector<int> chain;
        auto append = [&](int a, int b) {
            const auto &samples = boundaries.at(meshEdge(a, b));
            for (int i = 0; i < int(samples.size()) - 1; ++i)
                chain.push_back(edgePoint(a, b, i));
        };
        if (midpoints.count(e)) {
            auto mid = midpoints.at(e);
            append(e.first, mid);
            append(mid, e.second);
        } else
            append(e.first, e.second);
        chain.push_back(e.second);
        QStringList indices;
        for (int n : chain)
            indices << QString::number(n + 1);
        out->lines << "# fr-edge " + indices.join(' ');
        if (src.markedCreases.count(e))
            out->lines << "# crease " + indices.join(' ');
        if (src.guideEdges.count(e))
            out->lines << "l " + indices.join(' ');
        for (int i = 1; i < int(chain.size()); ++i) {
            auto segment = meshEdge(chain[i - 1], chain[i]);
            if (src.markedCreases.count(e))
                out->markedCreases.insert(segment);
            if (src.guideEdges.count(e))
                out->guideEdges.insert(segment);
            if (src.materialBorders.count(e))
                out->materialBorders.insert(segment);
            if (src.boundaryEdges.count(e))
                out->boundaryEdges.insert(segment);
        }
    }
    for (auto &f : out->faces)
        f.line += out->lines.size();
    out->lines << faces;
    return out;
}
