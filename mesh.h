#pragma once
#include <QVector3D>
#include <QStringList>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

using MeshEdge = std::pair<int,int>;
inline MeshEdge meshEdge(int a, int b) { return {std::min(a,b), std::max(a,b)}; }

struct Corner {
    int vertex, uv, normal;
    bool operator==(const Corner &other) const {
        return vertex == other.vertex && uv == other.uv && normal == other.normal;
    }
    QString objToken() const;
};
struct MeshFace {
    std::vector<Corner> corners;
    QString material;
    int context, line;
};
struct SurfaceMesh {
    QString path;
    QStringList lines;
    std::vector<QVector3D> vertices, uvs, normals;
    double adaptive = .5;
    bool adaptCount = true;
    QString symmetry;
    std::map<int,double> density;
    std::vector<MeshFace> faces;
    std::set<MeshEdge> markedCreases, guideEdges, materialBorders, boundaryEdges;
    std::map<MeshEdge,std::vector<int>> incidentFaces;
    static SurfaceMesh load(const QString &path);
};
struct RemeshResult {
    std::map<int,std::vector<Corner>> replacement;
    std::set<int> removed;
    int faceCount;
    std::shared_ptr<SurfaceMesh> refined;
};
std::shared_ptr<SurfaceMesh> refineQuads(const SurfaceMesh &mesh, int target);
std::vector<QVector3D> surfaceDirections(const SurfaceMesh &mesh);
RemeshResult remesh(const SurfaceMesh &mesh, int target);
void saveObj(const SurfaceMesh &mesh, const RemeshResult &result, const QString &path);

std::optional<SurfaceMesh> recoverGrid(const SurfaceMesh &mesh);
