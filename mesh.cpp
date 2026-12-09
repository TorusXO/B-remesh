#include "mesh.h"
#include <QFile>
#include <QFileInfo>
#include <QDir>
#include <QSaveFile>
#include <QTextStream>
#include <algorithm>
#include <cmath>
#include <stdexcept>

static void fail(const QString &message) { throw std::runtime_error(message.toStdString()); }

QString Corner::objToken() const {
    QString token = QString::number(vertex + 1);
    if (uv >= 0 || normal >= 0) token += "/";
    if (uv >= 0) token += QString::number(uv + 1);
    if (normal >= 0) token += "/" + QString::number(normal + 1);
    return token;
}

SurfaceMesh SurfaceMesh::load(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) fail(file.errorString());
    SurfaceMesh mesh;
    mesh.path = QFileInfo(path).absoluteFilePath();
    QTextStream input(&file);
    int uvCount = 0, normalCount = 0, context = 0;
    QString material;
    while (!input.atEnd()) {
        QString raw = input.readLine();
        int line = mesh.lines.size();
        mesh.lines << raw;
        auto invalid = [&](QString reason) { fail(QString("OBJ line %1: %2").arg(line+1).arg(reason)); };
        if (raw.trimmed().endsWith('\\')) invalid("multi-line records are unsupported");
        QString text = raw.trimmed();
        if (text.startsWith("# fr-sizing ")) {
            const auto fields=text.simplified().split(' ');
            mesh.adaptive=std::clamp(fields.value(2).toDouble(),0.,1.);
            mesh.adaptCount=fields.value(3)!="0";
            mesh.symmetry=fields.value(4);
        }
        if (text.startsWith("# fr-density "))
            mesh.density[int(mesh.faces.size())]=std::clamp(text.section(' ',-1).toDouble(),.0625,16.);
        bool crease = text.simplified().startsWith("# crease ");
        if (crease) text = text.mid(text.indexOf("crease"));
        text = text.section('#',0,0).simplified();
        if (text.isEmpty()) continue;
        QStringList parts = text.split(' ');
        QString kind = parts.takeFirst();
        auto index = [&](const QString &field, int count) {
            bool ok;
            int v = field.toInt(&ok);
            int absolute = v < 0 ? count + v : v - 1;
            if (!ok || !v || absolute < 0 || absolute >= count) invalid("invalid or forward index " + field);
            return absolute;
        };
        if (kind == "v") {
            if (parts.size() < 3) invalid("expected three coordinates");
            QVector3D point;
            for (int i=0; i<3; ++i) {
                bool ok;
                point[i] = parts[i].toFloat(&ok);
                if (!ok || !std::isfinite(point[i])) invalid("invalid coordinate");
            }
            mesh.vertices.push_back(point);
        } else if (kind == "vn" || kind == "vt") {
            QVector3D value(parts.value(0).toFloat(),parts.value(1).toFloat(),parts.value(2).toFloat());
            if (kind=="vn") { ++normalCount; mesh.normals.push_back(value); }
            else { ++uvCount; mesh.uvs.push_back(value); }
        }
        else if (kind == "usemtl" || kind == "g" || kind == "o" || kind == "s") {
            ++context;
            if (kind == "usemtl") material = parts.join(' ');
        } else if (kind == "f") {
            if (parts.size() < 3) invalid("face needs three or more corners");
            MeshFace face{{},material,context,line};
            std::set<int> unique;
            for (const QString &part : parts) {
                auto fields = part.split('/');
                if (fields.size() > 3) invalid("invalid face corner");
                Corner corner{index(fields[0],mesh.vertices.size()),-1,-1};
                if (fields.size()>1 && !fields[1].isEmpty()) corner.uv = index(fields[1],uvCount);
                if (fields.size()>2 && !fields[2].isEmpty()) corner.normal = index(fields[2],normalCount);
                if (!unique.insert(corner.vertex).second) invalid("repeated face vertex");
                face.corners.push_back(corner);
            }
            int faceId = mesh.faces.size();
            for (size_t i=0;i<face.corners.size();++i)
                mesh.incidentFaces[meshEdge(face.corners[i].vertex,face.corners[(i+1)%face.corners.size()].vertex)].push_back(faceId);
            mesh.faces.push_back(face);
        } else if (kind == "l" || crease) {
            if (parts.size()<2) invalid("constraint needs at least two vertex indices");
            int last = -1;
            for (const auto &part : parts) {
                int next = index(part.section('/',0,0),mesh.vertices.size());
                if (last >= 0) (crease ? mesh.markedCreases : mesh.guideEdges).insert(meshEdge(last,next));
                last = next;
            }
        }
    }
    if (mesh.faces.empty()) fail("OBJ has no polygon faces.");
    for (const auto &edges : {&mesh.guideEdges,&mesh.markedCreases})
        for (const auto &edge : *edges)
            if (!mesh.incidentFaces.count(edge)) fail(QString("Constraint %1-%2 is not an existing mesh edge.").arg(edge.first+1).arg(edge.second+1));
    for (const auto &[edge, faces] : mesh.incidentFaces) {
        if (faces.size()==1) mesh.boundaryEdges.insert(edge);
        for (int id : faces)
            if (mesh.faces[id].material != mesh.faces[faces[0]].material) mesh.materialBorders.insert(edge);
    }
    return mesh;
}

struct QuadCandidate { int first,second; double quality; std::vector<Corner> ring; };

RemeshResult remesh(const SurfaceMesh &mesh, int target) {
    if (target < 1) fail("Face target must be positive.");
    if (target != int(mesh.faces.size()) && mesh.lines.contains("# fr-refined 1")) {
        if (auto base = recoverGrid(mesh); base && target >= int(base->faces.size())) {
            auto refined = refineQuads(*base, target);
            return {{}, {}, int(refined->faces.size()), refined};
        }
    }
    if (target > int(mesh.faces.size())) {
        auto refined=refineQuads(mesh,target);
        return {{},{},int(refined->faces.size()),refined};
    }
    std::vector<QuadCandidate> candidates;
    for (const auto &[edge, ids] : mesh.incidentFaces) {
        if (ids.size()!=2 || mesh.markedCreases.count(edge) || mesh.guideEdges.count(edge) || mesh.materialBorders.count(edge)) continue;
        const auto &a=mesh.faces[ids[0]], &b=mesh.faces[ids[1]];
        if (a.corners.size()!=3 || b.corners.size()!=3 || a.context!=b.context) continue;
        for (int i=0;i<3;++i) {
            Corner start=a.corners[i], end=a.corners[(i+1)%3];
            if (meshEdge(start.vertex,end.vertex)!=edge) continue;
            for (int j=0;j<3;++j) {
                if (!(b.corners[j]==end && b.corners[(j+1)%3]==start)) continue;
                Corner left=a.corners[(i+2)%3], right=b.corners[(j+2)%3];
                if (left.vertex==right.vertex) continue;
                std::vector<Corner> ring{end,left,start,right};
                QVector3D side[4];
                for (int k=0;k<4;++k) side[k]=mesh.vertices[ring[(k+1)%4].vertex]-mesh.vertices[ring[k].vertex];
                auto n1=QVector3D::crossProduct(side[0],side[1]).normalized();
                auto n2=QVector3D::crossProduct(side[2],side[3]).normalized();
                // Only dissolve a shared diagonal when the original triangles are coplanar.
                if (n1.isNull() || n2.isNull() || (n1-n2).length()>0.00001f) continue;
                double quality=1;
                for (int k=0;k<4;++k) {
                    auto turn=QVector3D::crossProduct(side[k].normalized(),side[(k+1)%4].normalized());
                    quality=std::min(quality,double(QVector3D::dotProduct(turn,n1)));
                }
                if (quality>0.001) candidates.push_back({ids[0],ids[1],quality,ring});
            }
        }
    }
    if (int(mesh.faces.size()) > target && candidates.size() > 1) {
        const auto field = surfaceDirections(mesh);
        for (auto &candidate : candidates) {
            double alignment = 0;
            for (int f : {candidate.first, candidate.second}) {
                for (int k = 0; k < 4; ++k) {
                    const auto &ring = candidate.ring;
                    auto side = (mesh.vertices[ring[(k+1)%4].vertex] - mesh.vertices[ring[k].vertex]).normalized();
                    const double c = QVector3D::dotProduct(field[f],side);
                    // Squared cosine of twice the angle treats both field axes equally.
                    alignment += std::pow(2*c*c - 1., 2);
                }
            }
            candidate.quality *= 0.5 + alignment / 16.;
        }
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto &a,const auto &b){return a.quality>b.quality;});
    RemeshResult result{{},{},int(mesh.faces.size())};
    std::set<int> used;
    for (const auto &candidate : candidates) {
        if (result.faceCount<=target) break;
        if (used.count(candidate.first) || used.count(candidate.second)) continue;
        result.removed.insert(candidate.first);
        result.replacement[candidate.second]=candidate.ring;
        used.insert(candidate.first);
        used.insert(candidate.second);
        --result.faceCount;
    }
    if (!mesh.adaptCount && result.faceCount!=target)
        fail(QString("Protected topology permits %1 faces for target %2. Enable Adapt Quad Count to accept the result.").arg(result.faceCount).arg(target));
    if (target<result.faceCount && result.faceCount==int(mesh.faces.size()) &&
        mesh.faces.size()>2 && std::none_of(mesh.lines.begin(),mesh.lines.end(),
            [](const QString &line){return line.startsWith("# fr-sizing ");}))
        fail("No reduction is available on this topology in the standalone engine. Use the Blender surface solver.");
    return result;
}

void saveObj(const SurfaceMesh &mesh, const RemeshResult &result, const QString &path) {
    if (result.refined) {
        saveObj(*result.refined,{},path);
        return;
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly|QIODevice::Text)) fail(file.errorString());
    QTextStream stream(&file);
    int face=0;
    QDir sourceDir=QFileInfo(mesh.path).absoluteDir(), destDir=QFileInfo(path).absoluteDir();
    for (int line=0;line<mesh.lines.size();++line) {
        QString row=mesh.lines[line];
        if (face<int(mesh.faces.size()) && mesh.faces[face].line==line) {
            int id=face++;
            if (result.removed.count(id)) continue;
            if (result.replacement.count(id)) {
                row="f";
                for (auto corner : result.replacement.at(id)) row += " " + corner.objToken();
            }
        } else if (sourceDir!=destDir && row.section('#',0,0).simplified().startsWith("mtllib ")) {
            QString names=row.section('#',0,0).simplified().mid(7);
            QStringList libs=QFileInfo::exists(sourceDir.filePath(names)) ? QStringList{names} : names.split(' ');
            for (auto &lib : libs) lib=destDir.relativeFilePath(sourceDir.absoluteFilePath(lib));
            row="mtllib "+libs.join(' ');
        }
        stream << row << '\n';
    }
    stream.flush();
    if (stream.status()!=QTextStream::Ok || !file.commit()) fail(file.errorString());
}
