#include "optimizer.hpp"
#include "parametrizer.hpp"
#include "worker_count.h"
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace qflow;

namespace {
template<class T> void read(std::ifstream& file, T* data, size_t count) {
    file.read(reinterpret_cast<char*>(data), sizeof(T) * count);
}
template<class T> void write(std::ofstream& file, const T* data, size_t count) {
    file.write(reinterpret_cast<const char*>(data), sizeof(T) * count);
}

// Integrate signed normal changes around each vertex in its tangent plane.
// The anisotropic part identifies a preferred cross direction. Near umbilics
// the two principal curvatures coincide and the orientation anchor vanishes.
void curvature_field(Hierarchy& h, double adaptive, VectorXd& pitch) {
    if (adaptive <= 0) return;
    const auto& f = h.mF;
    const auto& v = h.mV[0];
    const auto& n = h.mN[0];
    MatrixXd normals(3, f.cols()), tensor = MatrixXd::Zero(3, v.cols());
    for (int i = 0; i < f.cols(); ++i) {
        Vector3d a = v.col(f(1,i)) - v.col(f(0,i));
        Vector3d b = v.col(f(2,i)) - v.col(f(0,i));
        normals.col(i) = a.cross(b).normalized();
    }
    for (int e = 0; e < h.mE2E.size(); ++e) {
        int other = h.mE2E[e];
        if (other <= e) continue;
        int a = f(e % 3, e / 3), b = f((e + 1) % 3, e / 3);
        Vector3d edge = v.col(b) - v.col(a);
        double length = edge.norm();
        if (length <= 1e-14) continue;
        edge /= length;
        Vector3d left = normals.col(e / 3), right = normals.col(other / 3);
        double bend = .5 * length * std::atan2(edge.dot(left.cross(right)), left.dot(right));
        for (int i : {a,b}) {
            Vector3d normal = n.col(i), u = normal.unitOrthogonal(), w = normal.cross(u);
            Vector3d across = normal.cross(edge);
            double x = across.dot(u), y = across.dot(w);
            tensor.col(i) += bend * Vector3d(x*x, x*y, y*y);
        }
    }
    const double samples = adaptive <= 50 ? 4 + .24 * adaptive : 16 + .32 * (adaptive - 50);
    const double variation = adaptive <= 50 ? 1 + .06 * adaptive : 4 + .16 * (adaptive - 50);
    const double chord = 2 * std::sin(std::acos(-1.) / samples);
    for (int i = 0; i < v.cols(); ++i) {
        Vector3d t = tensor.col(i) / std::max(1e-15, h.mA[0][i]);
        double radius = std::hypot(.5 * (t[0]-t[2]), t[1]);
        double peak = .5 * std::abs(t[0]+t[2]) + radius;
        if (peak * h.mScale < 1e-6) continue;
        pitch[i] *= std::clamp(chord / (peak * h.mScale), 1. / variation, 1.);
        if (h.mCQw[0][i] > 0) continue;
        double angle = .5 * std::atan2(2*t[1], t[0]-t[2]);
        Vector3d normal = n.col(i), u = normal.unitOrthogonal();
        h.mCQ[0].col(i) = std::cos(angle)*u + std::sin(angle)*normal.cross(u);
        h.mCQw[0][i] = .3 * std::min(1., radius / peak) * adaptive / 100.;
    }
}

// Limit the change in painted edge length per unit distance. A discrete paint
// step otherwise asks adjacent cells to change scale across a single edge.
void grade_pitch(const Hierarchy& h, VectorXd& pitch) {
    if (pitch.maxCoeff() - pitch.minCoeff() < 1e-7) return;
    const auto& points = h.mV[0];
    VectorXd log_pitch = pitch.array().log();
    for (int iter = 0; iter < 12; ++iter) {
        VectorXd next = log_pitch;
        for (int e = 0; e < h.mE2E.size(); ++e) {
            if (h.mE2E[e] >= 0 && h.mE2E[e] < e) continue;
            int a = h.mF(e % 3, e / 3), b = h.mF((e + 1) % 3, e / 3);
            double limit = .28 * (points.col(a) - points.col(b)).norm() / h.mScale;
            next[a] = std::min(next[a], log_pitch[b] + limit);
            next[b] = std::min(next[b], log_pitch[a] + limit);
        }
        if ((log_pitch - next).maxCoeff() < 1e-7) break;
        log_pitch.swap(next);
    }
    pitch = log_pitch.array().exp();
}

void solve() {
    std::ifstream input("input.bin", std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    int header[6];
    read(input, header, 6);
    const int nv = header[0], nf = header[1], target = header[2];
    if (nv < 3 || nf < 1 || target < 1) throw std::runtime_error("Invalid solver dimensions");
#ifdef _OPENMP
    omp_set_num_threads(bremesh::worker_count(nv, 2048));
#endif
    Parametrizer field;
    field.V.resize(3, nv);
    field.F.resize(3, nf);
    read(input, field.V.data(), 3ULL * nv);
    read(input, field.F.data(), 3ULL * nf);
    if (!field.V.allFinite() || field.F.minCoeff() < 0 || field.F.maxCoeff() >= nv)
        throw std::runtime_error("Invalid solver geometry");
    field.flag_preserve_boundary = 1;
    field.flag_preserve_sharp = header[3];
    field.hierarchy.rng_seed = header[4];
    field.NormalizeMesh();
    field.Initialize(target);
#ifdef _OPENMP
    // Non-manifold adjacency can be asymmetric, so graph colors may conflict.
    if (field.nonManifold.any())
        omp_set_num_threads(1);
#endif
    auto& h = field.hierarchy;
    const auto& V = h.mV[0];
    const int samples = V.cols();
    {
        std::ofstream file("samples.bin", std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        MatrixXd positions = (V * field.normalize_scale).colwise() + field.normalize_offset;
        write(file, positions.data(), positions.size());
    }
    std::cout << "SAMPLES" << std::endl;
    if (std::cin.get() == EOF) throw std::runtime_error("Sampling cancelled");
    std::ifstream samples_file("field.bin", std::ios::binary);
    samples_file.exceptions(std::ios::badbit | std::ios::failbit);
    VectorXd pitch(samples);
    read(samples_file, pitch.data(), samples);
    int constraints;
    read(samples_file, &constraints, 1);
    h.clearConstraints();
    for (int j = 0; j < constraints; ++j) {
        int i;
        double data[4];
        read(samples_file, &i, 1);
        read(samples_file, data, 4);
        if (i < 0 || i >= samples) throw std::runtime_error("Invalid guide sample");
        const Vector3d normal = h.mN[0].col(i);
        Vector3d t(data[0], data[1], data[2]);
        t -= normal * normal.dot(t);
        if (t.squaredNorm() > 1e-15) {
            h.mCQ[0].col(i) = t.normalized();
            h.mCQw[0][i] = std::clamp(data[3], 0., 1.);
        }
    }
    for (int e = 0; e < h.mE2E.size(); ++e) {
        if (h.mE2E[e] >= 0) continue;
        int a = h.mF(e % 3, e / 3), b = h.mF((e + 1) % 3, e / 3);
        Vector3d t = V.col(b) - V.col(a);
        if (t.squaredNorm() == 0) continue;
        t.normalize();
        for (int i : {a,b}) {
            h.mCQ[0].col(i) = t;
            h.mCO[0].col(i) = V.col(i);
            h.mCQw[0][i] = h.mCOw[0][i] = 1;
        }
    }
    field.flag_minimum_cost_flow = pitch.maxCoeff() - pitch.minCoeff() > 1e-7;
    grade_pitch(h, pitch);
    curvature_field(h, header[5], pitch);
    h.propagateConstraints();
    Optimizer::optimize_orientations(h);
    field.ComputeOrientationSingularities();
    if (!pitch.allFinite() || pitch.minCoeff() <= 0)
        throw std::runtime_error("Invalid target pitch");
    // Normalize the integral of inverse cell area to the requested budget.
    const auto& areas = h.mA[0];
    pitch *= std::sqrt((areas.array() / pitch.array().square()).sum() / areas.sum());
    h.mS[0].row(0) = pitch.transpose();
    h.mS[0].row(1) = pitch.transpose();
    for (size_t level = 1; level < h.mS.size(); ++level) {
        auto& coarse = h.mS[level];
        const auto& fine = h.mS[level - 1];
        for (int i = 0; i < coarse.cols(); ++i) {
            auto ids = h.mToUpper[level - 1].col(i);
            coarse.col(i) = fine.col(ids[0]);
            if (ids[1] >= 0) coarse.col(i) = (coarse.col(i) + fine.col(ids[1])) * .5;
        }
    }
    field.flag_adaptive_scale = 1;
    Optimizer::optimize_positions(h, 1);
    field.ComputePositionSingularities();
    field.ComputeIndexMap(1);
    std::ofstream out("result.bin", std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    int sizes[] = {int(field.O_compact.size()), int(field.F_compact.size())};
    write(out, sizes, 2);
    for (const auto& p : field.O_compact) {
        Vector3d co = p * field.normalize_scale + field.normalize_offset;
        write(out, co.data(), 3);
    }
    for (const auto& quad : field.F_compact) write(out, quad.data(), 4);
}
}
int main() {
    try { solve(); }
    catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
    return 0;
}
