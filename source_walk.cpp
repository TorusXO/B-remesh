#include "direction_field.h"
#include "worker_count.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
struct Vec {
  double x, y, z;
  Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec operator*(double s) const { return {s * x, s * y, s * z}; }
  double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
};
Vec load(const float *p) { return {p[0], p[1], p[2]}; }
Vec on_segment(Vec p, Vec a, Vec b) {
  const Vec d = b - a;
  return a + d * std::clamp((p - a).dot(d) / std::max(d.dot(d), 1e-40), 0., 1.);
}
Vec closest(Vec p, Vec a, Vec b, Vec c) {
  const Vec ab = b - a, ac = c - a, ap = p - a;
  const double xx = ab.dot(ab), yy = ac.dot(ac), xy = ab.dot(ac);
  const double det = xx * yy - xy * xy;
  if (det > 1e-14 * xx * yy) {
    const double u = (yy * ap.dot(ab) - xy * ap.dot(ac)) / det;
    const double v = (xx * ap.dot(ac) - xy * ap.dot(ab)) / det;
    if (u >= 0 && v >= 0 && u + v <= 1)
      return a + ab * u + ac * v;
  }
  const Vec hit[] = {on_segment(p, a, b), on_segment(p, b, c),
                     on_segment(p, c, a)};
  int best = 0;
  for (int j = 1; j < 3; ++j)
    if ((p - hit[j]).dot(p - hit[j]) < (p - hit[best]).dot(p - hit[best]))
      best = j;
  return hit[best];
}
} // namespace

// Descend from a parent sample on the original triangle graph. Equal-distance
// triangles at a vertex form a fan and must be traversed to find the next face.
// Keep walks local even on coincident or folded sheets.
extern "C" BREMESH_FIELD_API int
bremesh_walk_triangles(const float *xyz, const int *tris, const int *neighbors,
                       int face_count, const float *queries, int count,
                       const int *seeds, int seed_count, float *positions,
                       int *result) noexcept {
  auto walk = [&](int i) {
    const Vec p = load(queries + 3 * i);
    double best = std::numeric_limits<double>::infinity();
    Vec best_point{};
    int best_face = -1;
    for (int s = 0; s < seed_count; ++s) {
      int current = seeds[seed_count * i + s];
      const int *first = seeds + seed_count * i;
      if (current < 0 || current >= face_count ||
          std::find(first, first + s, current) != first + s)
        continue;
      // A greedy walk with fan traversal. No step can jump between
      // disconnected triangles, including at self contacts.
      auto point = [&](int f) {
        const int *v = tris + 3 * f;
        return closest(p, load(xyz + 3 * v[0]), load(xyz + 3 * v[1]),
                       load(xyz + 3 * v[2]));
      };
      Vec h = point(current);
      double d = (p - h).dot(p - h);
      for (int step = 0; step < 128; ++step) {
        std::array<int, 32> fan{};
        int n = 1;
        fan[0] = current;
        const double old = d, eps = std::max(1e-28, old * 1e-12);
        for (int k = 0; k < n && d >= old - eps; ++k) {
          for (int e = 0; e < 3; ++e) {
            int f = neighbors[3 * fan[k] + e];
            if (f < 0 ||
                std::find(fan.begin(), fan.begin() + n, f) != fan.begin() + n)
              continue;
            Vec q = point(f);
            double ds = (p - q).dot(p - q);
            if (ds < d - eps) {
              current = f;
              h = q;
              d = ds;
            } else if (std::abs(ds - old) <= eps && n < int(fan.size()))
              fan[n++] = f;
          }
        }
        if (d >= old - eps)
          break;
      }
      if (d < best) {
        best = d;
        best_point = h;
        best_face = current;
      }
    }
    if (best_face < 0)
      return 0;
    positions[3 * i] = float(best_point.x);
    positions[3 * i + 1] = float(best_point.y);
    positions[3 * i + 2] = float(best_point.z);
    result[i] = best_face;
    return 1;
  };
#ifdef _OPENMP
  const int workers = bremesh::worker_count(count, 512);
  if (workers > 1) {
    int success = 1;
#pragma omp parallel for num_threads(workers) schedule(guided, 64) reduction(&:success)
    for (int i = 0; i < count; ++i)
      success &= walk(i);
    return success;
  }
#endif
  for (int i = 0; i < count; ++i)
    if (!walk(i))
      return 0;
  return 1;
}
