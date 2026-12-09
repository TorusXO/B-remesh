#pragma once

// For each interior edge (a,b), transport is the angle of its tangent in
// face a's frame minus its angle in face b's frame. Angles are radians.
#ifdef _WIN32
#ifdef BREMESH_FIELD_BUILD
#define BREMESH_FIELD_API __declspec(dllexport)
#else
#define BREMESH_FIELD_API __declspec(dllimport)
#endif
#else
#define BREMESH_FIELD_API
#endif
extern "C" BREMESH_FIELD_API int bremesh_solve_field(int faces, int edges, const int *pairs,
                                                     const double *transport,
                                                     const unsigned char *fixed,
                                                     double *angles) noexcept;
