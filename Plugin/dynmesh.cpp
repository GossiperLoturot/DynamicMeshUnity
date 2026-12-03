#include "dynmesh.h"

#include "pch.h"

#include "IUnityInterface.h"

#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace dynmesh {

using namespace glm;

constexpr float h = 0.01f;

constexpr ivec3 neighbors[8] =
{
  { 0, 0, 0 }, { 1, 0, 0 }, { 1, 0, 1 }, { 0, 0, 1 },
  { 0, 1, 0 }, { 1, 1, 0 }, { 1, 1, 1 }, { 0, 1, 1 },
};

constexpr ivec2 edges[12] =
{
  { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 },
  { 4, 5 }, { 5, 6 }, { 6, 7 }, { 7, 4 },
  { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 },
};

inline int get_id(const ivec3 &p, const int size)
{
  return p.x + p.y * size + p.z * size * size;
}

inline float lerp(const float a, const float b, const float t)
{
  return a + (b - a) * t;
}

inline vec3 lerp(const vec3 &a, const vec3 &b, const float t)
{
  return a + (b - a) * t;
}

inline ivec3 sample_neighbor_p(const ivec3 &p, const int neighbor_id)
{
  return p + neighbors[neighbor_id];
}

inline ivec3 sample_neighbor_n(const ivec3 &p, const int neighbor_id)
{
  return p - neighbors[neighbor_id];
}

float sample_sdf(const vec3 &p, const std::span<const float> sdf, const int size)
{
  const vec3 p_safe = glm::clamp(p, vec3(0.0f, 0.0f, 0.0f), vec3(size - 2, size - 2, size - 2));
  const int x0 = static_cast<int>(p_safe.x);
  const int y0 = static_cast<int>(p_safe.y);
  const int z0 = static_cast<int>(p_safe.z);
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const int z1 = z0 + 1;

  const float xd = p_safe.x - static_cast<float>(x0);
  const float yd = p_safe.y - static_cast<float>(y0);
  const float zd = p_safe.z - static_cast<float>(z0);

  const float c00 = lerp(sdf[get_id(ivec3(x0, y0, z0), size)], sdf[get_id(ivec3(x1, y0, z0), size)], xd);
  const float c01 = lerp(sdf[get_id(ivec3(x0, y0, z1), size)], sdf[get_id(ivec3(x1, y0, z1), size)], xd);
  const float c10 = lerp(sdf[get_id(ivec3(x0, y1, z0), size)], sdf[get_id(ivec3(x1, y1, z0), size)], xd);
  const float c11 = lerp(sdf[get_id(ivec3(x0, y1, z1), size)], sdf[get_id(ivec3(x1, y1, z1), size)], xd);
  const float c0 = lerp(c00, c10, yd);
  const float c1 = lerp(c01, c11, yd);
  return lerp(c0, c1, zd);
}

vec3 sample_normal(const vec3 &p, const std::span<const float> sdf, const int size)
{
  const float dx = sample_sdf(p + vec3(h, 0.0f, 0.0f), sdf, size) - sample_sdf(p - vec3(h, 0.0f, 0.0f), sdf, size);
  const float dy = sample_sdf(p + vec3(0.0f, h, 0.0f), sdf, size) - sample_sdf(p - vec3(0.0f, h, 0.0f), sdf, size);
  const float dz = sample_sdf(p + vec3(0.0f, 0.0f, h), sdf, size) - sample_sdf(p - vec3(0.0f, 0.0f, h), sdf, size);
  return normalize(vec3(dx, dy, dz));
}

vec3 sample_tangent(const vec3 &n)
{
  vec3 tangent_candidate = cross(n, vec3(0.0f, 1.0f, 0.0f));
  if (dot(tangent_candidate, tangent_candidate) < 1e-6f)
  {
    tangent_candidate = cross(n, vec3(0.0f, 0.0f, 1.0f));
  }
  return normalize(tangent_candidate);
}

void make_face(
  std::span<int> triangles,
  int& triangles_count,
  const int id0,
  const int id1,
  const int id2,
  const int id3,
  const bool outside)
{
  if (outside)
  {
    triangles[(triangles_count)++] = id0;
    triangles[(triangles_count)++] = id3;
    triangles[(triangles_count)++] = id2;
    triangles[(triangles_count)++] = id2;
    triangles[(triangles_count)++] = id1;
    triangles[(triangles_count)++] = id0;
  }
  else
  {
    triangles[(triangles_count)++] = id0;
    triangles[(triangles_count)++] = id1;
    triangles[(triangles_count)++] = id2;
    triangles[(triangles_count)++] = id2;
    triangles[(triangles_count)++] = id3;
    triangles[(triangles_count)++] = id0;
  }
}

void naive_surface_nets_impl(
  const std::span<const float> sdf,
  const int size,
  std::span<vec3> vertices,
  std::span<vec3> normals,
  std::span<vec4> tangents,
  std::span<int> triangles,
  std::span<vec3> bounds)
{
  vec3 min_bound = { 0.0f, 0.0f, 0.0f };
  vec3 max_bound = { 0.0f, 0.0f, 0.0f };

  int vertex_count = 0;
  int triangle_count = 0;
  std::vector<int> indices(size * size * size);

  for (int x = 0; x < size - 1; ++x)
  {
    for (int y = 0; y < size - 1; ++y)
    {
      for (int z = 0; z < size - 1; ++z)
      {
        const ivec3 p = { x, y, z };

        int mask = 0;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 0), size)]) mask |= 1 << 0;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 1), size)]) mask |= 1 << 1;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 2), size)]) mask |= 1 << 2;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 3), size)]) mask |= 1 << 3;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 4), size)]) mask |= 1 << 4;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 5), size)]) mask |= 1 << 5;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 6), size)]) mask |= 1 << 6;
        if (0.0f > sdf[get_id(sample_neighbor_p(p, 7), size)]) mask |= 1 << 7;

        if (mask == 0 || mask == 255) continue;

        min_bound.x = glm::min(min_bound.x, static_cast<float>(p.x));
        min_bound.y = glm::min(min_bound.y, static_cast<float>(p.y));
        min_bound.z = glm::min(min_bound.z, static_cast<float>(p.z));

        max_bound.x = glm::max(max_bound.x, static_cast<float>(p.x));
        max_bound.y = glm::max(max_bound.y, static_cast<float>(p.y));
        max_bound.z = glm::max(max_bound.z, static_cast<float>(p.z));

        vec3 vertex = { 0.0f, 0.0f, 0.0f };
        int crossing_edge_count = 0;

        for (int i = 0; i < 12; ++i)
        {
          const int nid0 = edges[i].x;
          const int nid1 = edges[i].y;

          if ((mask >> nid0 & 1) == (mask >> nid1 & 1)) continue;

          const ivec3 p0 = sample_neighbor_p(p, nid0);
          const ivec3 p1 = sample_neighbor_p(p, nid1);
          const float sd0 = sdf[get_id(p0, size)];
          const float sd1 = sdf[get_id(p1, size)];
          vertex += lerp(static_cast<vec3>(p0), static_cast<vec3>(p1), (0.0f - sd0) / (sd1 - sd0));
          ++crossing_edge_count;
        }

        vertex /= float(crossing_edge_count);
        const vec3 normal = sample_normal(vertex, sdf, size);
        const vec3 tangent = sample_tangent(normal);

        vertices[vertex_count] = vertex;
        normals[vertex_count] = normal;
        tangents[vertex_count] = vec4(tangent, 0.0f);

        indices[get_id(p, size)] = vertex_count;
        ++vertex_count;

        if (x == 0 || y == 0 || z == 0) continue;

        const bool outside = (mask & 1) != 0;
        const int id0 = indices[get_id(sample_neighbor_n(p, 0), size)];
        const int id1 = indices[get_id(sample_neighbor_n(p, 1), size)];
        const int id2 = indices[get_id(sample_neighbor_n(p, 2), size)];
        const int id3 = indices[get_id(sample_neighbor_n(p, 3), size)];
        const int id4 = indices[get_id(sample_neighbor_n(p, 4), size)];
        const int id5 = indices[get_id(sample_neighbor_n(p, 5), size)];
        const int id7 = indices[get_id(sample_neighbor_n(p, 7), size)];
        if ((mask >> 1 & 1) != 0 != outside) make_face(triangles, triangle_count, id0, id3, id7, id4, outside);
        if ((mask >> 3 & 1) != 0 != outside) make_face(triangles, triangle_count, id0, id4, id5, id1, outside);
        if ((mask >> 4 & 1) != 0 != outside) make_face(triangles, triangle_count, id0, id1, id2, id3, outside);
      }
    }
  }

  bounds[0] = (min_bound + max_bound) * 0.5f;
  bounds[1] = (max_bound - min_bound) * 0.5f;
}

extern "C" void UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API naive_surface_nets(
  const float* sdf,
  const int size,
  float* vertices,
  float* normals,
  float* tangents,
  int* triangles,
  float* bounds)
{
  const std::span<const float> sdf_span(sdf, size * size * size);
  std::span<vec3> vertices_span(reinterpret_cast<vec3*>(vertices), size * size * size);
  std::span<vec3> normals_span(reinterpret_cast<vec3*>(normals), size * size * size);
  std::span<vec4> tangents_span(reinterpret_cast<vec4*>(tangents), size * size * size);
  std::span<int> triangles_span(triangles, size * size * size * 18);
  std::span<vec3> bounds_span(reinterpret_cast<vec3*>(bounds), 2);
  dynmesh::naive_surface_nets_impl(sdf_span, size, vertices_span, normals_span, tangents_span, triangles_span, bounds_span);
}

} // namespace dynmesh
