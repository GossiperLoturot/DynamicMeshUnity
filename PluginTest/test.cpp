#include "pch.h"

#include "../Plugin/dynmesh.h"

TEST(test, plane)
{
  const int size = 16;
  const float plane_y = (size - 1) / 2.0f;

  std::vector<float> sdf(size * size * size);
  for (int z = 0; z < size; ++z)
  {
    for (int y = 0; y < size; ++y)
    {
      for (int x = 0; x < size; ++x)
      {
        sdf[x + y * size + z * size * size] = static_cast<float>(y) - plane_y;
      }
    }
  }

  std::vector<float> vertices(size * size * size * 3, 0.0f);
  std::vector<float> normals(size * size * size * 3, 0.0f);
  std::vector<float> tangents(size * size * size * 4, 0.0f);
  std::vector<int> triangles(size * size * size * 6, 0);
  std::vector<float> bounds(6, 0.0f);

  dynmesh::naive_surface_nets(sdf.data(), size, vertices.data(), normals.data(), tangents.data(), triangles.data(), bounds.data());
}

TEST(test, empty_space)
{
  const int size = 16;

  std::vector<float> sdf(size * size * size, 1.0f);

  std::vector<float> vertices(size * size * size * 3, 0.0f);
  std::vector<float> normals(size * size * size * 3, 0.0f);
  std::vector<float> tangents(size * size * size * 4, 0.0f);
  std::vector<int> triangles(size * size * size * 6, 0);
  std::vector<float> bounds(6, 0.0f);

  dynmesh::naive_surface_nets(sdf.data(), size, vertices.data(), normals.data(), tangents.data(), triangles.data(), bounds.data());
}

TEST(test, full_space)
{
  const int size = 16;

  std::vector<float> sdf(size * size * size, -1.0f);

  std::vector<float> vertices(size * size * size * 3, 0.0f);
  std::vector<float> normals(size * size * size * 3, 0.0f);
  std::vector<float> tangents(size * size * size * 4, 0.0f);
  std::vector<int> triangles(size * size * size * 6, 0);
  std::vector<float> bounds(6, 0.0f);

  dynmesh::naive_surface_nets(sdf.data(), size, vertices.data(), normals.data(), tangents.data(), triangles.data(), bounds.data());
}
