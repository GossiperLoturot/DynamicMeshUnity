#pragma once

#include "pch.h"

#include "IUnityInterface.h"

namespace dynmesh {

extern "C" void UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API naive_surface_nets(
  const float *sdf,
  const int size,
  float *vertices,
  float *normals,
  float *tangents,
  int *triangles,
  float *bounds
);

} // namespace dynmesh
