#!/usr/bin/env python
'''
Point cloud and mesh visualization with viz3d.

Usage:
    point_cloud.py <mesh.obj>

The input should be a triangulated .OBJ file (each face has three vertices).
'''

import sys

import numpy as np
import cv2 as cv


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]

    vertices, normals, _ = cv.loadPointCloud(path)
    if vertices is None or len(vertices) == 0:
        print("Could not load a point cloud from", path)
        sys.exit(1)
    vertices = vertices.reshape(-1, 3)
    print(vertices)

    color = [1.0, 1.0, 0.0]
    colors = np.tile(color, (vertices.shape[0], 1))
    obj_pts = np.concatenate((vertices, colors), axis=1)
    obj_pts = np.float32(obj_pts)

    cv.viz3d.showPoints("window", "points", obj_pts)
    cv.viz3d.setGridVisible("window", True)

    cv.waitKey(0)

    vertices, indices = cv.loadMesh(path)[:2]
    vertices = vertices.reshape(-1, 3)
    # showMesh2 takes one vertex per row, grouped in triangles, so expand the faces
    triangles = np.concatenate([np.asarray(face).ravel() for face in indices])
    mesh = np.float32(vertices[triangles])

    cv.viz3d.showMesh2("window", "mesh", mesh)

    cv.waitKey(0)


if __name__ == '__main__':
    main()
