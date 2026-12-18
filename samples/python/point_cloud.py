import numpy as np
import cv2 as cv

vertices, normals, _ = cv.loadPointCloud("../data/teapot.obj")
vertices = vertices.reshape(-1, 3)
print(vertices)

color = [1.0, 1.0, 0.0]
colors = np.tile(color, (vertices.shape[0], 1))
obj_pts = np.concatenate((vertices, colors), axis=1)
obj_pts= np.float32(obj_pts)

cv.viz3d.showPoints("window", "points", obj_pts)
cv.viz3d.setGridVisible("window", True)

cv.waitKey(0)

vertices, indices = cv.loadMesh("../data/teapot.obj")[:2]
vertices = vertices.reshape(-1, 3)
# showMesh2 takes one vertex per row, grouped in triangles, so expand the faces
triangles = np.concatenate([np.asarray(face).ravel() for face in indices])
mesh = np.float32(vertices[triangles])

cv.viz3d.showMesh2("window", "mesh", mesh)

cv.waitKey(0)
