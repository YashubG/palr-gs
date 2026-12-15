import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "p3d_shim"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pytorch3d import transforms as T  # noqa: E402
from pytorch3d.ops import knn_points  # noqa: E402
from palr.losses import _aa_to_mat  # noqa: E402


def test_shim_rotations_consistent():
    aa = torch.randn(300, 3)
    R = T.axis_angle_to_matrix(aa)
    assert torch.allclose(R, _aa_to_mat(aa), atol=1e-5)
    assert torch.allclose(T.axis_angle_to_matrix(T.matrix_to_axis_angle(R)), R, atol=1e-4)
    q = T.matrix_to_quaternion(R)
    assert torch.allclose(T.quaternion_to_matrix(q), R, atol=1e-5)


def test_shim_knn():
    x = torch.randn(1, 500, 3)
    d, i, _ = knn_points(x, x, K=3)
    assert torch.all(i[0, :, 0] == torch.arange(500))
    assert torch.all(d[..., 1:] >= d[..., :-1])
