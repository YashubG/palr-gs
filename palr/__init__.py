"""PALR: Pose-Augmented Local Rigidity regularisation for animatable 3D Gaussian avatars."""
from .losses import (
    knn_graph,
    skinning_affinity,
    isometry_loss,
    volume_loss,
    edge_strain,
    sample_augmented_poses,
)
