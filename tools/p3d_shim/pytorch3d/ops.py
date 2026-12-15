from collections import namedtuple

import torch

_KNN = namedtuple("KNN", "dists idx knn")


@torch.no_grad()
def knn_points(p1, p2, K=1, return_nn=False, chunk=2048, **kwargs):
    """Brute-force kNN, same outputs as pytorch3d.ops.knn_points (squared dists, sorted)."""
    assert p1.shape[0] == p2.shape[0]
    d_all, i_all = [], []
    for b in range(p1.shape[0]):
        ds, ids = [], []
        for s in range(0, p1.shape[1], chunk):
            d = torch.cdist(p1[b, s : s + chunk].float(), p2[b].float()).square()
            v, i = d.topk(K, dim=1, largest=False)
            ds.append(v); ids.append(i)
        d_all.append(torch.cat(ds)); i_all.append(torch.cat(ids))
    dists, idx = torch.stack(d_all), torch.stack(i_all)
    nn = None
    if return_nn:
        nn = torch.stack([p2[b][idx[b]] for b in range(p2.shape[0])])
    return _KNN(dists, idx, nn)
