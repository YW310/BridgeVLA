"""Exercise PyTorch and BridgeVLA's native point renderer on each visible GPU."""

import torch
from pytorch3d.ops import knn_points

from point_renderer.rvt_renderer import RVTBoxRenderer


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch could not initialize CUDA")

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    for index in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{index}")
        with torch.cuda.device(device):
            matrix = torch.ones((16, 16), device=device)
            torch.testing.assert_close(matrix @ matrix, torch.full_like(matrix, 16))

            renderer = RVTBoxRenderer(img_size=(16, 16), radius=None, device=str(device))
            points = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3]], device=device)
            colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device)
            neighbors = knn_points(points[None], points[None], K=1)
            torch.testing.assert_close(neighbors.dists, torch.zeros_like(neighbors.dists))
            images = renderer(points, colors, positive_depth_only=True)
            assert images.shape == (renderer.num_img, 16, 16, 4)
            assert torch.isfinite(images).all().item()
            assert (images[..., :3] > 0).any().item(), "No points reached the rendered image"
            torch.cuda.synchronize(device)

        print(f"GPU {index} {torch.cuda.get_device_name(index)} passed matmul, nearest neighbors, and point rendering")


if __name__ == "__main__":
    main()
