import logging


import torch


LOGGER = logging.getLogger("__pymde__")


# PyTorch has an inneficient implementation of the 2-norm; this
# implementation is about 2x faster on a GPU.
class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        norm_x = x.pow(2).sum(dim=1).sqrt()
        ctx.save_for_backward(x, norm_x)
        return norm_x

    @staticmethod
    def backward(ctx, grad_output):
        x, norm_x = ctx.saved_tensors
        grad_output = grad_output.unsqueeze(1)
        norm_x = norm_x.unsqueeze(1)
        grad_input = x.mul(grad_output).div(norm_x)
        grad_input[torch.isnan(grad_input)] = 0.0
        return grad_input


_norm = _Norm.apply


def _gather_indices(idx, m):
    return idx[:, None].expand(idx.shape[0], m)


class _AverageDistortion(torch.autograd.Function):

    @staticmethod
    def forward(ctx, X, f, lhs, rhs):
        # Compute embedded distances between pairs (lhs[i], rhs[i])
        diff = X[lhs] - X[rhs]
        embedded_dist = _norm(diff)
        
        # Compute original distances
        original_dist = f(lhs, rhs)
        
        # Compute distortion (squared difference)
        distortion = (embedded_dist - original_dist).pow(2)
        
        # Save for backward
        ctx.save_for_backward(X, diff, embedded_dist, original_dist, lhs, rhs)
        
        return distortion.mean()

    @staticmethod
    def backward(ctx, grad_output):
        X, diff, embedded_dist, original_dist, lhs, rhs = ctx.saved_tensors
        
        # Compute the gradient of distortion with respect to embedded_dist
        # d(distortion)/d(embedded_dist) = 2 * (embedded_dist - original_dist) / n
        n = lhs.shape[0]
        grad_embedded = 2.0 * (embedded_dist - original_dist) / n
        
        # Expand grad_embedded to match diff shape
        grad_embedded = grad_embedded.unsqueeze(1)
        
        # Compute gradient of embedded_dist with respect to X
        # embedded_dist = ||diff||, where diff = X[lhs] - X[rhs]
        # d(||diff||)/d(X) = diff / ||diff||
        grad_norm = diff / embedded_dist.unsqueeze(1)
        grad_norm[torch.isnan(grad_norm)] = 0.0
        
        # Chain rule: d(distortion)/d(X) = d(distortion)/d(embedded_dist) * d(embedded_dist)/d(X)
        grad_diff = grad_embedded * grad_norm
        
        # Initialize gradient for X
        grad_X = torch.zeros_like(X)
        
        # Accumulate gradients for lhs indices (positive contribution)
        grad_X.index_add_(0, lhs, grad_diff)
        
        # Accumulate gradients for rhs indices (negative contribution)
        grad_X.index_add_(0, rhs, -grad_diff)
        
        # Scale by grad_output (which is 1.0 for typical use case)
        grad_X = grad_X * grad_output
        
        return grad_X, None, None, None


_average_distortion = _AverageDistortion.apply


class _ProjectGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, constraint):
        ctx.constraint = constraint
        ctx.X = X
        return X

    @staticmethod
    def backward(ctx, grad_output):
        return (
            ctx.constraint.project_onto_tangent_space(
                ctx.X, grad_output, inplace=False
            ),
            None,
        )


_project_gradient = _ProjectGradient.apply
