"""
L-BFGS, but with constraints.

Based on the official PyTorch implementation.
"""

import numpy as np
import torch
from functools import reduce


from pymde.util import SolverError


def _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds=None):
    # ported from https://github.com/torch/optim/blob/master/polyinterp.lua
    # Compute bounds of interpolation area
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if x1 <= x2 else (x2, x1)

    # Code for most common case: cubic interpolation of 2 points
    #   w/ function and derivative values for both
    # Solution in this case (where x2 is the farthest point):
    #   d1 = g1 + g2 - 3*(f1-f2)/(x1-x2);
    #   d2 = sqrt(d1^2 - g1*g2);
    #   min_pos = x2 - (x2 - x1)*((g2 + d2 - d1)/(g2 - g1 + 2*d2));
    #   t_new = min(max(min_pos,xmin_bound),xmax_bound);
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1**2 - g1 * g2
    if d2_square >= 0:
        d2 = d2_square.sqrt()
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    else:
        return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe(
    obj_func,
    x,
    t,
    d,
    f,
    g,
    gtd,
    c1=1e-4,
    c2=0.9,
    tolerance_change=1e-9,
    max_ls=25,
):
    # ported from https://github.com/torch/optim/blob/master/lswolfe.lua
    d_norm = d.abs().max()
    g = g.clone(memory_format=torch.contiguous_format)
    for _ in range(10):
        # evaluate objective and gradient using initial step
        # backtrack until the step stays in the domain
        f_new, g_new = obj_func(x, t, d)
        if (
            np.isnan(f_new).any()
            or np.isinf(f_new).any()
            or torch.isnan(g_new).any()
            or torch.isinf(g_new).any()
        ):
            t *= 0.5
        else:
            break
    if np.isnan(f_new).any():
        raise SolverError("Function evaluation returned NaN.")
    elif np.isinf(f_new).any():
        raise SolverError("Function evaluation returned inf.")
    elif torch.isnan(g_new).any():
        raise SolverError("Gradient evaluation returned NaN.")
    elif torch.isinf(g_new).any():
        raise SolverError("Gradient evaluation returned inf.")
    ls_func_evals = 1
    gtd_new = g_new.dot(d)

    # bracket an interval containing a point satisfying the Wolfe criteria
    t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        # check conditions
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [
                g_prev,
                g_new.clone(memory_format=torch.contiguous_format),
            ]
            bracket_gtd = [gtd_prev, gtd_new]
            break

        if abs(gtd_new) <= -c2 * gtd:
            bracket = [t]
            bracket_f = [f_new]
            bracket_g = [g_new]
            done = True
            break

        if gtd_new >= 0:
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [
                g_prev,
                g_new.clone(memory_format=torch.contiguous_format),
            ]
            bracket_gtd = [gtd_prev, gtd_new]
            break

        # interpolate
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(
            t_prev,
            f_prev,
            gtd_prev,
            t,
            f_new,
            gtd_new,
            bounds=(min_step, max_step),
        )

        # next step
        t_prev = tmp
        f_prev = f_new
        g_prev = g_new.clone(memory_format=torch.contiguous_format)
        gtd_prev = gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = g_new.dot(d)
        ls_iter += 1

    # reached max number of iterations?
    if ls_iter == max_ls:
        bracket = [0, t]
        bracket_f = [f, f_new]
        bracket_g = [g, g_new]

    # zoom phase: we now have a point satisfying the criteria, or
    # a bracket around it. We refine the bracket until we find the
    # exact point satisfying the criteria
    insuf_progress = False
    # find high and low points in bracket
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        # line-search bracket is so small
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break

        # compute new trial value
        t = _cubic_interpolate(
            bracket[0],
            bracket_f[0],
            bracket_gtd[0],
            bracket[1],
            bracket_f[1],
            bracket_gtd[1],
        )

        # test that we are making sufficient progress:
        # in case `t` is so close to boundary, we mark that we are making
        # insufficient progress, and if
        #   + we have made insufficient progress in the last step, or
        #   + `t` is at one of the boundary,
        # we will move `t` to a position which is `0.1 * len(bracket)`
        # away from the nearest boundary point.
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            # interpolation close to boundary
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                # evaluate at 0.1 away from boundary
                if abs(t - max(bracket)) < abs(t - min(bracket)):
                    t = max(bracket) - eps
                else:
                    t = min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False

        # Evaluate new point
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = g_new.dot(d)
        ls_iter += 1

        if np.isnan(f_new) or (
            f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]
        ):
            # Armijo condition not satisfied or not lower than lowest point
            bracket[high_pos] = t
            bracket_f[high_pos] = f_new
            bracket_g[high_pos] = g_new.clone(
                memory_format=torch.contiguous_format
            )
            bracket_gtd[high_pos] = gtd_new
            low_pos, high_pos = (
                (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
            )
        else:
            if abs(gtd_new) <= -c2 * gtd:
                # Wolfe conditions satisfied
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                # old high becomes new low
                bracket[high_pos] = bracket[low_pos]
                bracket_f[high_pos] = bracket_f[low_pos]
                bracket_g[high_pos] = bracket_g[low_pos]
                bracket_gtd[high_pos] = bracket_gtd[low_pos]

            # new point becomes new low
            bracket[low_pos] = t
            bracket_f[low_pos] = f_new
            bracket_g[low_pos] = g_new.clone(
                memory_format=torch.contiguous_format
            )
            bracket_gtd[low_pos] = gtd_new

    # TODO(akshayka): Fix the line search to handle infinite values / nans.
    # The line search rarely fails, even with non-differentiable objectives,
    # but sometimes it can (for example, when the objective has an aggressive
    # barrier)
    line_search_failed = np.isnan(f_new)
    try:
        t = bracket[low_pos]
        f_new = bracket_f[low_pos]
        g_new = bracket_g[low_pos]
    except IndexError:
        t = 1.0
        line_search_failed = True

    if line_search_failed:
        while t > 1e-8:
            t *= 0.8
            f_new, g_new = obj_func(x, t, d)
            if np.isnan(f_new):
                continue
            elif f_new < f + c1 * t * gtd:
                break
    if np.isnan(f_new):
        t = 0.0
        f_new, g_new = obj_func(x, t, d)

    return f_new, g_new, t, ls_func_evals


class LBFGS(torch.optim.Optimizer):
    """Implements L-BFGS algorithm, heavily inspired by `minFunc
    <https://www.cs.ubc.ca/~schmidtm/Software/minFunc.html>`.

    .. warning::
        This optimizer doesn't support per-parameter options and parameter
        groups (there can be only one).

    .. warning::
        Right now all parameters have to be on a single device. This will be
        improved in the future.

    .. note::
        This is a very memory intensive optimizer (it requires additional
        ``param_bytes * (history_size + 1)`` bytes). If it doesn't fit in
        memory try reducing the history size, or use a different algorithm.

    Arguments:
        lr (float): learning rate (default: 1)
        max_iter (int): maximal number of iterations per optimization step
            (default: 20)
        max_eval (int): maximal number of function evaluations per optimization
            step (default: max_iter * 1.25).
        tolerance_grad (float): termination tolerance on first order optimality
            (default: 1e-5).
        tolerance_change (float): termination tolerance on function
            value/parameter changes (default: 1e-9).
        history_size (int): update history size (default: 100).
        line_search_fn (str): either 'strong_wolfe' or None (default: None).
        callback (fn): called after first closure evaluation (loss, grad args)
        project_callback (fn): takes candidate iterate and returns a
           candidate
        use_cached_loss (bool): whether the use the loss/gradient computed
            at the end of the previous iteration.
    """

    def __init__(self, params, lr=1, max_iter=20, max_eval=None,
        tolerance_grad=1e-07, tolerance_change=1e-09, history_size=100,
        line_search_fn=None, callback=None, project_callback=None,
        use_cached_loss=False):
        if max_eval is None:
            max_eval = max_iter * 1.25
        defaults = dict(
            lr=lr,
            max_iter=max_iter,
            max_eval=max_eval,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            history_size=history_size,
            line_search_fn=line_search_fn,
            callback=callback,
            project_callback=project_callback,
            use_cached_loss=use_cached_loss,
        )
        super(LBFGS, self).__init__(params, defaults)

        if len(self.param_groups) != 1:
            raise ValueError(
                "LBFGS doesn't support per-parameter options "
                "(parameter groups)"
            )

        self._params = self.param_groups[0]['params']
        if not self._params:
            raise ValueError("LBFGS got an empty parameter list")
        
        # Validate that all parameters are on the same device
        first_param = self._params[0]
        device = first_param.device
        for p in self._params:
            if p.device != device:
                raise ValueError(
                    "LBFGS only supports parameters on the same device"
                )

    def _numel(self):
        return sum(p.numel() for p in self._params)

    def _gather_flat_grad(self):
        views = []
        for p in self._params:
            if p.grad is None:
                # Zero gradient for parameters without grad
                views.append(p.new_zeros(p.numel()))
            else:
                view = p.grad.data.view(-1)
                views.append(view)
        return torch.cat(views, 0)

    def _add_grad(self, step_size, update):
        offset = 0
        for p in self._params:
            numel = p.numel()
            # View as to avoid redundant copy
            p.data.add_(update[offset:offset + numel], alpha=step_size)
            offset += numel
        assert offset == self._numel()

    def _clone_param(self):
        return [p.clone(memory_format=torch.contiguous_format) for p in self._params]

    def _set_param(self, params_data):
        for p, data in zip(self._params, params_data):
            p.data.copy_(data)

    def _directional_evaluate(self, closure, x, t, d, project_callback):
        """Evaluate objective function f(x + t*d) and return f and gradient."""
        # Apply projection if provided
        if project_callback is not None:
            x_proj = project_callback(x + t * d)
        else:
            x_proj = x + t * d
        
        # Set the parameters to the candidate point
        self._set_param(x_proj)
        
        # Evaluate the closure
        loss = closure()
        
        # Get the flat gradient
        grad = self._gather_flat_grad()
        
        return loss, grad

    @torch.no_grad()
    def reset(self):
        for group in self.param_groups:
            group['state'] = {
                'func_evals': 0,
                'iter': 0,
            }

    @torch.no_grad()
    def step(self, closure):
        """Performs a single optimization step.

        Arguments:
            closure (callable): A closure that reevaluates the model
                and returns the loss.
        """
        assert len(self.param_groups) == 1
        
        group = self.param_groups[0]
        lr = group['lr']
        max_iter = group['max_iter']
        max_eval = group['max_eval']
        tolerance_grad = group['tolerance_grad']
        tolerance_change = group['tolerance_change']
        history_size = group['history_size']
        line_search_fn = group['line_search_fn']
        callback = group['callback']
        project_callback = group['project_callback']
        use_cached_loss = group['use_cached_loss']
        
        # Initialize state if needed
        state = self.param_groups[0].get('state', {})
        
        # Initial function evaluation
        if 'prev_loss' not in state:
            # First iteration - evaluate the initial loss
            self._set_param(self._clone_param())
            loss = closure()
            grad = self._gather_flat_grad()
            state['func_evals'] = 1
            state['prev_loss'] = loss
            state['prev_grad'] = grad.clone(memory_format=torch.contiguous_format)
            state['prev_params'] = self._clone_param()
        else:
            # Use cached loss from previous iteration
            loss = state['prev_loss']
            grad = state['prev_grad']
        
        # Check for convergence based on gradient norm
        grad_norm = grad.norm()
        if grad_norm < tolerance_grad:
            return loss
        
        # Initial direction is negative gradient
        d = grad.new_zeros(grad.size(0))
        d.copy_(-grad)
        
        # History for L-BFGS
        if 'old_dirs' not in state:
            state['old_dirs'] = []
            state['old_grads'] = []
        
        # Function evaluation counter
        func_evals = state.get('func_evals', 0)
        
        # Iteration counter
        iter_num = 0
        
        # Main L-BFGS loop
        while iter_num < max_iter and func_evals < max_eval:
            iter_num += 1
            
            # Compute the search direction using two-loop recursion
            # This computes H * g where H is the inverse Hessian approximation
            d.copy_(-grad)
            
            # Two-loop recursion to compute the search direction
            # This is the key L-BFGS computation
            if len(state['old_dirs']) > 0:
                # Collect old directions and gradients
                old_dirs = state['old_dirs']
                old_grads = state['old_grads']
                
                # Compute the scalars rho_i
                # rho_i = 1 / (s_i^T * y_i) where s_i = x_{i+1} - x_i, y_i = g_{i+1} - g_i
                # We compute this on the fly in the backward pass
                
                # Go backward through history
                for i in range(len(old_dirs) - 1, -1, -1):
                    s_i = old_dirs[i]
                    y_i = old_grads[i]
                    
                    # Compute rho_i
                    rho_i = 1.0 / s_i.dot(y_i)
                    if torch.isnan(rho_i) or torch.isinf(rho_i):
                        rho_i = 0.0
                    
                    # Compute alpha_i = rho_i * s_i^T * d
                    alpha_i = rho_i * s_i.dot(d)
                    
                    # Update d = d - alpha_i * y_i
                    d.sub_(y_i, alpha=alpha_i)
                
                # Scale the initial direction
                # Use the most recent curvature pair to compute the scaling
                if len(old_dirs) > 0:
                    s_new = old_dirs[-1]
                    y_new = old_grads[-1]
                    s_dot_y = s_new.dot(y_new)
                    if s_dot_y > 1e-10:
                        gamma = s_dot_y / y_new.dot(y_new)
                        if not torch.isnan(gamma) and not torch.isinf(gamma):
                            d.mul_(gamma)
                
                # Go forward through history
                for i in range(len(old_dirs)):
                    s_i = old_dirs[i]
                    y_i = old_grads[i]
                    
                    # Compute rho_i
                    rho_i = 1.0 / s_i.dot(y_i)
                    if torch.isnan(rho_i) or torch.isinf(rho_i):
                        rho_i = 0.0
                    
                    # Compute beta = rho_i * y_i^T * d
                    beta = rho_i * y_i.dot(d)
                    
                    # Update d = d + (alpha_i - beta) * s_i
                    alpha_i = rho_i * s_i.dot(-grad + state.get('prev_grad', grad))
                    d.add_(s_i, alpha=alpha_i - beta)
            
            # Store the initial gradient
            gtd = grad.dot(d)
            
            # Check if search direction is descent direction
            if gtd > -tolerance_change:
                # If not a descent direction, use gradient descent
                d.copy_(-grad)
                gtd = grad.dot(d)
            
            # Save initial state for line search
            x_init = self._clone_param()
            f_init = loss
            g_init = grad.clone(memory_format=torch.contiguous_format)
            
            # Perform line search
            if line_search_fn == "strong_wolfe":
                # Use strong Wolfe line search
                def obj_func(x, t, d):
                    return self._directional_evaluate(
                        closure, x, t, d, project_callback
                    )
                
                # Get flat parameter representation
                x_flat = torch.cat([p.view(-1) for p in x_init])
                
                # Run strong Wolfe line search
                f_new, g_new, t, ls_func_evals = _strong_wolfe(
                    obj_func,
                    x_flat,
                    1.0,  # initial step size
                    d,
                    f_init,
                    g_init,
                    gtd,
                )
                
                func_evals += ls_func_evals
                
                # Update parameters
                x_new = x_flat + t * d
                self._set_param(x_new)
                
                # Get new loss and gradient
                loss = f_new
                grad = g_new
                
            else:
                # Simple backtracking line search
                t = 1.0
                while True:
                    # Apply step
                    x_new = [x_i + t * d_i for x_i, d_i in zip(x_init, d)]
                    
                    if project_callback is not None:
                        x_new = project_callback(x_new)
                    
                    self._set_param(x_new)
                    
                    loss = closure()
                    func_evals += 1
                    
                    # Check Armijo condition
                    if loss <= f_init + 1e-4 * t * gtd:
                        break
                    
                    t *= 0.5
                    
                    if t < 1e-10:
                        break
                
                grad = self._gather_flat_grad()
            
            # Check for convergence
            g_new = grad
            if abs(loss - f_init) < tolerance_change:
                break
            
            grad_norm = g_new.norm()
            if grad_norm < tolerance_grad:
                break
            
            # Update history
            # Compute s = x_new - x_old and y = g_new - g_old
            x_old_flat = torch.cat([p.view(-1) for p in state.get('prev_params', x_init)])
            x_new_flat = torch.cat([p.view(-1) for p in self._clone_param()])
            s = x_new_flat - x_old_flat
            y = g_new - state.get('prev_grad', g_init)
            
            # Only update if s^T * y > 0 (positive curvature)
            s_dot_y = s.dot(y)
            if s_dot_y > 1e-10:
                state['old_dirs'].append(s)
                state['old_grads'].append(y)
                
                # Limit history size
                if len(state['old_dirs']) > history_size:
                    state['old_dirs'].pop(0)
                    state['old_grads'].pop(0)
            
            # Update state
            state['prev_loss'] = loss
            state['prev_grad'] = grad.clone(memory_format=torch.contiguous_format)
            state['prev_params'] = self._clone_param()
            state['func_evals'] = func_evals
            
            # Run callback if provided
            if callback is not None:
                callback(loss, grad)
        
        # Store state
        self.param_groups[0]['state'] = state
        
        return loss
