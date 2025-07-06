import torch
import numpy as np
from core.new_tensor import Tensor
from core.Function import Tanh, Sigmoid, Relu, LeakyReLU, Softmax

np.random.seed(0)
torch.manual_seed(0)

def compare_activation(name, my_fn, torch_fn, input_shape=(3, 5), atol=1e-5, rtol=1e-4):
    print(f"\nTesting {name}...")
    
    # Generate random input
    x_np = np.random.randn(*input_shape).astype(np.float32)

    # --- Custom framework ---
    x_my = Tensor(x_np, requires_grad=True)
    out_my = my_fn(x_my)
    loss_my = out_my.data.sum()
    out_my.backward(np.ones_like(out_my.data))
    grad_my = x_my.grad

    # --- PyTorch ---
    x_torch = torch.tensor(x_np, requires_grad=True)
    out_torch = torch_fn(x_torch)
    loss_torch = out_torch.sum()
    loss_torch.backward()
    grad_torch = x_torch.grad.detach().numpy()
    
    # --- Compare ---
    same_forward = np.allclose(out_my.data, out_torch.detach().numpy(), rtol=rtol, atol=atol)
    same_grad = np.allclose(grad_my, grad_torch, rtol=rtol, atol=atol)

    print(f"Forward match: {same_forward}")
    print(f"Grad match:    {same_grad}")

    if not same_forward:
        print("Diff in forward:\n", out_my.data - out_torch.detach().numpy())

    if not same_grad:
        print("Diff in grad:\n", grad_my - grad_torch)

# Run tests
compare_activation("Tanh", Tanh(), torch.tanh)
compare_activation("Sigmoid", Sigmoid(), torch.sigmoid)
compare_activation("ReLU", Relu(), torch.relu)
compare_activation("LeakyReLU", LeakyReLU(0.01), lambda x: torch.nn.functional.leaky_relu(x, 0.01))
compare_activation("Softmax", Softmax(), lambda x: torch.nn.functional.softmax(x, dim=1))
