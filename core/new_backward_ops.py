import numpy as np
import weakref

class Node:
    def __init__(self):
        self.saved_data: dict = {}
        self.next_functions: list = []
        self.tensor = None

    def apply(self, grad_output):
        raise NotImplementedError


class NopNode(Node):
    def __init__(self):
        super().__init__()
        self.name = "NopNode"

    def apply(self, grad):
        return []


class leaf_Node(Node):
    def __init__(self, tensor):
        super().__init__()
        self.name = "leaf"
        self.tensor = tensor

    def apply(self, grad):
        tensor = self.tensor()
        if tensor is not None:
            tensor.assign_grad(grad)
        return []


def reduce_grad(grad, target_shape):
    if grad.shape == ():  # scalar gradient
        return np.ones(target_shape, dtype=grad.dtype) * grad
    ndim_diff = len(grad.shape) - len(target_shape)
    target_shape_extended = (1,) * ndim_diff + target_shape
    reduce_axes = tuple(
        i for i, (t_dim, g_dim) in enumerate(zip(target_shape_extended, grad.shape))
        if t_dim == 1 and g_dim > 1
    )
    if reduce_axes:
        grad = grad.sum(axis=reduce_axes, keepdims=True)
    return grad.reshape(target_shape)


def reduce_if_needed(grad, target):
    from core.new_tensor import Tensor
    if isinstance(target, Tensor):
        shape = target.shape
    elif isinstance(target, tuple):
        shape = target
    elif hasattr(target, 'shape'):
        shape = target.shape
    else:
        raise TypeError(f"Invalid target type for reduce_grad: {type(target)}")
    if grad.shape != shape:
        return reduce_grad(grad, shape)
    return grad


class ADD(Node):
    def __init__(self):
        super().__init__()
        self.name = "ADD"

    def apply(self, grad):
        a_shape = self.saved_data["shape_a"]
        b_shape = self.saved_data["shape_b"]
        return [
            reduce_if_needed(grad, a_shape),
            reduce_if_needed(grad, b_shape),
        ]


class SUB(Node):
    def __init__(self):
        super().__init__()
        self.name = "SUB"

    def apply(self, grad):
        a_shape = self.saved_data["shape_a"]
        b_shape = self.saved_data["shape_b"]
        return [
            reduce_if_needed(grad, a_shape),
            reduce_if_needed(-grad, b_shape),
        ]


class MUL(Node):
    def __init__(self):
        super().__init__()
        self.name = "MUL"

    def apply(self, grad):
        a = self.saved_data["a"]
        b = self.saved_data["b"]
        return [
            reduce_if_needed(grad * b, a),
            reduce_if_needed(grad * a, b),
        ]


class DIV(Node):
    def __init__(self):
        super().__init__()
        self.name = "DIV"

    def apply(self, grad):
        a = self.saved_data["a"]
        b = self.saved_data["b"]
        return [
            reduce_if_needed(grad / b, a),
            reduce_if_needed(-grad * a / (b ** 2), b),
        ]


class POW(Node):
    def __init__(self):
        super().__init__()
        self.name = "POW"

    def apply(self, grad):
        a = self.saved_data["a"]
        power = self.saved_data["power"]
        return [grad * power * (a ** (power - 1))]


class MATMUL(Node):
    def __init__(self):
        super().__init__()
        self.name = "MATMUL"

    def apply(self, grad):
        a = self.saved_data["a"]
        b = self.saved_data["b"]
        a_axes = list(range(a.ndim))
        b_axes = list(range(b.ndim))
        a_axes[-2], a_axes[-1] = a_axes[-1], a_axes[-2]
        b_axes[-2], b_axes[-1] = b_axes[-1], b_axes[-2]
        grad_a = grad @ np.transpose(b, b_axes)
        grad_b = np.transpose(a, a_axes) @ grad
        return [grad_a, grad_b]


class NEG(Node):
    def __init__(self):
        super().__init__()
        self.name = "NEG"

    def apply(self, grad):
        return [-grad]


class LOG(Node):
    def __init__(self):
        super().__init__()
        self.name = "LOG"

    def apply(self, grad):
        a = self.saved_data["a"]
        return [grad / (a + 1e-8)]


class TANH(Node):
    def __init__(self):
        super().__init__()
        self.name = "TANH"

    def apply(self, grad):
        out = self.saved_data["out"]
        return [grad * (1 - out ** 2)]


class SIGMOID(Node):
    def __init__(self):
        super().__init__()
        self.name = "SIGMOID"

    def apply(self, grad):
        out = self.saved_data["out"]
        return [grad * out * (1 - out)]


class RELU(Node):
    def __init__(self):
        super().__init__()
        self.name = "RELU"

    def apply(self, grad):
        x = self.saved_data["x"]
        return [grad * (x > 0).astype(x.dtype)]


class LEAKY_RELU(Node):
    def __init__(self):
        super().__init__()
        self.name = "LEAKY_RELU"

    def apply(self, grad):
        x = self.saved_data["x"]
        alpha = self.saved_data["alpha"]
        dx = np.ones_like(x)
        dx[x <= 0] = alpha
        return [grad * dx]


class SOFTMAX(Node):
    def __init__(self):
        super().__init__()
        self.name = "SOFTMAX"

    def apply(self, grad):
        s = self.saved_data["s"]
        axis = self.saved_data["axis"]
        return [s * (grad - np.sum(grad * s, axis=axis, keepdims=True))]



class RESHAPE(Node):
    def __init__(self):
        super().__init__()
        self.name = "RESHAPE"

    def apply(self, grad):
        return [grad.reshape(self.saved_data["original_shape"])]


class TRANSPOSE(Node):
    def __init__(self):
        super().__init__()
        self.name = "TRANSPOSE"

    def apply(self, grad):
        axes = self.saved_data["axes"]
        if axes is None:
            return [grad.transpose()]
        inv_axes = [0] * len(axes)
        for i, ax in enumerate(axes):
            inv_axes[ax] = i
        return [grad.transpose(inv_axes)]


class SUM(Node):
    def __init__(self):
        super().__init__()
        self.name = "SUM"

    def apply(self, grad):
        axis = self.saved_data["axis"]
        keepdims = self.saved_data["keepdims"]
        x = self.saved_data["x"]
        grad_exp = grad
        if not keepdims and axis is not None:
            grad_exp = np.expand_dims(grad, axis)
        return [np.ones_like(x) * grad_exp]


class GETITEM(Node):
    def __init__(self):
        super().__init__()
        self.name = "GETITEM"

    def apply(self, grad):
        key = self.saved_data["key"]
        shape = self.saved_data["original_shape"]
        full_grad = np.zeros(shape, dtype=grad.dtype)
        full_grad[key] = grad
        return [full_grad]


class MAX(Node):
    def __init__(self):
        super().__init__()
        self.name = "MAX"

    def apply(self, grad):
        a = self.saved_data["a"]
        axis = self.saved_data["axis"]
        keepdims = self.saved_data["keepdims"]
        max_data = self.saved_data["max_data"]
        if not keepdims and axis is not None:
            grad = np.expand_dims(grad, axis)
        max_mask = (a == np.max(a, axis=axis, keepdims=True)) if axis is not None else (a == max_data)
        num_max = np.sum(max_mask, axis=axis, keepdims=True)
        return [max_mask * grad / num_max]



class AS_STRIDED(Node):
    def __init__(self):
        super().__init__()
        self.name = "AS_STRIDED"

    def apply(self, grad):
        shape = self.saved_data["shape"]
        strides = self.saved_data["strides"]
        base = self.saved_data["base"]
        grad_input = np.zeros_like(base)
        view = np.lib.stride_tricks.as_strided(grad_input, shape=shape, strides=strides)
        view[...] += grad
        return [grad_input]


class CLIP(Node):
    def __init__(self):
        super().__init__()
        self.name = "CLIP"

    def apply(self, grad):
        x = self.saved_data["input"]
        min_val = self.saved_data["min"]
        max_val = self.saved_data["max"]
        mask = (x >= min_val) & (x <= max_val)
        return [grad * mask]




class SPLIT(Node):
    _grads_cache = {}

    def __init__(self):
        super().__init__()
        self.name = "SPLIT"

    def apply(self, grad):
        original_tensor_id = self.saved_data["original_tensor_id"]
        axis = self.saved_data["axis"]
        num_splits = self.saved_data["num_splits"]
        index = self.saved_data["index"]

        key = (original_tensor_id, axis)

        if key not in SPLIT._grads_cache:
            SPLIT._grads_cache[key] = [None] * num_splits

        SPLIT._grads_cache[key][index] = grad

        if all(g is not None for g in SPLIT._grads_cache[key]):
            full_grad = np.concatenate(SPLIT._grads_cache[key], axis=axis)
            del SPLIT._grads_cache[key]
            return [full_grad]
        return [None]



class PAD(Node):
    def __init__(self):
        super().__init__()
        self.name = "PAD"

    def apply(self, grad):
        pad_width = self.saved_data["pad_width"]
        input_shape = self.saved_data["input_shape"]

        slices = []
        for i, (before, after) in enumerate(pad_width):
            start = before
            end = grad.shape[i] - after
            slices.append(slice(start, end))

        return [grad[tuple(slices)]]



class BCE(Node):
    def __init__(self):
        super().__init__()
        self.name = "BCE"

    def apply(self, grad):
        y_true = self.saved_data["y_true"]
        y_pred = self.saved_data["y_pred"]
        return [grad * ((-y_true / y_pred) + ((1 - y_true) / (1 - y_pred)) / y_true.shape[0])]
        

class SCE(Node):
    def __init__(self):
        super().__init__()
        self.name = "SCE"

    def apply(self, grad):
        y_true = self.saved_data["y_true"]
        y_pred = self.saved_data["y_pred"]
        return [grad * (-y_true / y_pred) / y_true.shape[0]]


class MSE(Node):
    def __init__(self):
        super().__init__()
        self.name = "MSE"

    def apply(self, grad):
        y_true = self.saved_data["y_true"]
        y_pred = self.saved_data["y_pred"]
        return [grad * 2 * (y_pred - y_true) / y_true.size]



class conv2d(Node):
    def __init__(self):
        super().__init__()
        self.name = "CONV2D"

    def apply(self, grad):
        # grad wrt input  = convtranspose2d(grad , filters)
        # grad wrt filters = conv2d(input, grad)
        return [grad]