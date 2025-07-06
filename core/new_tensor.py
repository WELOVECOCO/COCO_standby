from core.new_backward_ops import (
    ADD,
    MUL,
    SUB,
    leaf_Node,
    LEAKY_RELU,
    TANH,
    SIGMOID,
    RELU,    
    SOFTMAX,
    SUM,
    MATMUL,
    NEG,
    LOG
    ,POW,
    RESHAPE,
    TRANSPOSE,
    DIV,
    GETITEM,
    CLIP,
    MAX,
    AS_STRIDED,
    SPLIT,
    NopNode,
    PAD
    )
from core import np
import weakref
from core import Config
from core.autogradEngine import AutogradEngine

def wrap_fn(tensor):
    return tensor.get_grad_fn if tensor.requires_grad else NopNode()



class Tensor:
    __slots__ = ('data', 'requires_grad', 'name', 'grad', '_grad_fn','_engine', '__weakref__','_leaf_grad_fn')

    def __init__(self, data, requires_grad=False, grad_fn=None, next_functions=None, name=None, grad=None):
        self.data = data if isinstance(data, np.ndarray) else np.array(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.name = name
        self.grad = grad
        self._grad_fn = grad_fn
        self._leaf_grad_fn = None 
        if grad_fn is not None:
            grad_fn.next_functions = next_functions

    @staticmethod
    def to_tensor(x):
        return x if isinstance(x, Tensor) else Tensor(np.array(x, dtype=np.float32), requires_grad=False)

    @property
    def get_grad_fn(self):
        if self._grad_fn is not None:
            return self._grad_fn
        else:
            # Cache the leaf node to ensure we always return the same one
            if self._leaf_grad_fn is None:
                self._leaf_grad_fn = leaf_Node(weakref.ref(self))
            return self._leaf_grad_fn

    def assign_grad(self, grad):
        if self.grad is None:
            self.grad = grad
        else:
            self.grad += grad

    def backward(self, grad_out=None,retain_graph=False):
        """
        Trigger backward pass starting from this tensor.
        """
        engine = AutogradEngine()
        engine.backward(self, grad_out,retain_graph=retain_graph)
        self._engine = engine  # Store engine if user wants to visualize later

    def visualize(self, filename="graph", view=True):
        """
        Visualize the computational graph for this tensor.
        """
        if not hasattr(self, "_engine"):
            raise RuntimeError("Call .backward() before visualizing the graph.")
        self._engine.visualize(filename=filename, view=view)

    @property
    def shape(self):
        return self.data.shape
    
    def __repr__(self):
        return f"Tensor(data={self.data}, requires_grad={self.requires_grad} , grad_fn={self._grad_fn})"
    
    def is_leaf(self):
        return self._grad_fn is None and self.requires_grad == True

    def __add__(self, other):
        other = Tensor.to_tensor(other)
        res = np.add(self.data, other.data)
        out = Tensor(res, self.requires_grad or other.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = ADD()
            out._grad_fn.saved_data["shape_a"] = self.data.shape
            out._grad_fn.saved_data["shape_b"] = other.data.shape
            out._grad_fn.input_requires_grad = [self.requires_grad, other.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self), wrap_fn(other)]
            out._grad_fn.tensor = weakref.ref(out)

        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        other = Tensor.to_tensor(other)
        res = np.subtract(self.data, other.data)
        out = Tensor(res, self.requires_grad or other.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = SUB()
            out._grad_fn.saved_data["shape_a"] = self.data.shape
            out._grad_fn.saved_data["shape_b"] = other.data.shape
            out._grad_fn.input_requires_grad = [self.requires_grad, other.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self), wrap_fn(other)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def __rsub__(self, other):
        return Tensor.to_tensor(other).__sub__(self)

    def __mul__(self, other):
        other = Tensor.to_tensor(other)
        res = np.multiply(self.data, other.data)
        out = Tensor(res, self.requires_grad or other.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = MUL()
            out._grad_fn.saved_data["a"] = self.data
            out._grad_fn.saved_data["b"] = other.data
            out._grad_fn.input_requires_grad = [self.requires_grad, other.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self), wrap_fn(other)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = Tensor.to_tensor(other)
        res = np.divide(self.data, other.data)
        out = Tensor(res, self.requires_grad or other.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = DIV()
            out._grad_fn.saved_data["a"] = self.data
            out._grad_fn.saved_data["b"] = other.data
            out._grad_fn.input_requires_grad = [self.requires_grad, other.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self), wrap_fn(other)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def __rtruediv__(self, other):
        other = Tensor.to_tensor(other)
        return other.__truediv__(self)

    def pow(self, power):
        res = np.power(self.data, power)
        out = Tensor(res, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = POW()
            out._grad_fn.saved_data["a"] = self.data
            out._grad_fn.saved_data["power"] = power
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def __pow__(self, power):
        return self.pow(power)

    def __matmul__(self, other):
        other = Tensor.to_tensor(other)
        res = np.matmul(self.data, other.data)
        out = Tensor(res, self.requires_grad or other.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = MATMUL()
            out._grad_fn.saved_data["a"] = self.data
            out._grad_fn.saved_data["b"] = other.data
            out._grad_fn.input_requires_grad = [self.requires_grad, other.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self), wrap_fn(other)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def __rmatmul__(self, other):
        other = Tensor.to_tensor(other)
        return other.__matmul__(self)

    def __neg__(self):
        res = -self.data
        out = Tensor(res, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = NEG()
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def log(self):
        res = np.log(self.data + 1e-8)
        out = Tensor(res, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = LOG()
            out._grad_fn.saved_data["a"] = self.data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def tanh(self):
        out_data = np.tanh(self.data)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = TANH()
            out._grad_fn.saved_data["out"] = out_data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def sigmoid(self):
        out_data = 1 / (1 + np.exp(-self.data))
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = SIGMOID()
            out._grad_fn.saved_data["out"] = out_data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def relu(self):
        out_data = np.maximum(0, self.data)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = RELU()
            out._grad_fn.saved_data["x"] = self.data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def leaky_relu(self, alpha=0.01):
        out_data = np.where(self.data > 0, self.data, alpha * self.data)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = LEAKY_RELU()
            out._grad_fn.saved_data["x"] = self.data
            out._grad_fn.saved_data["alpha"] = alpha
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def reshape(self, *shape):
        out_data = self.data.reshape(*shape)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = RESHAPE()
            out._grad_fn.saved_data["original_shape"] = self.data.shape
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def transpose(self, *axes):
        if len(axes) == 0:
            # No args: use .T (2D only)
            out_data = self.data.T
            axes = None  # to store in grad_fn
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            # Passed a single tuple/list
            axes = tuple(axes[0])
            out_data = self.data.transpose(axes)
        else:
            # Passed multiple ints
            axes = tuple(axes)
            out_data = self.data.transpose(*axes)

        out = Tensor(out_data, self.requires_grad)

        if out.requires_grad and not Config.TEST:
            out._grad_fn = TRANSPOSE()
            out._grad_fn.saved_data["axes"] = axes
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)

        return out

    @property
    def ndim(self):
        return self.data.ndim

    def sum(self, axis=None, keepdims=False):
        out_data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = SUM()
            out._grad_fn.saved_data["axis"] = axis
            out._grad_fn.saved_data["keepdims"] = keepdims
            out._grad_fn.saved_data["x"] = self.data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def mean(self, axis=None, keepdims=False):
        axes = axis if isinstance(axis, tuple) else (axis,) if axis is not None else range(self.ndim)
        N = np.prod([self.shape[ax] for ax in axes])
        return self.sum(axis=axis, keepdims=keepdims) / N

    def var(self, axis=None, keepdims=False):
        mean = self.mean(axis=axis, keepdims=True)
        centered = self - mean
        squared = centered * centered
        return squared.mean(axis=axis, keepdims=keepdims)

    def std(self, axis=None, keepdims=False):
        return self.var(axis=axis, keepdims=keepdims).sqrt()

    def sqrt(self):
        return self.pow(0.5)  

    def __getitem__(self, key):
        out_data = self.data[key]
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = GETITEM()
            out._grad_fn.saved_data["key"] = key
            out._grad_fn.saved_data["original_shape"] = self.data.shape
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def clip(self, min_val, max_val):
        out_data = np.clip(self.data, min_val, max_val)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = CLIP()
            out._grad_fn.saved_data["input"] = self.data
            out._grad_fn.saved_data["min"] = min_val
            out._grad_fn.saved_data["max"] = max_val
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def max(self, axis=None, keepdims=False):
        out_data = self.data.max(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = MAX()
            out._grad_fn.saved_data["a"] = self.data
            out._grad_fn.saved_data["axis"] = axis
            out._grad_fn.saved_data["keepdims"] = keepdims
            out._grad_fn.saved_data["max_data"] = out_data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out

    def as_strided(self, shape, strides):
        out_data = np.lib.stride_tricks.as_strided(self.data, shape=shape, strides=strides)
        out = Tensor(out_data, self.requires_grad)
        
        if out.requires_grad and not Config.TEST:
            out._grad_fn = AS_STRIDED()
            out._grad_fn.saved_data["shape"] = shape
            out._grad_fn.saved_data["strides"] = strides
            out._grad_fn.saved_data["base"] = self.data
            out._grad_fn.input_requires_grad = [self.requires_grad]
            out._grad_fn.next_functions = [wrap_fn(self)]
            out._grad_fn.tensor = weakref.ref(out)
        return out
    

    def split(self, indices_or_sections: int, axis: int = 0):
        split_data = np.array_split(self.data, indices_or_sections, axis=axis)
        outputs = []

        for idx, chunk in enumerate(split_data):
            out = Tensor(chunk, requires_grad=self.requires_grad)
            if out.requires_grad:
                grad_fn = SPLIT()
                grad_fn.saved_data["original_tensor_id"] = id(self)
                grad_fn.saved_data["axis"] = axis
                grad_fn.saved_data["num_splits"] = indices_or_sections
                grad_fn.saved_data["index"] = idx
                grad_fn.next_functions = [self.get_grad_fn if self.requires_grad else NopNode()]
                grad_fn.tensor = weakref.ref(out)
                out._grad_fn = grad_fn
            outputs.append(out)

        return outputs
    


    def softmax(self, axis=1):
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        e_x = np.exp(shifted)
        s = e_x / np.sum(e_x, axis=axis, keepdims=True)

        out = Tensor(s, requires_grad=self.requires_grad)

        if out.requires_grad:
            grad_fn = SOFTMAX()
            grad_fn.saved_data["s"] = s
            grad_fn.saved_data["axis"] = axis
            grad_fn.next_functions = [self.get_grad_fn if self.requires_grad else NopNode()]
            grad_fn.tensor = weakref.ref(out)
            out._grad_fn = grad_fn

        return out
    

    def pad(self, pad_width, mode='constant', constant_values=0):
        out_data = np.pad(self.data, pad_width, mode=mode, constant_values=constant_values)
        out = Tensor(out_data, requires_grad=self.requires_grad)

        if out.requires_grad:
            grad_fn = PAD()
            grad_fn.saved_data["pad_width"] = pad_width
            grad_fn.saved_data["input_shape"] = self.shape
            grad_fn.next_functions = [self.get_grad_fn if self.requires_grad else NopNode()]
            grad_fn.tensor = weakref.ref(out)
            out._grad_fn = grad_fn

        return out
    

    @property
    def T(self):
        return self.transpose()