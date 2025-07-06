from core.new_backward_ops import *
import weakref
import numpy as np

class AutogradEngine:
    def __init__(self):
        self.graph_nodes = set()

    def topo_sort(self, root_node):
        visited = set()
        result = []
        leaf_nodes = []

        def visit(node):
            if node is None or node in visited:
                return
            visited.add(node)
            for parent in getattr(node, "next_functions", []):
                visit(parent)
            result.append(node)
            if isinstance(node, leaf_Node):
                leaf_nodes.append(node)

        visit(root_node)
        return result[::-1], leaf_nodes


    def backward(self, tensor, grad_out=None, retain_graph=False):
        """
        STEPS to backprop through the whole graph:
        1: build graph
        2: topo sort
        3: global dict containing the grads for each node
        
        
        """
        if grad_out is None:
            grad_out = np.ones_like(tensor.data)

        grad_map = {}

        # Always use a Node — never None
        root_node = tensor._grad_fn if tensor._grad_fn is not None else leaf_Node(weakref.ref(tensor))
        grad_map[root_node] = grad_out

        self.graph_nodes,leaf_nodes = self.topo_sort(root_node)
       
        # print("computational graph -------------------------------------------")
        # for node in reversed(topo):
        #     print(f"node: {node}")

        # print("computational graph -------------------------------------------")
        # i = 1
        for node in self.graph_nodes:

            if isinstance(node, leaf_Node):
                continue

            g_out = grad_map.get(node)
            grads_input = node.apply(g_out)
  
            if g_out is None:
                raise RuntimeError(f"Grad wrt output is None for node: {node}")

            if len(grads_input) != len(node.next_functions):
                raise RuntimeError(f"Mismatched grads and inputs in node: {node}  len(grads_input): {len(grads_input)} len(node.next_functions): {len(node.next_functions)}\n grads_input: {grads_input} \n node.next_functions: {node.next_functions}")

            if len(grads_input) == 0 and len(node.next_functions) == 0: # NopNode
                continue

            for parent_node, g_in in zip(node.next_functions, grads_input):
                if g_in is None:
                    continue  # NopNode will return [] so this is safe
                if parent_node in grad_map:
                    grad_map[parent_node] = grad_map[parent_node] + g_in
                else:
                    grad_map[parent_node] = g_in


        # Apply gradient to leaf nodes
        for node in leaf_nodes:
            node.apply(grad_map[node])

        # Optional memory cleanup
        if not retain_graph:
            grad_map.clear()
            del grad_map
            self.cleanup_graph()
##########################################################################################################################################################################################

##########################################################################################################################################################################################

    # def backward(self, tensor, grad_out=None, retain_graph=False):
    #     """
    #     Fused version: gradient accumulation and leaf assignment in one loop.
    #     safe because even if a leaf node is used as dependency for more than one node all those nodes store the same instance of that leaf node so the grad is accumlated
    #     """
    #     if grad_out is None:
    #         grad_out = np.ones_like(tensor.data)

    #     grad_map = {}

    #     root_node = tensor._grad_fn if tensor._grad_fn is not None else leaf_Node(weakref.ref(tensor))
    #     grad_map[root_node] = grad_out

    #     self.graph_nodes, _ = self.topo_sort(root_node)

    #     for node in self.graph_nodes:
    #         # Skip if nothing flows to this node
    #         if isinstance(node, leaf_Node):
    #             continue  # handled inline when seen as parent

    #         g_out = grad_map.get(node)
    #         if g_out is None:
    #             raise RuntimeError(f"Grad wrt output is None for node: {node}")

    #         grads_input = node.apply(g_out)

    #         if len(grads_input) != len(node.next_functions):
    #             raise RuntimeError(
    #                 f"Mismatched grads and inputs in node: {node} "
    #                 f"len(grads_input): {len(grads_input)} "
    #                 f"len(node.next_functions): {len(node.next_functions)}"
    #             )

    #         for parent_node, g_in in zip(node.next_functions, grads_input):
    #             if g_in is None:
    #                 continue  # e.g., NopNode

    #             if isinstance(parent_node, leaf_Node):
                    
    #                 parent_node.apply(g_in)
    #             else:
    #                 if parent_node in grad_map:
    #                     grad_map[parent_node] += g_in
    #                 else:
    #                     grad_map[parent_node] = g_in

    #     if not retain_graph:
    #         grad_map.clear()
    #         del grad_map
    #         self.cleanup_graph()

    def cleanup_graph(self):
        for node in self.graph_nodes:
            if isinstance(node, Node) and not isinstance(node, leaf_Node):
                node.saved_data.clear()
                node.next_functions.clear()

                # Clear reference to Tensor's grad_fn
                if hasattr(node, "tensor"):
                    tensor_ref = node.tensor
                    if tensor_ref is not None:
                        tensor = tensor_ref()
                        if tensor is not None:
                            tensor._grad_fn = None


    def visualize(self, filename="computational_graph", view=True):
        try:
            from pyvis.network import Network
        except ImportError:
            raise ImportError("Install pyvis with: pip install pyvis")

        import os, webbrowser

        net = Network(
            height="1000px",
            width="100%",
            bgcolor="#ffffff",
            font_color="black",
            directed=True
        )

        net.set_options("""
        var options = {
            "layout": {
                "hierarchical": {
                    "enabled": true,
                    "direction": "LR",
                    "sortMethod": "directed",
                    "levelSeparation": 300,
                    "nodeSpacing": 200,
                    "treeSpacing": 300
                }
            },
            "physics": {
                "enabled": false
            }
        }
        """)

        visited = set()

        def get_color_by_type(node_class):
            if node_class == "leaf_Node":
                return {"background": "#c8e6c9", "border": "#388e3c"}  # Green
            elif node_class == "NopNode":
                return {"background": "#eeeeee", "border": "#9e9e9e"}  # Gray
            else:
                return {"background": "#ffe0b2", "border": "#fb8c00"}  # Orange for ops

        def add_node_recursive(node):
            if node is None or id(node) in visited:
                return
            visited.add(id(node))

            node_id = f"node_{id(node)}"
            node_class = node.__class__.__name__

            # Get shape info
            shape_info = ""
            tensor_ref = getattr(node, "tensor", None)
            if tensor_ref is not None:
                tensor = tensor_ref()
                if tensor is not None:
                    shape_info = f"\nshape={tensor.data.shape}"

            label = f"{node_class}{shape_info}"
            node_color = get_color_by_type(node_class)

            # Add operation node with color
            net.add_node(
                node_id,
                label=label,
                shape="box",
                color=node_color,
                font={"size": 14}
            )

            if hasattr(node, "next_functions"):
                for parent in node.next_functions:
                    if parent is not None:
                        parent_id = f"node_{id(parent)}"
                        add_node_recursive(parent)
                        net.add_edge(parent_id, node_id)

        for node in self.graph_nodes:
            add_node_recursive(node)

        html_filename = f"{filename}.html"
        net.save_graph(html_filename)
        if view:
            webbrowser.open(f"file://{os.path.abspath(html_filename)}")

        print(f"Graph saved as {html_filename}")


