import numpy as np


class ConvolutionLayer:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        self.weights = np.random.rand(
            out_channels, in_channels, kernel_size, kernel_size
        ).astype(np.float32)
        self.bias = np.random.rand(out_channels).astype(np.float32)

        self.inputs = None
        self.has_weights = True

    def forward(self, inputs):
        """Forward pass for a convolution layer

        Args:
            inputs (np.ndarray):
                array of shape
                (batch_size, in_channels, height, width)

        Returns: (np.ndarray):
            array of shape
            (batch_size, out_channels, new_height, new_width)
        """

        self.inputs = inputs

        # ================ Insert Code Here ================
        self.inputs = inputs
        batch_size, _, height, width = inputs.shape
        new_height = (height - self.kernel_size) // self.stride + 1
        new_width = (width - self.kernel_size) // self.stride + 1
        output = np.zeros((batch_size, self.out_channels, new_height, new_width), dtype=np.float32)

        for b in range(batch_size):
            for oc in range(self.out_channels):
                for i in range(new_height):
                    for j in range(new_width):
                        i_start, j_start = i * self.stride, j * self.stride
                        i_end, j_end = i_start + self.kernel_size, j_start + self.kernel_size

                        region = inputs[b, :, i_start:i_end, j_start:j_end]
                        output[b, oc, i, j] = np.sum(region * self.weights[oc]) + self.bias[oc]

        return output
        # ==================================================

    def backward(self, d_outputs):
        """Backward pass of convolution layer

        Args:
            d_outputs (np.ndarray):
                derivative of loss with respect to the output
                of the layer. Will have shape
                (batch_size, out_channels, new_height, new_width)

        Returns: (dict):
            Dictionary containing the derivatives of loss with respect to
            the weights and bias and input of the layer. The keys of
            the dictionary should be "d_weights", "d_bias", and "d_out"

        """

        if self.inputs is None:
            raise NotImplementedError(
                "Need to call forward function before backward function"
            )

        # ================ Insert Code Here ================
        
        batch_size, _, height, width = self.inputs.shape
        new_height, new_width = d_outputs.shape[2], d_outputs.shape[3]

        d_inputs = np.zeros_like(self.inputs)
        d_weights = np.zeros_like(self.weights)
        d_bias = np.zeros_like(self.bias)

        for b in range(batch_size):
            for oc in range(self.out_channels):
                for i in range(new_height):
                    for j in range(new_width):
                        i_start, j_start = i * self.stride, j * self.stride
                        i_end, j_end = i_start + self.kernel_size, j_start + self.kernel_size

                        region = self.inputs[b, :, i_start:i_end, j_start:j_end]
                        d_weights[oc] += region * d_outputs[b, oc, i, j]

                        # ✅ Fix: Correct placement of gradients when stride > 1
                        d_inputs[b, :, i_start:i_end, j_start:j_end] += self.weights[oc] * d_outputs[b, oc, i, j]

                d_bias[oc] += np.sum(d_outputs[:, oc, :, :])

        return {"d_weights": d_weights, "d_bias": d_bias, "d_out": d_inputs}
        # ==================================================

    def update(self, d_weights, d_bias, learning_rate):

        # ================ Insert Code Here ================
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * d_weights[i]
        for j in range(len(self.bias)):
            self.bias[j] -= learning_rate * d_bias[j]
        # ==================================================


class Flatten:
    def __init__(self):
        self.inputs_shape = None
        self.has_weights = False

    def forward(self, inputs):
        self.inputs_shape = inputs.shape
        return inputs.reshape(inputs.shape[0], -1)

    def backward(self, d_outputs):
        return {"d_out": d_outputs.reshape(self.inputs_shape)}


class LinearLayer:
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features

        self.weights = np.random.rand(out_features, in_features).astype(np.float32)
        self.bias = np.random.rand(out_features).astype(np.float32)

        self.inputs = None
        self.has_weights = True

    def forward(self, inputs):
        """Forward pass for a linear layer

        Args:
            inputs (np.ndarray):
                array of shape (batch_size, in_features)

        Returns: (np.ndarray):
            array of shape (batch_size, out_features)
        """

        # ================ Insert Code Here ================
        self.inputs = inputs
        return np.dot(inputs, self.weights.T) + self.bias
        # ==================================================

    def backward(self, d_outputs):
        """Backward pass of Linear layer

        Args:
            d_outputs (np.ndarray):
                derivative of loss with respect to the output
                of the layer. Will have shape
                (batch_size, out_features)

        Returns: (dict):
            Dictionary containing the derivatives of loss with respect to
            the weights and bias and input of the layer. The keys of
            the dictionary should be "d_weights", "d_bias", and "d_out"
        """
        if self.inputs is None:
            raise NotImplementedError("Need to call forward function before backward function")
        
        # ================ Insert Code Here ================
        d_weights = np.dot(d_outputs.T, self.inputs)
        d_bias = np.sum(d_outputs, axis=0)
        d_inputs = np.dot(d_outputs, self.weights)

        return {"d_weights": d_weights, "d_bias": d_bias, "d_out": d_inputs}
        # ==================================================

    def update(self, d_weights, d_bias, learning_rate):

        # ================ Insert Code Here ================
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * d_weights[i]
        for j in range(len(self.bias)):
            self.bias[j] -= learning_rate * d_bias[j]
        # ==================================================
