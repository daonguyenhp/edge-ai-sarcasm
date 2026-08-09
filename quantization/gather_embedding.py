"""
GatherEmbedding — thay tf.keras.layers.Embedding khi export TFLite Micro.

Keras Embedding (kể cả mask_zero=False) vẫn chèn LESS + SELECT_V2 để clamp
index ngoài vocab. Kernel SelectV2 của TFLM chỉ hỗ trợ int8|int16|float32,
không hỗ trợ INT32 → Invoke() fail trên ESP32.

Layer này chỉ dùng tf.gather (khớp nn.Embedding PyTorch), graph TFLite còn GATHER.
"""

import tensorflow as tf


class GatherEmbedding(tf.keras.layers.Layer):
    def __init__(self, input_dim, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            name="embeddings",
            shape=(self.input_dim, self.output_dim),
            initializer="uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return tf.gather(self.embeddings, inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"input_dim": self.input_dim, "output_dim": self.output_dim})
        return config
