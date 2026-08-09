# 01_input_layer.py

# Này là bên Keras mới cần chứ PyTorch thì không cần lắm
from keras.layers import Input

class InputLayer:
    def __init__(self, max_length: int):
        self.max_length = max_length

    def get_tensor(self):
        return Input(shape=(self.max_length,), dtype='int32', name='text_input')