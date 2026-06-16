import tensorflow as tf
from keras.callbacks import Callback

class GradientNormCallback(Callback):

    def __init__(self, x_batch, y_batch):
        super().__init__()

        self.x_batch = x_batch
        self.y_batch = y_batch

        self.gradient_norms = []

    def on_epoch_end(self, epoch, logs=None):

        with tf.GradientTape() as tape:

            predictions = self.model(
                self.x_batch,
                training=True
            )

            loss = self.model.compiled_loss(
                self.y_batch,
                predictions
            )

        gradients = tape.gradient(
            loss,
            self.model.trainable_variables
        )

        norm = tf.linalg.global_norm(
            gradients
        ).numpy()

        self.gradient_norms.append(norm)