import matplotlib.pyplot as plt
import numpy as np
from keras.models import Model
from keras.layers import Dense

def print_accuracy(model, x_test, y_test):
    accuracy = model.evaluate(x_test, y_test, verbose=0)[1]
    print(f"Test Accuracy: {accuracy:.4f}")

def plot_history(history, title="Training History"):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.plot(history.history['loss'], label='Training Loss')
    plt.title(f"{title} - Loss Plot")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.title(f"{title} - Accuracy Plot")
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()



def dead_neuron_analysis(model, x_sample):

    print("\nDead Neuron Analysis")
    print("-" * 40)

    for layer in model.layers:

        if isinstance(layer, Dense) and layer.activation.__name__ == "relu":

            intermediate_model = Model(
                inputs=model.inputs,
                outputs=layer.output
            )

            activations = intermediate_model.predict(
                x_sample,
                verbose=0
            )

            dead_percentage = (
                np.mean(np.all(activations <= 0, axis=0))
                * 100
            )

            print(
                f"{layer.name}: "
                f"{dead_percentage:.2f}% dead neurons"
            )

def plot_gradient_norms(gradient_callback, title="Gradient Norms Over Epochs"):
    plt.figure(figsize=(8, 5))
    plt.plot(gradient_callback.gradient_norms, marker='o')
    plt.title(f"{title} - Gradient Norms")
    plt.xlabel('Epoch')
    plt.ylabel('Gradient Norm')
    plt.grid()
    plt.show()

__all__ = ['print_accuracy', 'plot_history', 'dead_neuron_analysis', 'plot_gradient_norms']