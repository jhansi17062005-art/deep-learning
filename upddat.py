import tensorflow as tf
import keras
from keras import layers, models, optimizers
import matplotlib.pyplot as plt
import numpy as np
import gradio as gr
import argparse
import sys
import tkinter as tk
from tkinter import messagebox
from PIL import Image

# Load and preprocess the CIFAR-10 dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
train_images, test_images = train_images / 255.0, test_images / 255.0

# Define class names for CIFAR-10
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Function to create the CNN model with dynamic optimizer and learning rate
def create_model(learning_rate=0.001, optimizer_name='adam'):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    if optimizer_name.lower() == 'adam':
        optimizer = optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == 'sgd':
        optimizer = optimizers.SGD(learning_rate=learning_rate)
    else:
        optimizer = optimizers.Adam(learning_rate=learning_rate)  # default
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# Function to train the model with hyperparameters
def train_model(epochs=10, learning_rate=0.001, optimizer_name='adam'):
    model = create_model(learning_rate, optimizer_name)
    history = model.fit(train_images, train_labels, epochs=epochs,
                        validation_data=(test_images, test_labels))
    return model, history

# Function to plot training history
def plot_history(history):
    plt.plot(history.history['accuracy'], label='accuracy')
    plt.plot(history.history['val_accuracy'], label='val_accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim([0, 1])
    plt.legend(loc='lower right')
    plt.show()

# Function to predict class for an uploaded image
def predict_image(model, img):
    img = img.resize((32, 32))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    predictions = model.predict(img)
    class_idx = np.argmax(predictions)
    confidence = predictions[0][class_idx]
    return class_names[class_idx], confidence

# Class-specific accuracy evaluation
def class_specific_accuracy(model, class_idx):
    indices = np.where(test_labels.flatten() == class_idx)[0]
    class_images = test_images[indices]
    class_labels = test_labels[indices]
    loss, accuracy = model.evaluate(class_images, class_labels, verbose=0)
    return accuracy

# Gradio interface functions
def gradio_interface(epochs, learning_rate, optimizer_name, uploaded_image, selected_class):
    model, history = train_model(epochs, learning_rate, optimizer_name)
    plot_history(history)
    if uploaded_image is not None:
        pred_class, confidence = predict_image(model, uploaded_image)
        pred_text = f"Predicted Class: {pred_class} (Confidence: {confidence:.2f})"
    else:
        pred_text = "No image uploaded."
    if selected_class is not None:
        class_idx = class_names.index(selected_class)
        class_acc = class_specific_accuracy(model, class_idx)
        class_acc_text = f"Accuracy for class '{selected_class}': {class_acc:.2f}"
    else:
        class_acc_text = "No class selected."
    return pred_text, class_acc_text

# CLI argument parsing and popup output
def cli_main(args):
    epochs = args.epochs
    learning_rate = args.learning_rate
    optimizer_name = args.optimizer
    selected_class = args.class_name

    model, history = train_model(epochs, learning_rate, optimizer_name)
    plot_history(history)

    if selected_class:
        if selected_class in class_names:
            class_idx = class_names.index(selected_class)
            class_acc = class_specific_accuracy(model, class_idx)
            message = f"Accuracy for class '{selected_class}': {class_acc:.2f}"
        else:
            message = f"Class '{selected_class}' not found."
    else:
        message = "No class selected."

    # Popup window to show output
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("Class-specific Accuracy", message)
    root.destroy()

# Main Gradio app
def launch_gradio():
    iface = gr.Interface(
        fn=gradio_interface,
        inputs=[
            gr.Slider(1, 20, value=10, label="Epochs"),
            gr.Number(value=0.001, label="Learning Rate"),
            gr.Dropdown(choices=['adam', 'sgd'], value='adam', label="Optimizer"),
            gr.Image(type="pil", label="Upload Image"),
            gr.Dropdown(choices=class_names, label="Select Class for Accuracy")
        ],
        outputs=[
            gr.Textbox(label="Prediction Result"),
            gr.Textbox(label="Class-specific Accuracy")
        ],
        title="Image Classification with CNN",
        description="Train CNN on CIFAR-10 with hyperparameter tuning, image upload prediction, and class-specific accuracy."
    )
    iface.launch()

# Entry point for CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN on CIFAR-10 with options")
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='Optimizer')
    parser.add_argument('--class_name', type=str, help='Class name for accuracy evaluation')
    parser.add_argument('--gradio', action='store_true', help='Launch Gradio GUI')
    args = parser.parse_args()

    if args.gradio:
        launch_gradio()
    else:
        cli_main(args)