import os
import numpy as np
import matplotlib.pyplot as plt
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

print('Script started')
try:
    # Dataset directory - make sure your dataset structure is:
    # Plant_leaf_diseases_dataset_without_augmentation/
    #     Plant_leave_diseases_dataset_without_augmentation/
    #         Class1/
    #         Class2/
    #         ...
    data_dir = r'C:\Users\reega\Downloads\Telegram Desktop\Shankar\Plant_leaf_diseases_dataset_without_augmentation\Plant_leave_diseases_dataset_without_augmentation'

    # Parameters
    img_height, img_width = 150, 150
    batch_size = 32
    epochs = 10  # Increase if needed

    # Data Preprocessing with train-validation split
    print('Starting data preprocessing...')
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2  # 80% train, 20% validation
    )

    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )
    print('Train generator created.')

    val_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    print('Validation generator created.')

    # Build CNN Model
    print('Building model...')
    model = Sequential([
        # Use Input() layer instead of input_shape warning
        # Alternatively, keep input_shape as is:
        Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(train_generator.num_classes, activation='softmax')
    ])
    print('Model built. Compiling...')

    # Compile model
    model.compile(optimizer=Adam(),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    print('Model compiled. Starting training...')

    # Train model
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator
    )
    print('Training complete. Saving model...')

    # Save trained model
    model.save("leaf_disease_model.h5")
    print('Model saved as leaf_disease_model.h5')

    # ✅ Save class indices mapping to use during prediction
    with open("class_indices.json", "w") as f:
        json.dump(train_generator.class_indices, f)
    print("Saved class indices to class_indices.json")

    # Plot training/validation accuracy
    print('Plotting accuracy...')
    plt.figure(figsize=(8,6))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_accuracy_plot.png')  # Save the plot as image
    print("Training accuracy plot saved as training_accuracy_plot.png")
    plt.show()

except Exception as e:
    print('Exception occurred:', e)
