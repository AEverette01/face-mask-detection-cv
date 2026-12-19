from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.models import Sequential
from keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# -----------------------------
# 1. Build a stronger CNN model
# -----------------------------
model = Sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)))
model.add(MaxPooling2D())
model.add(Conv2D(32, (3,3), activation='relu'))
model.add(MaxPooling2D())
model.add(Conv2D(32, (3,3), activation='relu'))
model.add(MaxPooling2D())
model.add(Flatten())
model.add(Dense(100, activation='relu'))
model.compile(
    optimizer='Adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Model built successfully.")

# -----------------------------
# 2. Data generators
# -----------------------------
train_gen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    'train',
    target_size=(150,150),
    batch_size=16,
    class_mode='binary'
)

test_data = test_gen.flow_from_directory(
    'test',
    target_size=(150,150),
    batch_size=16,
    class_mode='binary'
)

# -----------------------------
# 3. Print class mapping
# -----------------------------
print("\nCLASS INDICES:")
print(train_data.class_indices)
print("Use this mapping in your backend.\n")

# -----------------------------
# 4. Train the model
# -----------------------------
history = model.fit(
    train_data,
    epochs=10,
    validation_data=test_data
)

# -----------------------------
# 5. Save the model
# -----------------------------
model.save("mask.h5")
print("Model saved as mask.h5")
