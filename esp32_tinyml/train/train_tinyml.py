import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import json

# 1. Config
DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# 2. Load and Prepare Data
def load_data():
    X_list, Y_list = [], []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".npz"):
            data = np.load(os.path.join(DATA_DIR, file))
            X_list.append(data['X'])
            Y_list.append(data['Y'])
    
    if not X_list:
        raise ValueError("No data found in dataset dir!")
        
    X = np.vstack(X_list)
    Y = np.vstack(Y_list)
    return X, Y

print("Loading dataset...")
X, Y = load_data()
print(f"Loaded {X.shape[0]} samples.")

# 3. Normalization (Crucial for INT8 Quantization)
# We need to map inputs and outputs to roughly [-1, 1] range.
# For X: X,Y,Z in mm, Roll, Pitch, Yaw in deg
# For Y: J1-J6 in deg

X_min = np.min(X, axis=0)
X_max = np.max(X, axis=0)
Y_min = np.min(Y, axis=0)
Y_max = np.max(Y, axis=0)

# Expand min/max slightly to avoid exactly boundary issues
X_range = X_max - X_min
Y_range = Y_max - Y_min

# Avoid div by zero
X_range[X_range == 0] = 1.0
Y_range[Y_range == 0] = 1.0

# Store these explicitly so the ESP32 C code can use the EXACT same parameters
norm_config = {
    "x_min": X_min.tolist(),
    "x_max": X_max.tolist(),
    "x_range": X_range.tolist(),
    "y_min": Y_min.tolist(),
    "y_max": Y_max.tolist(),
    "y_range": Y_range.tolist()
}

with open(os.path.join(MODEL_DIR, "tinyml_norm.json"), "w") as f:
    json.dump(norm_config, f, indent=4)

def normalize_x(x):
    return 2.0 * ((x - X_min) / X_range) - 1.0

def normalize_y(y):
    return 2.0 * ((y - Y_min) / Y_range) - 1.0

print("Normalizing data...")
X_norm = normalize_x(X)
Y_norm = normalize_y(Y)

X_train, X_test, Y_train, Y_test = train_test_split(X_norm, Y_norm, test_size=0.1, random_state=42)

# 4. Model Architecture (TinyML Friendly: <150KB)
print("Building and training model...")
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(6,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(6, activation='tanh') # Tanh matches our [-1, 1] normalized output
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
              loss='mse', 
              metrics=['mae'])

# Train Model
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(
    X_train, Y_train,
    epochs=50,
    batch_size=1024,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

loss, mae = model.evaluate(X_test, Y_test, verbose=0)
print(f"Test MAE (Normalized): {mae:.4f}")

# Save Keras Model
model_path = os.path.join(MODEL_DIR, "ik_model.h5")
model.save(model_path)
print(f"Saved Keras model to {model_path}")

# 5. Quantize to INT8 TensorFlow Lite
print("Quantizing to INT8 TFLite...")
def representative_data_gen():
    # Use a subset of the training data for calibrating quantization ranges
    for i in range(100):
        # TensorFlow expects batches
        # Get random sample
        idx = np.random.randint(0, X_train.shape[0])
        sample = X_train[idx:idx+1].astype(np.float32)
        yield [sample]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen

# Ensure fully integer operators (except inputs/outputs can be float32 if we prefer,
# but for ESP32 full int8 is usually fastest. Let's keep I/O float32 to make C code easier for now)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.float32 
converter.inference_output_type = tf.float32

tflite_model_int8 = converter.convert()

tflite_path = os.path.join(MODEL_DIR, "ik_model_int8.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model_int8)
print(f"Saved INT8 TFLite model to {tflite_path} ({len(tflite_model_int8)} bytes)")

# 6. Convert TFLite to C Array
# This is what gets compiled into the ESP32 firmware
print("Converting TFLite model to C Array...")
import binascii

def tflite_to_c_array(tflite_file_path, cpp_file_path, array_name="g_ik_model_data"):
    with open(tflite_file_path, 'rb') as f:
        data = f.read()

    hex_data = binascii.hexlify(data).decode('utf-8')
    bytes_list = [f"0x{hex_data[i:i+2]}" for i in range(0, len(hex_data), 2)]
    
    with open(cpp_file_path, 'w') as f:
        f.write("#include \"model_data.h\"\n\n")
        f.write("#ifdef __has_attribute\n")
        f.write("#define ALIGN_ATTR __attribute__((aligned(16)))\n")
        f.write("#else\n")
        f.write("#define ALIGN_ATTR\n")
        f.write("#endif\n\n")
        
        f.write(f"const unsigned char {array_name}[] ALIGN_ATTR = {{\n")
        
        for i in range(0, len(bytes_list), 12):
            f.write("  " + ", ".join(bytes_list[i:i+12]) + ",\n")
            
        f.write("};\n")
        f.write(f"const int {array_name}_len = {len(bytes_list)};\n")

# Write header file too
model_data_h = os.path.join(MODEL_DIR, "model_data.h")
with open(model_data_h, "w") as f:
    f.write("#ifndef MODEL_DATA_H_\n")
    f.write("#define MODEL_DATA_H_\n\n")
    f.write("extern const unsigned char g_ik_model_data[];\n")
    f.write("extern const int g_ik_model_data_len;\n\n")
    f.write("#endif  // MODEL_DATA_H_\n")

tflite_to_c_array(tflite_path, os.path.join(MODEL_DIR, "model_data.cc"))

# Write Normalization constants as C header
model_settings_h = os.path.join(MODEL_DIR, "model_settings.h")
with open(model_settings_h, "w") as f:
    f.write("#ifndef MODEL_SETTINGS_H_\n")
    f.write("#define MODEL_SETTINGS_H_\n\n")
    
    # Write arrays
    f.write(f"const float INPUT_MIN[6] = {{{', '.join(map(str, X_min))}}};\n")
    f.write(f"const float INPUT_RANGE[6] = {{{', '.join(map(str, X_range))}}};\n")
    f.write(f"const float OUTPUT_MIN[6] = {{{', '.join(map(str, Y_min))}}};\n")
    f.write(f"const float OUTPUT_RANGE[6] = {{{', '.join(map(str, Y_range))}}};\n\n")
    
    f.write("#endif  // MODEL_SETTINGS_H_\n")

print("Export complete! C arrays are ready for ESP32.")
