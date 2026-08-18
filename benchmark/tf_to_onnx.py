import tensorflow as tf
import tf2onnx

from routines import build_tf_tubenet, VOLUME_DIMS, N_CLASSES

def export_to_onnx(h5_weights_path, output_onnx_path):
    print("Building and loading Keras model...")
    # 1. Build your Keras model exactly as before
    model = build_tf_tubenet(n_classes=2, input_dims=(64, 64, 64), attention=False)
    model.load_weights(h5_weights_path)
    
    # 2. Define the input shape (None is for the dynamic batch size)
    input_signature = [tf.TensorSpec([None, 64, 64, 64, 1], tf.float32, name='x')]
    
    # 3. Convert to ONNX
    print("Converting to ONNX... (this may take a minute)")
    onnx_model, _ = tf2onnx.convert.from_keras(
        model, 
        input_signature, 
        opset=15,  # Opset 15 is highly stable for 3D operations
        output_path=output_onnx_path
    )
    print(f"Success! Model saved to {output_onnx_path}")

if __name__ == "__main__":
    export_to_onnx("/home/bpekarek/tubenet_gui/models/foundation/foundation.h5", "tubenet.onnx")