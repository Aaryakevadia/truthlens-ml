import tensorflow as tf
from tensorflow.keras import layers, Model

def ds_se_block(inputs, filters, stride=1, reduction=4):
    """
    Depthwise-Separable Squeeze-and-Excitation Block
    """
    # Depthwise Convolution
    x = layers.DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Pointwise Convolution (Channel adjustment)
    x = layers.Conv2D(filters, kernel_size=1, strides=1, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    
    # Squeeze-and-Excitation (SE) processing
    se_shape = (1, 1, filters)
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Reshape(se_shape)(se)
    se = layers.Dense(filters // reduction, activation='relu', use_bias=False)(se)
    se = layers.Dense(filters, activation='sigmoid', use_bias=False)(se)
    
    # Excite
    x = layers.multiply([x, se])
    return layers.ReLU()(x)

def build_feature_extractor(input_shape=(224, 224, 3), name="feature_extractor"):
    """
    Builds the custom lightweight DS-SE network stream.
    Output: Shape (7, 7, 256)
    """
    inputs = layers.Input(shape=input_shape, name=f"{name}_input")
    
    # Stem: Standard Conv to break down the image initially
    x = layers.Conv2D(32, kernel_size=3, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x) # 112x112x32

    # DS-SE Blocks
    x = ds_se_block(x, filters=64, stride=2)   # 56x56x64
    x = ds_se_block(x, filters=128, stride=2)  # 28x28x128
    x = ds_se_block(x, filters=256, stride=2)  # 14x14x256
    x = ds_se_block(x, filters=512, stride=2)  # 7x7x512
    
    # Output spatial features (we don't global pool yet, we need tokens for attention!)
    return Model(inputs, x, name=name)

def build_truthlens_model(input_shape=(224, 224, 3)):
    """
    Builds the full Custom Symmetric Cross-Attention Deepfake Detector.
    """
    visual_input = layers.Input(shape=input_shape, name="visual_input")
    audio_input = layers.Input(shape=input_shape, name="audio_input")

    # 1. Feature Extraction Phase (Custom built, no ImageNet)
    visual_extractor = build_feature_extractor(input_shape, name="visual_dsse")
    audio_extractor = build_feature_extractor(input_shape, name="audio_dsse")

    v_features = visual_extractor(visual_input) # Shape: (?, 7, 7, 256)
    a_features = audio_extractor(audio_input)   # Shape: (?, 7, 7, 256)

    # 2. Reshape into Sequence Tokens for Attention Processing
    # 7x7 -> 49 patches, each with 512 embedding dimension
    v_tokens = layers.Reshape((-1, 512), name="v_token_reshape")(v_features)
    a_tokens = layers.Reshape((-1, 512), name="a_token_reshape")(a_features)

    # 3. Symmetric Cross-Attention Fusion
    # Visual attends to Audio (Q=Visual, K=V=Audio)
    v2a_attn = layers.MultiHeadAttention(num_heads=4, key_dim=128, name="visual_attends_audio")(
        query=v_tokens, key=a_tokens, value=a_tokens
    )
    # Audio attends to Visual (Q=Audio, K=V=Visual)
    a2v_attn = layers.MultiHeadAttention(num_heads=4, key_dim=128, name="audio_attends_visual")(
        query=a_tokens, key=v_tokens, value=v_tokens
    )

    # 4. Classification Head
    # Pool the attended token sequences down to a single vector per modality
    v_pooled = layers.GlobalAveragePooling1D(name="v2a_pooled")(v2a_attn)
    a_pooled = layers.GlobalAveragePooling1D(name="a2v_pooled")(a2v_attn)

    # Concatenate the cross-modal features
    fused = layers.Concatenate(name="fused_representation")([v_pooled, a_pooled])

    # Final Classifier
    x = layers.BatchNormalization()(fused)
    x = layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(1, activation='sigmoid', name="fake_probability")(x)

    model = Model(inputs=[visual_input, audio_input], outputs=output, name="TruthLens_Custom")
    return model

if __name__ == "__main__":
    # Test compilation to verify shapes
    model = build_truthlens_model()
    model.summary()
    print(f"Total Parameters: {model.count_params():,}")
