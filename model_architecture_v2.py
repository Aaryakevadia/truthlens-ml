import tensorflow as tf
from tensorflow.keras import layers, Model

SIZE = 224


def ds_se_block(inputs, filters, stride=1, reduction=4):
    """Depthwise-Separable + Squeeze-and-Excitation block (identical to v1)."""
    x = layers.DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, kernel_size=1, strides=1, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    se_shape = (1, 1, filters)
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Reshape(se_shape)(se)
    se = layers.Dense(filters // reduction, activation='relu', use_bias=False)(se)
    se = layers.Dense(filters, activation='sigmoid', use_bias=False)(se)

    x = layers.multiply([x, se])
    return layers.ReLU()(x)


def build_audio_extractor(input_shape=(SIZE, SIZE, 3)):
    """
    DS-SE CNN for audio spectrograms — unchanged from v1.
    Output: (7, 7, 512)
    """
    inputs = layers.Input(shape=input_shape, name="audio_dsse_input")

    x = layers.Conv2D(32, kernel_size=3, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)          # 112x112x32

    x = ds_se_block(x, 64,  stride=2)   # 56x56x64
    x = ds_se_block(x, 128, stride=2)   # 28x28x128
    x = ds_se_block(x, 256, stride=2)   # 14x14x256
    x = ds_se_block(x, 512, stride=2)   # 7x7x512

    return Model(inputs, x, name="audio_extractor_v2")


def build_visual_extractor(input_shape=(SIZE, SIZE, 3), freeze_backbone=True):
    """
    EfficientNet-B0 pretrained visual backbone → projected to 512-dim tokens.
    Output: (7, 7, 512)

    freeze_backbone=True  → Phase 1 (train head only)
    freeze_backbone=False → Phase 2 (fine-tune top layers)
    """
    inputs = layers.Input(shape=input_shape, name="visual_efficientnet_input")

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    backbone.trainable = not freeze_backbone

    x = backbone(inputs, training=False)   # (batch, 7, 7, 1280)

    # Project 1280 → 512 to match audio token dimension
    x = layers.Conv2D(512, kernel_size=1, padding='same', use_bias=False, name="proj_conv")(x)
    x = layers.BatchNormalization(name="proj_bn")(x)
    x = layers.ReLU(name="proj_relu")(x)   # (batch, 7, 7, 512)

    return Model(inputs, x, name="visual_extractor_v2")


def build_truthlens_v2(input_shape=(SIZE, SIZE, 3), freeze_backbone=True):
    """
    TruthLens v2: EfficientNet-B0 visual + DS-SE audio + Symmetric Cross-Attention.

    Two-phase training:
      Phase 1 (freeze_backbone=True):  train projection + audio stream + head
      Phase 2 (freeze_backbone=False): additionally fine-tune EfficientNet top layers
    """
    visual_input = layers.Input(shape=input_shape, name="visual_input")
    audio_input  = layers.Input(shape=input_shape, name="audio_input")

    visual_extractor = build_visual_extractor(input_shape, freeze_backbone=freeze_backbone)
    audio_extractor  = build_audio_extractor(input_shape)

    v_features = visual_extractor(visual_input)   # (batch, 7, 7, 512)
    a_features = audio_extractor(audio_input)     # (batch, 7, 7, 512)

    # Tokenize: 7x7 spatial grid → 49 tokens of dim 512
    v_tokens = layers.Reshape((49, 512), name="v_token_reshape")(v_features)
    a_tokens = layers.Reshape((49, 512), name="a_token_reshape")(a_features)

    # Symmetric Cross-Attention (identical to v1)
    v2a_attn = layers.MultiHeadAttention(num_heads=4, key_dim=128, name="visual_attends_audio")(
        query=v_tokens, key=a_tokens, value=a_tokens
    )
    a2v_attn = layers.MultiHeadAttention(num_heads=4, key_dim=128, name="audio_attends_visual")(
        query=a_tokens, key=v_tokens, value=v_tokens
    )

    v_pooled = layers.GlobalAveragePooling1D(name="v2a_pooled")(v2a_attn)
    a_pooled = layers.GlobalAveragePooling1D(name="a2v_pooled")(a2v_attn)

    fused = layers.Concatenate(name="fused_representation")([v_pooled, a_pooled])  # 1024-dim

    # Classifier head (identical to v1)
    x = layers.BatchNormalization()(fused)
    x = layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(1, activation='sigmoid', name="fake_probability")(x)

    return Model(
        inputs={"visual_input": visual_input, "audio_input": audio_input},
        outputs=output,
        name="TruthLens_v2"
    )


def unfreeze_top_layers(model, num_layers=50):
    """Unfreeze the top N layers of the EfficientNet backbone for Phase 2 fine-tuning."""
    backbone = model.get_layer("visual_extractor_v2").get_layer("efficientnetb0")
    backbone.trainable = True
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False
    print(f"EfficientNet: top {num_layers} layers unfrozen ({sum(1 for l in backbone.layers if l.trainable)} trainable layers)")


if __name__ == "__main__":
    model = build_truthlens_v2()
    model.summary()
    print(f"Total Parameters: {model.count_params():,}")
