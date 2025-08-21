import tensorflow as tf



class YAMNetPlusAutoEncoder(tf.keras.Model):
    def __init__(self, yamnet_layer, ae_model):
        super().__init__()
        # self.yamnet = yamnet_layer
        self.ae = ae_model
        # self.yamnet.trainable = False  

    #	모델의 순전파만 정의
    def call(self, embedding):
        if len(audio.shape) == 3 and audio.shape[-1] == 1:
            audio = tf.squeeze(audio, axis=-1)

        audio = tf.reshape(audio, [-1])
        _, embedding, _ = self.yamnet(audio)
        
        embedding = tf.expand_dims(embedding, axis=-1)
        x_hat, z = self.ae(embedding)
        # print(f"\n\n\n\n\n\n\n\n\nx_hat.shape : {x_hat.shape} embedding shape  : {embedding.shape}\n\n\n\n\n\n\n")
        print(f"\n\n\n\n\n\n\n\nx_hat : {x_hat.dtype}, embedding : {embedding.dtype}\n\n\n\n\n\n\n\n ")
        return x_hat
    

    def train_step(self, data):
        # Unpack the data. Its structure depends on your model and
        # on what you pass to `fit()`.
        audio = data
        if isinstance(data, tuple):
            audio = data[0]  
        else:
            audio = data
        
        print(f"\n\n\n\n\n\n\n  audio : {audio.dtype} , audio_shape {audio.shape}")
        if len(audio.shape) == 3 and audio.shape[-1] == 1:
            audio = tf.squeeze(audio, axis=-1)

        audio = tf.reshape(audio, [-1])
        _, embedding, _ = self.yamnet(audio)
        embedding = tf.expand_dims(embedding, axis=-1)
        with tf.GradientTape() as tape:
            embedding_pred = self(embedding, training=True)  # Forward pass
            # Compute the loss value
            # (the loss function is configured in `compile()`)
            loss = self.compiled_loss(embedding, embedding_pred, regularization_losses=self.losses)

        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        # Update weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))
        # Update metrics (includes the metric that tracks the loss)
        self.compiled_metrics.update_state(embedding, embedding_pred)
        # Return a dict mapping metric names to current value
        return {m.name: m.result() for m in self.metrics}