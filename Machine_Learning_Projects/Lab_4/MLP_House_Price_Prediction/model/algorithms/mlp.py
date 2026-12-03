import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

def build_mlp(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(1, activation="linear"),
    ])
    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=[tf.keras.metrics.MeanSquaredError(name="mse"),
                 tf.keras.metrics.MeanAbsoluteError(name="mae")]
    )
    return model

def train_mlp(model, X_train, y_train, epochs=150, batch_size=32):
    callback = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    return model.fit(X_train, y_train, validation_split=0.2, epochs=epochs,
                     batch_size=batch_size, callbacks=[callback], verbose=1)
