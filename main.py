import random
import math
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tensorflow.keras import layers
from tensorflow import keras

from MGA.MGA import MGA


def fitness(model, weights, X, Y):
    model.set_weights(weights=weights)
    return 1 / model.evaluate(X, Y, verbose=0, batch_size=5)[0] + 0.0000000001


if __name__ == '__main__':
    iris = load_iris()
    X = iris['data']
    y = iris['target']
    names = iris['target_names']
    feature_names = iris['feature_names']

    # One hot encoding
    enc = OneHotEncoder()
    Y = enc.fit_transform(y[:, np.newaxis]).toarray()

    # Scale data to have mean 0 and variance 1
    # which is importance for convergence of the neural network
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split the data set into training and testing
    X_train, X_test, Y_train, Y_test = train_test_split(
        X_scaled, Y, test_size=0.3, random_state=2)

    n_features = X.shape[1]
    n_classes = Y.shape[1]

    # print(X_test)

    model = keras.Sequential(
        [layers.Dense(8, input_dim=n_features, activation='sigmoid'),
         layers.Dense(n_classes, activation='softmax')]
    )

    print(f'\nPesos no começo: {model.get_weights()}')

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=["accuracy"])

    print(f'Before training -- on start {model.evaluate(X_test, Y_test, verbose=0, batch_size=5)}\n')
    # print(f'on start  (test) {model.evaluate(X_test, Y_test)}\n')

    history = model.fit(X_train, Y_train,
                        batch_size=5,
                        validation_data=(X_test, Y_test),
                        verbose=0,
                        epochs=50)

    print(f'After training on start {model.evaluate(X_test, Y_test, verbose=0, batch_size=5)}\n')
    # print(f'on start  (test) {model.evaluate(X_test, Y_test)}\n')

    ga = MGA(population_size=2, model=model, fitness_func=fitness, num_generations=50, X=X_train, Y=Y_train)
    ga.run()

    weights = ga.gest_best_model()
    model.set_weights(weights=weights)
    print(f'\n\nOn end (train) {model.evaluate(X_train, Y_train, verbose=0, batch_size=5)}')
    print(f'\n\nOn end (test) {model.evaluate(X_test, Y_test, verbose=0, batch_size=5)}')
    print(f'Fitness (train): {fitness(model, weights, X_train, Y_train)}')
    print(f'Fitness (test): {fitness(model, weights, X_test, Y_test)}')

    print(f'\nPesos no fim: {model.get_weights()}')
