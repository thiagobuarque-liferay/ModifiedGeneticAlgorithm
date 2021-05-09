import random
import math
import numpy as np
#
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tensorflow.keras import layers
from tensorflow import keras

from MGA.MGA import MGA

import pandas as pd

import tensorflow.keras
from tensorflow.keras import layers

# NLTK
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# SKLearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (LabelBinarizer, LabelEncoder)
from sklearn.metrics import (
    precision_score,
    recall_score,
    accuracy_score,
    f1_score,
    classification_report,
)

import re
from keras.preprocessing.text import Tokenizer

#
data = pd.read_csv('PROMISE_exp.csv')
data.drop(data[data.Class == 'F'].index, inplace=True)
data.drop(data[data.Class == 'PO'].index, inplace=True)
data.drop(data[data.Class == 'L'].index, inplace=True)
data.drop(data[data.Class == 'FT'].index, inplace=True)

# Transforma texto para minúsculo
data['RequirementText'] = data['RequirementText'].apply(lambda x: " ".join(x.lower() for x in x.split()))

# Remove simbolos
data['RequirementText'] = data['RequirementText'].str.replace('[^\w\s]', " ")
# Remove números
data['RequirementText'] = data['RequirementText'].apply(
    lambda x: "".join(re.sub(r'\s\d+\s\d+|\s\d+\s|\s\d+$|^\d+\s', ' ', x)))

# Remove palavras irrelevantes
stop = stopwords.words('english')
data['RequirementText'] = data['RequirementText'].apply(lambda x: " ".join(x for x in x.split() if x not in stop))

# Lematização
wordnet_lemmatizer = WordNetLemmatizer()
data['RequirementText'] = data['RequirementText'].apply(
    lambda x: " ".join([wordnet_lemmatizer.lemmatize(word) for word in x.split()]))

le = LabelEncoder()
lb = LabelBinarizer()
tokenizer = Tokenizer()

# Separa em conjunto de treino e teste
x_train, x_test, y_train, y_test = train_test_split(data['RequirementText'], data['Class'], test_size=0.20)

# TF-IDF
tokenizer.fit_on_texts(x_train)
x_train = tokenizer.texts_to_matrix(x_train, mode='tfidf')
x_test = tokenizer.texts_to_matrix(x_test, mode='tfidf')

# Label encoder y_train
le.fit(y_train)
le_y_train = le.transform(y_train)

# Label encoder y_test
le.fit(y_test)
le_y_test = le.transform(y_test)

# Label binarizer y_train
lb.fit(y_train)
y_train = lb.transform(y_train)
y_test = lb.transform(y_test)

tensorflow.keras.backend.clear_session()


def fitness(weights):
    global x_train, y_train
    # model = tensorflow.keras.models.Sequential()
    # model.add(layers.Dense(size[0], input_dim=x_train.shape[1], activation='tanh'))
    # model.add(layers.Dense(size[1], activation='tanh'))
    # model.add(layers.Dense(11, activation='softmax'))
    #
    # model.compile(
    #     loss="categorical_crossentropy",
    #     optimizer="rmsprop",
    #     metrics=["accuracy"]
    # )
    #
    # model.fit(x_train, y_train, batch_size=32, epochs=10, verbose=0, validation_split=0.125, validation_batch_size=32)
    model.set_weights(weights=weights)

    return 1 / (model.evaluate(x_train, y_train, verbose=0)[0] + 1)
    # return 1 / model.evaluate(X, Y, verbose=0, batch_size=32)[0] + 0.0000000001


# def fitness_func(size):
#     global x_train, y_train, x_test, y_test
#     from keras.callbacks import EarlyStopping
#
#     from sklearn.model_selection import KFold
#
#     from sklearn.metrics import f1_score
#     import keras.backend as K
#
#     results = []
#     kf = KFold(n_splits=5, shuffle=True)
#     kf.get_n_splits(x_train)
#     for train_index, test_index in kf.split(x_train):
#         K.clear_session()
#
#         X_train, X_valid = x_train[train_index], x_train[test_index]
#         Y_train, Y_valid = y_train[train_index], y_train[test_index]
#
#         model = tensorflow.keras.models.Sequential()
#         model.add(layers.Dense(size[0], input_dim=x_train.shape[1], activation="tanh"))
#         model.add(layers.Dropout(0.5))
#
#         model.add(layers.Dense(8, activation='softmax'))
#
#         callbacks_list = []
#
#         es = EarlyStopping(monitor='val_loss', mode='min', verbose=0, patience=5, restore_best_weights=True)
#         callbacks_list.append(es)
#
#         optimizer = keras.optimizers.RMSprop(learning_rate=0.003)
#
#         model.compile(
#             loss="categorical_crossentropy",
#             optimizer=optimizer
#         )
#
#         model.fit(X_train, Y_train,
#                   epochs=50,
#                   verbose=0,
#                   validation_data=(X_valid, Y_valid),
#                   callbacks=callbacks_list)
#
#         predict = model.predict(x_test, verbose=0)
#         y_pred_bool = np.argmax(predict, axis=1)
#
#         f1 = f1_score(le_y_test, y_pred_bool, zero_division=0, average='macro')
#         results.append(f1)
#
#     average = np.sum(results) / len(results)
#
#     return average


if __name__ == '__main__':
    # model = tensorflow.keras.models.Sequential()
    # model.add(layers.Dense(32, input_dim=x_train.shape[1], activation='tanh'))
    # # model.add(layers.Dense(size[1], activation='tanh'))
    # model.add(layers.Dense(8, activation='softmax'))
    #
    # model.compile(
    #     loss="categorical_crossentropy",
    #     optimizer="rmsprop",
    #     metrics=["accuracy"]
    # )

    def fitness_func(solution):
        global data_inputs, data_outputs, model

        model.set_weights(weights=solution)

        predictions = model.predict(data_inputs)

        bce = tensorflow.keras.losses.BinaryCrossentropy()
        solution_fitness = 1.0 / (bce(data_outputs, predictions).numpy() + 1)

        return solution_fitness


    # Build the keras model using the functional API.
    input_layer = tensorflow.keras.layers.Input(2)
    dense_layer = tensorflow.keras.layers.Dense(4, activation="relu")(input_layer)
    output_layer = tensorflow.keras.layers.Dense(2, activation="softmax")(dense_layer)

    model = tensorflow.keras.Model(inputs=input_layer, outputs=output_layer)

    # Create an instance of the pygad.kerasga.KerasGA class to build the initial population.

    # XOR problem inputs
    data_inputs = np.array([[0.0, 0.0],
                            [0.0, 1.0],
                            [1.0, 0.0],
                            [1.0, 1.0]])

    # XOR problem outputs
    data_outputs = np.array([[1.0, 0.0],
                             [0.0, 1.0],
                             [0.0, 1.0],
                             [1.0, 0.0]])

    # print(np.random.randint(1, 250, size=2).flatten())
    ga = MGA(model=model, population_size=10, fitness_func=fitness_func, num_generations=500)
    ga.run()

    weights = ga.gest_best_model()
    # model.set_weights(weights=weights)

    # model.fit(x_train, y_train, batch_size=32, epochs=10, verbose=1, validation_split=0.125, validation_batch_size=32)
    # print(f'\n\nOn end (train) {model.evaluate(x_train, y_train, verbose=1)[1]}')
    # print(f'Fitness: {fitness(weights)}')
    print(f'Fitness (train): {fitness_func(weights)}')
    # print(f'\n\nOn end (test) {model.evaluate(x_test, y_test, verbose=1)[1]}')

    # print(f'\nPesos no fim: {model.get_weights()}')
