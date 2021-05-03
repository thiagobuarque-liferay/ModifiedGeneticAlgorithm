import random
import numpy as np

from tensorflow.keras import layers
from tensorflow import keras

class MGA:
    def __init__(self,
                 population_size,
                 model,
                 fitness_func,
                 num_generations,
                 X,
                 Y,
                 pa=0.7,
                 w=0.9
                 ):
        self.model = model
        self.X = X
        self.Y = Y

        self.population_size = population_size
        self.num_generations = num_generations
        self.t = 0
        self.Pa = pa
        self.w = w

        self.min = min
        self.max = max

        self.fitness_func = fitness_func

        self.previous_population = []
        self.previous_population_fitness = []

        self.current_population = []
        self.current_population_fitness = []

    def generate_initial_population(self):
        for n in range(self.population_size):
            model = keras.models.clone_model(self.model)
            self.current_population.append(model.get_weights())

        # chromosome[i] -> Layers
        # chromosome[i][0] -> Weights
        # chromosome[i][1] -> Biases

    def select_parents(self):
        print('Select parents')
        # Select parents based on roulette wheel spinning method
        fitness_cumulative_sum = np.sum(np.array(self.previous_population_fitness))
        probabilities = np.array(self.previous_population_fitness) / fitness_cumulative_sum

        # Cumulative probability
        # print(f'Cumulative fitness sum: {fitness_cumulative_sum}')
        cumulative_prob = []
        for i in range(len(probabilities)):
            if i == 0:
                cumulative_prob.append(probabilities[i])
            else:
                cumulative_prob.append(probabilities[i] + cumulative_prob[i - 1])

        # Number of parents
        n = 2
        selected_cromossomes = []
        # User this array to store what indexes (cromossomes position) were selected because each chromossom
        # is a multi item array and can't be compared
        selected_indexs = []
        parents_fitness = []
        while len(selected_cromossomes) < n:
            r = random.uniform(0, 1)
            if r < cumulative_prob[0] and 0 not in selected_indexs:
                selected_cromossomes.append(self.previous_population[0])
                parents_fitness.append(self.previous_population_fitness[0])
                selected_indexs.append(0)
            else:
                # calculate the difference array
                difference_array = np.absolute(np.array(cumulative_prob) - np.array(r))

                # find the index of minimum element from the array
                index = difference_array.argmin()

                # Adjust index because random number can be larger than the its nearest. If that's true
                # the real index is the next because qi-1 < r <= qi
                if r > cumulative_prob[index]:
                    index += 1

                if index not in selected_indexs:
                    selected_cromossomes.append(self.previous_population[index])
                    parents_fitness.append(self.previous_population_fitness[index])
                    selected_indexs.append(index)

        return selected_cromossomes, parents_fitness

    def evaluate_current_population(self):
        # Incomplete
        # 1- Save last population
        # 2- Save last population fitness
        # 3- Save current population fitness
        curr_population_fitness = []
        for chromosome in self.current_population:
            curr_population_fitness.append(self.fitness_func(self.model, chromosome, self.X, self.Y))

        self.previous_population_fitness = curr_population_fitness
        self.previous_population = self.current_population

        self.current_population_fitness = curr_population_fitness

        print(f'{self.t} Fitness: {curr_population_fitness}')

    def min_max(self, population, mininum=True):
        population = np.array(population)

        p = []
        for i in range(population[0].size):
            if mininum:
                p.append(np.amin(population[:, i]))
            else:
                p.append(np.amax(population[:, i]))

        return np.array(p)

    def get_weights_as_list(self, chromosome):
        final_weights = []
        for params in chromosome:
            for p in params.flatten():
                final_weights.append(p)

        return final_weights

    def convert_to_chromosome_structure(self, list):
        i = 0

        # Each layer bias list is after a layer weight list. Layer weight list start at 0
        j = 0

        as_chromosome = []
        aux = []
        internal_aux = []
        for layer_params in self.current_population[0]:
            for content in layer_params:
                if j % 2 != 0:
                    # Biases
                    aux.append(list[i])
                    i += 1
                else:
                    # Weight lists for each node
                    for weight in content:
                        internal_aux.append(list[i])
                        i += 1
                    aux.append(internal_aux)
                    internal_aux = []

            as_chromosome.append(np.array(aux))
            aux = []
            j += 1

        return as_chromosome

    def crossover(self, parents, w):
        # print('Crossover')
        p1 = parents[0]
        p2 = parents[1]

        p1_weights = self.get_weights_as_list(p1)
        p2_weights = self.get_weights_as_list(p2)

        pmax = np.amax(p1_weights)
        pmin = np.amin(p2_weights)

        os_fitness = []

        os1 = (np.array(p1_weights) + np.array(p2_weights)) / 2

        os1 = self.convert_to_chromosome_structure(os1)
        os_fitness.append(self.fitness_func(self.model, os1, self.X, self.Y))

        os2 = (pmax * (1 - w)) + (
                self.min_max([p1_weights, p2_weights], mininum=False) * w)

        os2 = self.convert_to_chromosome_structure(os2)
        os_fitness.append(self.fitness_func(self.model, os2, self.X, self.Y))

        os3 = (pmin * (1 - w)) + (
                self.min_max([p1_weights, p2_weights], mininum=True) * w)

        os3 = self.convert_to_chromosome_structure(os3)
        os_fitness.append(self.fitness_func(self.model, os3, self.X, self.Y))

        os4 = (((pmax + pmin) * (1 - w)) + ((np.array(p1_weights) + np.array(p2_weights)) * w)) / 2

        os4 = self.convert_to_chromosome_structure(os4)
        os_fitness.append(self.fitness_func(self.model, os4, self.X, self.Y))

        # print(f'Os_fitness: {os_fitness}')
        best_offspring = [os1, os2, os3, os4][np.argmax(np.array(os_fitness))]
        return best_offspring

    def mutation(self, offspring):
        # print('Mutation')
        list_offspring = self.get_weights_as_list(offspring)
        def generate_delta_nos_i(i, pmin, pmax):
            # Passa pro outro lado pra ficar - e tals (olha o artigo quando for explicar)
            delta_nos_i = random.uniform(pmin - list_offspring[i], pmax - list_offspring[i])
            while list_offspring[i] + delta_nos_i < pmin or list_offspring[i] + delta_nos_i > pmax:
                delta_nos_i = random.uniform(pmin, pmax)
            return delta_nos_i

        pmax = np.amax(np.array(list_offspring))
        pmin = np.amin(np.array(list_offspring))

        zero_vector = []
        one_vector = []
        for i in range(len(list_offspring)):
            zero_vector.append(.0)
            one_vector.append(.1)

        i = round(random.uniform(0, len(list_offspring) - 1))

        nos1_zero_vector = np.array(zero_vector)
        nos1_zero_vector[i] = 1 * generate_delta_nos_i(i, pmin, pmax)
        nos1 = np.array(list_offspring) + nos1_zero_vector

        nos1 = self.convert_to_chromosome_structure(nos1)

        i = round(random.uniform(0, len(list_offspring) - 1))

        # Incompleto! É selecionado mais de 1 bi para ser 1 -- Qual a quantidade?
        nos2_zero_vector = np.array(zero_vector)
        nos2_zero_vector[i] = 1 * generate_delta_nos_i(i, pmin, pmax)
        nos2 = np.array(list_offspring) + nos2_zero_vector

        nos2 = self.convert_to_chromosome_structure(nos2)

        pos3_vector = []
        for i in range(len(list_offspring)):
            pos3_vector.append(generate_delta_nos_i(i, pmin, pmax))
        nos3 = np.array(list_offspring) + np.array(one_vector) * np.array(pos3_vector)

        nos3 = self.convert_to_chromosome_structure(nos3)

        return nos1, nos2, nos3

    def get_smallest_previous_population(self):
        i_smallest_fitness = np.argmin(self.previous_population_fitness)
        chromosome = self.current_population[i_smallest_fitness]

        return i_smallest_fitness, chromosome, self.previous_population_fitness[i_smallest_fitness]

    def replace_smallest(self, chromosome, chromosome_fitness, index):
        # The index of smallest from previous population is the same as the index in the
        # current population (it's not generated yet)
        self.current_population[index] = chromosome
        self.current_population_fitness[index] = chromosome_fitness

    def gest_best_model(self):
        i_largest_fitness = np.argmax(self.current_population_fitness)
        chromosome = self.current_population[i_largest_fitness]

        return chromosome

    def run(self):
        self.generate_initial_population()
        self.evaluate_current_population()
        while self.t < self.num_generations:
            self.t += 1
            parents, parents_fitness = self.select_parents()
            # print(f'Parents: {parents_fitness}')

            best_offspring_son = self.crossover(parents, self.w)

            nos1, nos2, nos3 = self.mutation(best_offspring_son)

            fitness_nos1 = self.fitness_func(self.model, nos1, self.X, self.Y)
            fitness_nos2 = self.fitness_func(self.model, nos2, self.X, self.Y)
            fitness_nos3 = self.fitness_func(self.model, nos3, self.X, self.Y)

            i_smallest_previous, smallest_previous, fitness_smallest_previous = self.get_smallest_previous_population()

            r = random.uniform(0, 1)
            if r < self.Pa:
                mutations_fitness = [fitness_nos1, fitness_nos2, fitness_nos3]
                i_best_mutation = np.argmax(np.array(mutations_fitness))
                self.replace_smallest([nos1, nos2, nos3][i_best_mutation], mutations_fitness[i_best_mutation], i_smallest_previous)
            else:
                if fitness_nos1 > fitness_smallest_previous:
                    self.replace_smallest(nos1, fitness_nos1, i_smallest_previous)
                elif fitness_nos2 > fitness_smallest_previous:
                    self.replace_smallest(nos2, fitness_nos2, i_smallest_previous)
                elif fitness_nos3 > fitness_smallest_previous:
                    self.replace_smallest(nos3, fitness_nos3, i_smallest_previous)

            self.evaluate_current_population()
