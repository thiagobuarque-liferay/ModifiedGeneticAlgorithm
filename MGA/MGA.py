import random
import numpy as np

from tensorflow.keras import layers
from tensorflow import keras


class MGA:
    def __init__(self,
                 model,
                 population_size,
                 fitness_func,
                 num_generations,
                 pa=0.1,
                 w=0.8,
                 hyperparameter_tuning=False
                 ):
        self.model = model
        self.chromosome_base = self.model.get_weights()

        self.population_size = population_size
        self.num_generations = num_generations
        self.t = 0
        self.Pa = pa
        self.w = w

        self.fitness_func = fitness_func

        self.previous_population = []
        self.previous_population_fitness = []

        self.current_population = []

        self.largest_fitness = 0
        self.hyperparameter_tuning = hyperparameter_tuning

    def generate_initial_population(self):
        if self.hyperparameter_tuning:
            for n in range(self.population_size):
                self.current_population.append([int(random.uniform(14, 250))])
        else:
            size_chromosome = 0
            for parameters in self.model.get_weights():
                size_chromosome += len((parameters.flatten()))

            for n in range(self.population_size):
                new_chromosome = []
                for i in range(size_chromosome):
                    new_chromosome.append(random.uniform(-1, 1))

                self.current_population.append(new_chromosome)

    def evaluate_current_population(self):
        curr_population_fitness = []
        largest_fitness = -100000
        fitness = 0
        for chromosome in self.current_population:
            fitness = self.fitness_func(self.convert_to_chromosome_structure(chromosome))
            curr_population_fitness.append(fitness)
            if fitness > largest_fitness:
                largest_fitness = fitness

        self.previous_population_fitness = curr_population_fitness
        self.previous_population = self.current_population

        self.largest_fitness = largest_fitness
        print(f'\n{self.t} Fitness: {largest_fitness}\n')

    def min_max(self, parents, mininum=True):
        parents = np.array(parents)

        p = []
        for i in range(parents[0].size):
            if mininum:
                p.append(np.amin(parents[:, i]))
            else:
                p.append(np.amax(parents[:, i]))

        return np.array(p)

    def get_weights_as_list(self, chromosome):
        final_weights = []
        for params in chromosome:
            for p in params.flatten():
                final_weights.append(p)

        return final_weights

    def convert_to_chromosome_structure(self, list):
        if self.hyperparameter_tuning:
            return list
        i = 0

        # Each layer bias list is after a layer weight list. Layer weight list start at 0
        j = 0

        as_chromosome = []
        aux = []
        internal_aux = []
        for layer_params in self.chromosome_base:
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

    # Tudo certo! Selo: Thiago aprovações
    def select_parents(self):

        # ------------------------------------------------------------
        # Select parents based on roulette wheel spinning method
        # ------------------------------------------------------------

        fitness_cumulative_sum = np.sum(np.array(self.previous_population_fitness))
        probabilities = np.array(self.previous_population_fitness) / fitness_cumulative_sum

        # Cumulative probability
        cumulative_prob = []
        for i in range(len(probabilities)):
            if i == 0:
                cumulative_prob.append(probabilities[i])
            else:
                cumulative_prob.append(probabilities[i] + np.array(cumulative_prob[i - 1]))

        # Number of parents
        n = 2
        selected_parents = []
        # User this array to store what indexes (cromosomes position) were selected
        # because each chromossome is a multi item list and can't be compared
        selected_indexes = []
        parents_fitness = []
        while len(selected_parents) < n:
            r = random.uniform(0, 1)
            if r < cumulative_prob[0] and 0 not in selected_indexes:
                selected_parents.append(self.previous_population[0])
                parents_fitness.append(self.previous_population_fitness[0])
                selected_indexes.append(0)
            else:
                # calculate the difference array
                difference_array = np.absolute(np.array(cumulative_prob) - np.array(r))

                # find the index of minimum element from the array
                index = difference_array.argmin()

                # Adjust index because random number can be larger than the its nearest. If that's true
                # the real index is the next because qi-1 < r <= qi
                if r > cumulative_prob[index]:
                    index += 1

                if index not in selected_indexes:
                    selected_parents.append(self.previous_population[index])
                    parents_fitness.append(self.previous_population_fitness[index])
                    selected_indexes.append(index)

        return selected_parents, parents_fitness

    # Tudo certo! Selo: Thiago aprovações
    def crossover(self, parents, w):
        p1 = parents[0]
        p2 = parents[1]

        pmax = np.amax([p1, p2])
        pmin = np.amin([p1, p2])

        parents_sum = np.array(p1) + np.array(p2)

        os_fitness = []
        os1 = parents_sum / 2
        os_fitness.append(self.fitness_func(self.convert_to_chromosome_structure(os1)))

        max = self.min_max([p1, p2], mininum=False)
        min = self.min_max([p1, p2], mininum=True)

        os2 = (pmax * (1 - w)) + (np.array(max) * w)
        os_fitness.append(self.fitness_func(self.convert_to_chromosome_structure(os2)))

        os3 = (pmin * (1 - w)) + (np.array(min) * w)
        os_fitness.append(self.fitness_func(self.convert_to_chromosome_structure(os3)))

        os4 = (((pmax + pmin) * (1 - w)) + (parents_sum * w)) / 2
        os_fitness.append(self.fitness_func(self.convert_to_chromosome_structure(os4)))

        best_offspring = [os1, os2, os3, os4][np.argmax(np.array(os_fitness))]
        return best_offspring

    # Tudo certo (exceto aquilo de quantos bi's vao ser selecionados na mutação 2) Selo: Thiago aprovações
    def mutation(self, offspring):
        def generate_delta_nos_i(i, paramin, paramax):
            return random.uniform(paramin - offspring[i], paramax - offspring[i])

        paramax = np.amax(offspring)
        paramin = np.amin(offspring)

        zero_vector = []
        for i in range(len(offspring)):
            zero_vector.append(0.0)

        i = round(random.uniform(0, len(offspring) - 1))

        nos1_zero_vector = np.array(zero_vector)
        nos1_zero_vector[i] = 1 * generate_delta_nos_i(i, paramin, paramax)
        nos1 = np.array(offspring) + np.array(nos1_zero_vector)

        # Incompleto! É selecionado mais de 1 bi para ser 1 -- Qual a quantidade?
        nos2_zero_vector = np.array(zero_vector)
        for i in range(len(offspring)):
            nos2_zero_vector[i] = float(round(random.uniform(0, 1))) * generate_delta_nos_i(i, paramin, paramax)

        nos2 = np.array(offspring) + np.array(nos2_zero_vector)

        pos3_vector = []
        for i in range(len(offspring)):
            pos3_vector.append(generate_delta_nos_i(i, paramin, paramax))
        nos3 = np.array(offspring) + np.array(pos3_vector)

        return nos1, nos2, nos3

    def get_smallest_previous_population(self):
        i_smallest_fitness = np.argmin(self.previous_population_fitness)
        chromosome = self.current_population[i_smallest_fitness]

        return i_smallest_fitness, chromosome, self.previous_population_fitness[i_smallest_fitness]

    def gest_best_model(self):
        i_largest_fitness = np.argmax(self.previous_population_fitness)
        chromosome = self.previous_population[i_largest_fitness]

        return self.convert_to_chromosome_structure(chromosome)

    def r_evaluate_current_population(self, replacer=None, replacer_fitness=None, i_smallest_previous=None):
        # Evaluate new population without calculating all fitness again
        # Leung algorithm just replace one chromosome by generation, so it's only necessary to
        # replace the smallest with the 'replacer' and 'replacer's fitness'
        if replacer is None:
            return
        self.current_population[i_smallest_previous] = replacer
        self.previous_population = self.current_population
        self.previous_population_fitness[i_smallest_previous] = replacer_fitness

        if replacer_fitness > self.largest_fitness:
            self.largest_fitness = replacer_fitness

    def run(self):
        self.generate_initial_population()
        # return
        self.evaluate_current_population()
        # print('-------')
        while self.t < self.num_generations - 1:
            self.t += 1
            parents, parents_fitness = self.select_parents()
            # print(f'Parents: {parents_fitness}')
            # print('-------fim parents-------')

            best_offspring_son = self.crossover(parents, self.w)
            # print('-------fim crossover-------')

            nos1, nos2, nos3 = self.mutation(best_offspring_son)
            # print('-------fim mutation-------')

            fitness_nos1 = self.fitness_func(self.convert_to_chromosome_structure(nos1))
            fitness_nos2 = self.fitness_func(self.convert_to_chromosome_structure(nos2))
            fitness_nos3 = self.fitness_func(self.convert_to_chromosome_structure(nos3))

            i_smallest_previous, smallest_previous, fitness_smallest_previous = self.get_smallest_previous_population()

            replacer = None
            replacer_fitness = None

            if random.uniform(0, 1) < self.Pa:
                mutations_fitness = [fitness_nos1, fitness_nos2, fitness_nos3]
                i_best_mutation = np.argmax(np.array(mutations_fitness))
                replacer = [nos1, nos2, nos3][i_best_mutation]
                replacer_fitness = mutations_fitness[i_best_mutation]
            else:
                if fitness_nos1 > fitness_smallest_previous:
                    replacer = nos1
                    replacer_fitness = fitness_nos1
                elif fitness_nos2 > fitness_smallest_previous:
                    replacer = nos2
                    replacer_fitness = fitness_nos2
                elif fitness_nos3 > fitness_smallest_previous:
                    replacer = nos3
                    replacer_fitness = fitness_nos3

            # Evaluate population
            if (replacer is not None) and (replacer_fitness is not None):
                self.r_evaluate_current_population(replacer, replacer_fitness, i_smallest_previous)
            else:
                self.r_evaluate_current_population()

            print(f'{self.t + 1} | Fitness: {self.largest_fitness}')
