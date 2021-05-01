import random
import numpy as np


class MGA:
    def __init__(self,
                 num_generations,
                 pa,
                 fitness_func,
                 min,
                 max,
                 initial_population=None,
                 ):

        self.num_generations = num_generations
        self.t = 0
        self.Pa = pa

        self.min = min
        self.max = max

        self.fitness_func = fitness_func

        self.previous_population = None
        self.previous_population_fitness = None

        self.current_generation = None
        self.current_population_fitness = None

        if initial_population is not None:
            self.current_population = initial_population
            self.t += 1
        else:
            self.generate_initial_population()

    def select_parents(self, fitness):
        # Select parents based on roulette wheel spinning method
        fitness_cumulative_sum = np.sum(fitness)
        probabilities = fitness / fitness_cumulative_sum

        # Cumulative probability
        cumulative_prob = []
        for i in range(len(probabilities)):
            if i == 0:
                cumulative_prob.append(probabilities[i])
            else:
                cumulative_prob.append(probabilities[i] + cumulative_prob[i - 1])

        # Number of parents
        n = 2
        selected_cromossomes = []
        while len(selected_cromossomes) < n:
            r = random.uniform(0, 1)
            if r < cumulative_prob[0] and fitness[0] not in selected_cromossomes:
                selected_cromossomes.append(fitness[0])
            else:
                # calculate the difference array
                difference_array = np.absolute(np.array(cumulative_prob) - np.array(r))

                # find the index of minimum element from the array
                index = difference_array.argmin()

                # Adjust index because random number can be larger than the its nearest. If that's true
                # the real index is the next because qi-1 < r <= qi
                if r > cumulative_prob[index]:
                    index += 1

                if fitness[index] not in selected_cromossomes:
                    # print(fitness[index])
                    # print(f'Indo inserir {fitness[index]} -- {selected_cromossomes}')
                    selected_cromossomes.append(fitness[index])

        return selected_cromossomes

    def evaluate_current_generation(self):
        # Incomplete
        current_population_fitness = []
        for chromosome in self.current_generation:
            current_population_fitness.append(self.fitness_func(chromosome))

        self.previous_population_fitness = self.current_population_fitness
        self.current_population_fitness = current_population_fitness

    def min_max(self, generation, mininum=True):
        generation = np.array(generation)

        p = []
        for i in range(generation[0].size):
            if mininum:
                p.append(np.amin(generation[:, i]))
            else:
                p.append(np.amax(generation[:, i]))

        return np.array(p)

    def crossover(self, parents, w):
        p1 = np.array(parents[0])
        p2 = np.array(parents[1])

        pmax = np.amax(parents)
        pmin = np.amin(parents)

        os_fitness = []

        os1 = (p1 + p2) / 2
        os_fitness.append(self.fitness_func(os1))

        os2 = (pmax * (1 - w)) + (
                    self.min_max(parents, mininum=False) * w)
        os_fitness.append(self.fitness_func(os2))

        os3 = (pmin * (1 - w)) + (
                    self.min_max(parents, mininum=True) * w)
        os_fitness.append(self.fitness_func(os3))

        os4 = (((pmax + pmin) * (1 - w)) + ((p1 + p2) * w)) / 2
        os_fitness.append(self.fitness_func(os4))

        # ----------------------------------------------
        # Não foi verificado este retorno
        # ----------------------------------------------
        # Return the offspring with the largest fitness
        best_offspring = [os1, os2, os3, os4][np.argmax(np.array(os_fitness))]
        return best_offspring, pmax, pmin

    def mutation(self, offspring):
        def generate_delta_nos_i(i, pmin, pmax):
            delta_nos_i = random.uniform(pmin - offspring[i], pmax - offspring[i])
            while offspring[i] + delta_nos_i < pmin or offspring[i] + delta_nos_i > pmax:
                delta_nos_i = random.uniform(pmin, pmax)
            return delta_nos_i

        pmax = np.amax(offspring)
        pmin = np.amin(offspring)

        zero_vector = []
        one_vector = []
        for i in range(len(offspring)):
            zero_vector.append(.0)
            one_vector.append(.1)

        i = round(random.uniform(0, len(offspring) - 1))

        nos1_zero_vector = np.array(zero_vector)
        nos1_zero_vector[i] = 1 * generate_delta_nos_i(i, pmin, pmax)
        nos1 = offspring + nos1_zero_vector

        i = round(random.uniform(0, len(offspring) - 1))

        nos2_zero_vector = np.array(zero_vector)
        nos2_zero_vector[i] = 1 * generate_delta_nos_i(i, pmin, pmax)
        nos2 = offspring + nos2_zero_vector

        pos3_vector = []
        for i in range(len(offspring)):
            pos3_vector.append(generate_delta_nos_i(i, pmin, pmax))
        nos3 = offspring + np.array(one_vector) * np.array(pos3_vector)

        return nos1, nos2, nos3

    def run(self):
        while self.t < self.num_generations:
            self.t += 1
            parents = self.select_parents(self.previous_population_fitness)

            best_offspring_son, pmax, pmin = self.crossover(parents)
            
            # final_offsprings = self.mutation(best_offspring_son)
            #
            # self.reproduce_population()
            #
            # if random.uniform(0, 1) < self.Pa:
            #     largest_fitness = self.get_largest_fitness()
            #     self.replace_smallest(largest_fitness)
            # else:
            #     if self.fitness(final_offsprings[0]) > self.fitness(self.get_smallest_fitness(self.last_generation)):
            #         self.replace_smallest(self.last_generation, final_offsprings[0])
            #     if self.fitness(final_offsprings[1]) > self.fitness(self.get_smallest_fitness(self.last_generation)):
            #         self.replace_smallest(self.last_generation, final_offsprings[1])
            #     if self.fitness(final_offsprings[2]) > self.fitness(self.get_smallest_fitness(self.last_generation)):
            #         self.replace_smallest(self.last_generation, final_offsprings[2])
            #
            # self.evaluate_current_generation()

    def mutation(self, offspring):
        pass
