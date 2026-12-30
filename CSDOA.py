import numpy as np
import tensorflow as tf
from KD_OBD_RMT import build_teacher,build_student,Distiller



def tent_map(n, x0=0.7):
    x = np.zeros(n)
    x[0] = x0

    for i in range(n - 1):
        if x[i] <= 0.511:
            x[i + 1] = x[i] / 0.489
        else:
            x[i + 1] = (1 - x[i]) / 0.511

        x[i + 1] = np.clip(x[i + 1], 0, 1)

    return x


def fitness(params, X_train, X_test, y_train, y_test):

    lr = float(params[0])
    batch_size = int(params[1])
    alpha = float(params[2])
    temp = float(params[3])

    teacher = build_teacher()
    student = build_student()

    teacher.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])

    teacher.fit(X_train, y_train,
                epochs=5,
                batch_size=32,
                verbose=0)

    distiller = Distiller(student=student, teacher=teacher)

    distiller.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        metrics=['accuracy'],
        student_loss_fn=tf.keras.losses.SparseCategoricalCrossentropy(),
        distill_loss_fn=tf.keras.losses.KLDivergence(),
        alpha=alpha,
        temperature=temp)

    distiller.fit(
        X_train, y_train,
        epochs=5,
        batch_size=batch_size,
        verbose=0)

    loss, acc = distiller.evaluate(X_test, y_test, verbose=0)

    return loss


class CSDOA:

    def __init__(self, fitness_func, dim, lb, ub,
                 pop_size=8, iterations=6):

        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.array(lb)
        self.ub = np.array(ub)
        self.pop_size = pop_size
        self.iterations = iterations

    def init_population(self):
        chaotic = tent_map(self.pop_size)

        pop = []
        for c in chaotic:
            pop.append(self.lb + c * (self.ub - self.lb))
        return np.array(pop)
    

    def optimize(self, X_train, y_train, X_val, y_val):

        pop = self.init_population()

        best_pos = None
        best_fit = np.inf

        for t in range(self.iterations):

            print(f"\nIteration {t+1}/{self.iterations}")

            for i in range(self.pop_size):
                fit = self.fitness_func(pop[i],
                                        X_train, y_train,
                                        X_val, y_val)

                if fit < best_fit:
                    best_fit = fit
                    best_pos = pop[i].copy()

            print("Best Loss:", best_fit)

            for i in range(self.pop_size):

                r = np.random.rand(self.dim)

                pop[i] = pop[i] + r * (best_pos - pop[i])

                if np.random.rand() < 0.3:
                    pop[i] += (np.random.rand(self.dim) - 0.5) * (self.ub - self.lb)
                pop[i] = np.clip(pop[i], self.lb, self.ub)

        return best_pos, best_fit
    
    
    
    