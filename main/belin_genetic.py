import taichi as ti
import numpy as np
import cv2
import os
import random

# Inițializăm Taichi pe CPU (sau gpu dacă dorești: arch=ti.gpu)
ti.init(arch=ti.cpu)


# ==========================================
# 1. SETUP & DATA READING
# ==========================================

def read_coords_from_file(filepath):
    coords = []
    try:
        if not os.path.exists(filepath):
            return get_berlin52_backup_coords()
        with open(filepath, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        coords.append([float(parts[1]), float(parts[2])])
                    except ValueError:
                        continue
        return np.array(coords, dtype=np.float32)
    except:
        return get_berlin52_backup_coords()


def get_berlin52_backup_coords():
    # Coordonate hardcodate backup
    data = [[565, 575], [25, 185], [345, 750], [945, 685], [845, 655], [880, 660], [25, 230], [525, 1000], [580, 1175],
            [650, 1130],
            [1605, 620], [1220, 580], [1465, 200], [1530, 5], [845, 680], [725, 370], [145, 665], [415, 635],
            [510, 875], [560, 365],
            [300, 465], [520, 585], [480, 415], [835, 625], [975, 580], [1215, 245], [1320, 315], [1250, 400],
            [660, 180], [410, 250],
            [420, 555], [575, 665], [1150, 1160], [700, 580], [685, 595], [685, 610], [770, 610], [795, 645],
            [720, 635], [760, 650],
            [475, 960], [95, 260], [875, 920], [700, 500], [555, 815], [830, 485], [1170, 65], [830, 610], [605, 625],
            [595, 360],
            [1340, 725], [1740, 245]]
    return np.array(data, dtype=np.float32)


def scale_coords_to_screen(coords, width=800, height=600, padding=50):
    if len(coords) == 0: return []
    min_xy = np.min(coords, axis=0)
    max_xy = np.max(coords, axis=0)
    rng = max_xy - min_xy
    rng[rng == 0] = 1
    scale = min((width - 2 * padding) / rng[0], (height - 2 * padding) / rng[1])
    scaled = []
    for x, y in coords:
        sx = int(padding + (x - min_xy[0]) * scale)
        sy = int(height - padding - (y - min_xy[1]) * scale)
        scaled.append((sx, sy))
    return scaled


# ==========================================
# 2. TAICHI FIELDS & KERNELS
# ==========================================

# Parametrii globali
MAX_CITIES = 100
MAX_POP = 10000

# Declarare Fields
num_cities_ti = ti.field(dtype=ti.i32, shape=())
city_coords = ti.Vector.field(2, dtype=ti.f32, shape=MAX_CITIES)
population = ti.field(dtype=ti.i32, shape=(MAX_POP, MAX_CITIES))
next_population = ti.field(dtype=ti.i32, shape=(MAX_POP, MAX_CITIES))
fitness_scores = ti.field(dtype=ti.f32, shape=MAX_POP)

# Best Global
best_tour_ever = ti.field(dtype=ti.i32, shape=MAX_CITIES)
best_dist_ever = ti.field(dtype=ti.f32, shape=())
# Indexul celui mai bun din generatia curenta
current_best_idx = ti.field(dtype=ti.i32, shape=())


@ti.kernel
def init_data(coords_np: ti.types.ndarray(), n: ti.i32):
    num_cities_ti[None] = n
    best_dist_ever[None] = 1e9
    for i in range(n):
        city_coords[i] = ti.Vector([coords_np[i, 0], coords_np[i, 1]])


@ti.kernel
def init_population(pop_size: ti.i32):
    n = num_cities_ti[None]
    for i in range(pop_size):
        for j in range(n):
            population[i, j] = j
        # Shuffle
        for j in range(n):
            k = int(ti.random() * n)
            temp = population[i, j]
            population[i, j] = population[i, k]
            population[i, k] = temp


@ti.func
def calc_dist(i: ti.i32, n: ti.i32) -> ti.f32:
    dist = 0.0
    for j in range(n):
        c1 = population[i, j]
        c2 = population[i, (j + 1) % n]
        dist += (city_coords[c1] - city_coords[c2]).norm()
    return dist


@ti.kernel
def compute_fitness(pop_size: ti.i32):
    n = num_cities_ti[None]
    for i in range(pop_size):
        fitness_scores[i] = calc_dist(i, n)


@ti.kernel
def update_best(pop_size: ti.i32):
    best_idx = 0
    min_val = 1e9

    # Gasim cel mai bun din generatia curenta
    for i in range(pop_size):
        val = fitness_scores[i]
        if val < min_val:
            min_val = val
            best_idx = i

    current_best_idx[None] = best_idx

    # Actualizam global best
    if min_val < best_dist_ever[None]:
        best_dist_ever[None] = min_val
        n = num_cities_ti[None]
        for j in range(n):
            best_tour_ever[j] = population[best_idx, j]


@ti.func
def parent_selection(pop_size: ti.i32, k: ti.i32) -> ti.i32:
    best_idx = int(ti.random() * pop_size)
    best_val = fitness_scores[best_idx]
    for _ in range(k - 1):
        idx = int(ti.random() * pop_size)
        val = fitness_scores[idx]
        if val < best_val:
            best_val = val
            best_idx = idx
    return best_idx


@ti.func
def is_in_segment(val: ti.i32, parent_idx: ti.i32, start: ti.i32, end: ti.i32) -> ti.i32:
    found = 0
    for k in range(start, end):
        if population[parent_idx, k] == val:
            found = 1
    return found


@ti.kernel
def generate_next_generation(pop_size: ti.i32, mutation_rate: ti.f32):
    n = num_cities_ti[None]

    # --- ELITISM STRICT ---
    # Primul individ (index 0) din noua generatie va fi copia exacta a Global Best
    # Astfel nu pierdem niciodata progresul
    for j in range(n):
        next_population[0, j] = best_tour_ever[j]

    # Restul populatiei (de la 1 la pop_size) se genereaza prin evolutie
    for i in range(1, pop_size):
        p1 = parent_selection(pop_size, 5)
        p2 = parent_selection(pop_size, 5)

        # --- ORDERED CROSSOVER ---
        start = int(ti.random() * n)
        end = int(ti.random() * n)
        if start > end:
            temp = start
            start = end
            end = temp

        for j in range(n):
            next_population[i, j] = -1
        for j in range(start, end):
            next_population[i, j] = population[p1, j]

        current_p2_idx = 0
        for j in range(n):
            if next_population[i, j] == -1:
                cand = population[p2, current_p2_idx]
                while is_in_segment(cand, p1, start, end):
                    current_p2_idx += 1
                    if current_p2_idx >= n: current_p2_idx = 0
                    cand = population[p2, current_p2_idx]
                next_population[i, j] = cand
                current_p2_idx += 1

        # --- INVERSION MUTATION (Mult mai puternica decat SWAP pentru TSP) ---
        # Inverseaza ordinea oraselor intr-un segment random
        if ti.random() < mutation_rate:
            m_start = int(ti.random() * n)
            m_end = int(ti.random() * n)

            if m_start > m_end:
                temp = m_start
                m_start = m_end
                m_end = temp

            # Inversam segmentul [m_start, m_end]
            length = m_end - m_start
            for k in range(length // 2 + 1):  # +1 pt siguranta la odd lengths
                idx1 = m_start + k
                idx2 = m_end - k
                if idx1 < idx2:
                    val1 = next_population[i, idx1]
                    val2 = next_population[i, idx2]
                    next_population[i, idx1] = val2
                    next_population[i, idx2] = val1


@ti.kernel
def copy_next_to_current(pop_size: ti.i32):
    n = num_cities_ti[None]
    for i, j in ti.ndrange(pop_size, n):
        population[i, j] = next_population[i, j]


# ==========================================
# 3. MAIN LOOP & VISUALIZATION
# ==========================================

def solve_berlin52_taichi(n_pop=2000, generations=10000):
    # Cale hardcodata
    FILE_PATH = r"C:\Users\TUDOR\Desktop\APS\berlin\dataset\mapa.txt"

    raw_coords = read_coords_from_file(FILE_PATH)
    if len(raw_coords) == 0:
        print("No data.")
        return

    num_cities = len(raw_coords)
    screen_coords = scale_coords_to_screen(raw_coords)

    # Init
    init_data(raw_coords, num_cities)
    init_population(n_pop)

    print(f"Starting Taichi GA (Optimized Logic) with {n_pop} individuals...")

    width, height = 800, 600

    # Setam parametrii
    # Rata de mutatie mai mare (0.35) pentru ca Inversion mutation ajuta mult
    # si vrem diversitate
    mutation_rate = 0.35

    for gen in range(generations):
        # 1. Calculeaza Fitness
        compute_fitness(n_pop)

        # 2. Update Best (si il salveaza in best_tour_ever)
        update_best(n_pop)

        # 3. Genereaza noua populatie (cu Elitism Strict index 0 + Inversion Mutation)
        generate_next_generation(n_pop, mutation_rate)

        # 4. Copiaza inapoi
        copy_next_to_current(n_pop)

        # --- VISUALIZATION (Every 10 frames) ---
        if gen % 10 == 0:
            best_dist = best_dist_ever[None]

            # Fetch best tour
            best_tour_indices = []
            for k in range(num_cities):
                best_tour_indices.append(best_tour_ever[k])

            display = np.zeros((height, width, 3), dtype=np.uint8)

            # Deseneaza traseul
            for k in range(num_cities):
                idx1 = best_tour_indices[k]
                idx2 = best_tour_indices[(k + 1) % num_cities]
                cv2.line(display, screen_coords[idx1], screen_coords[idx2], (0, 255, 0), 2)

            # Deseneaza orasele
            for (sx, sy) in screen_coords:
                cv2.circle(display, (sx, sy), 5, (0, 0, 255), -1)

            info = f"Gen: {gen} | Dist: {int(best_dist)}"
            cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(display, "Using Inversion Mutation + Elitism", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1)

            cv2.imshow("Taichi High-Perf GA", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    print(f"Final Best Distance: {best_dist_ever[None]}")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    solve_berlin52_taichi(n_pop=9999, generations=15000)