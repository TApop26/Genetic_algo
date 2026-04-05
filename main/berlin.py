import cv2
import numpy as np
import math
import random
import os


# ==========================================
# 1. SETUP DATA (IDENTIC CU HILL CLIMBING)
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
        return np.array(coords)
    except:
        return get_berlin52_backup_coords()


def get_berlin52_backup_coords():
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
    return np.array(data)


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


def compute_distance_matrix(coords):
    N = len(coords)
    matrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                p1 = coords[i]
                p2 = coords[j]
                matrix[i][j] = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    return matrix


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def calc_total_distance(tour, dist_matrix):
    dist = 0
    N = len(tour)
    for i in range(N):
        dist += dist_matrix[tour[i]][tour[(i + 1) % N]]
    return dist


def get_neighbor_inversion(tour):
    """
    Generează un vecin inversând ordinea orașelor într-un segment.
    (Mult mai eficient pentru TSP decât simplul Swap)
    """
    new_tour = tour[:]
    N = len(tour)
    i, j = sorted(random.sample(range(N), 2))
    # Inversăm segmentul de la i la j
    new_tour[i:j + 1] = reversed(new_tour[i:j + 1])
    return new_tour


# ==========================================
# 3. VISUALIZATION
# ==========================================

def visualize(screen_coords, tour, current_temp, current_dist, best_dist):
    width, height = 800, 600
    display = np.zeros((height, width, 3), dtype=np.uint8)

    # Draw Path
    for i in range(len(tour)):
        p1 = screen_coords[tour[i]]
        p2 = screen_coords[tour[(i + 1) % len(tour)]]

        # Culoarea se schimbă de la Roșu (Fierbinte) la Albastru (Rece)
        # Temp max e aprox 1000, min e 0
        normalized_temp = min(1.0, current_temp / 500.0)
        b = int(255 * (1 - normalized_temp))
        r = int(255 * normalized_temp)
        color = (b, 100, r)

        cv2.line(display, p1, p2, color, 2)

    # Draw Nodes
    for (x, y) in screen_coords:
        cv2.circle(display, (x, y), 5, (255, 255, 255), -1)

    # Text Info
    cv2.putText(display, f"Temp: {current_temp:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display, f"Dist: {int(current_dist)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(display, f"Best: {int(best_dist)}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Simulated Annealing TSP", display)
    cv2.waitKey(1)


# ==========================================
# 4. SIMULATED ANNEALING ALGORITHM
# ==========================================

def simulated_annealing():
    FILE_PATH = r"C:\Users\TUDOR\Desktop\APS\berlin\dataset\mapa.txt"

    # Setup
    raw_coords = read_coords_from_file(FILE_PATH)
    if len(raw_coords) == 0: return

    screen_coords = scale_coords_to_screen(raw_coords)
    dist_matrix = compute_distance_matrix(raw_coords)
    N = len(raw_coords)

    # --- Parametrii SA ---
    initial_temp = 2000.0
    final_temp = 1.0
    cooling_rate = 0.995  # Cât de repede scade temperatura

    # Stare curentă
    current_solution = list(range(N))
    random.shuffle(current_solution)
    current_dist = calc_total_distance(current_solution, dist_matrix)

    # Stare "Best Ever" (Memoria comună a procesului)
    best_solution = current_solution[:]
    best_dist = current_dist

    curr_temp = initial_temp

    print("Starting Simulated Annealing...")

    while curr_temp > final_temp:
        # 1. Generăm un vecin (Inversion Mutation)
        new_solution = get_neighbor_inversion(current_solution)
        new_dist = calc_total_distance(new_solution, dist_matrix)

        # 2. Calculăm diferența de cost (Energie)
        diff = new_dist - current_dist

        # 3. Decidem dacă acceptăm noua soluție
        # Dacă e mai bună (diff < 0), o acceptăm mereu.
        # Dacă e mai proastă (diff > 0), o acceptăm cu o probabilitate P = exp(-diff / T)
        if diff < 0 or random.random() < math.exp(-diff / curr_temp):
            current_solution = new_solution
            current_dist = new_dist

            # Actualizăm recordul absolut dacă e cazul
            if current_dist < best_dist:
                best_dist = current_dist
                best_solution = current_solution[:]
                # Afișare în consolă doar la recorduri noi
                # print(f"New Record: {best_dist:.2f} (Temp: {curr_temp:.2f})")

        # 4. Răcire
        curr_temp *= cooling_rate

        # 5. Vizualizare (la fiecare câțiva pași sau mereu, depinde de viteză)
        # Vizualizăm la fiecare pas pentru fluiditate
        visualize(screen_coords, current_solution, curr_temp, current_dist, best_dist)

    print(f"Final Best Distance: {best_dist:.2f}")

    # Afișăm rezultatul final stabil
    while True:
        visualize(screen_coords, best_solution, 0, best_dist, best_dist)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    simulated_annealing()