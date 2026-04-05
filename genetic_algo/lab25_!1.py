import cv2
import numpy as np
import math
import random


# ==========================================
# 1. SETUP IMAGES
# ==========================================

def generate_ground_truth_image(width=600, height=600):
    clean_img = np.zeros((height, width, 3), dtype=np.uint8)
    white = (255, 255, 255)
    thick = 4

    # Shape 1: Triangle
    p1, p2, p3 = (475, 25), (400, 175), (550, 175)
    cv2.drawContours(clean_img, [np.array([p1, p2, p3])], 0, white, thick)

    # Shape 2: Square
    cv2.rectangle(clean_img, (50, 50), (200, 200), white, thick)

    # Shape 3: Circle
    cv2.circle(clean_img, (300, 325), 75, white, thick)

    gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (21, 21), 0)

    return clean_img, blurred


# ==========================================
# 2. GENETIC ALGORITHM HELPERS
# ==========================================

def generate_random_population(n, width, height):
    population = []
    for _ in range(n):
        x = np.random.randint(0, width)
        y = np.random.randint(0, height)
        theta = np.random.uniform(0, np.pi)
        l = np.random.randint(20, 100)
        population.append((x, y, theta, l))
    return population


def fitness(individual, target_map):
    x, y, theta, l = individual
    h, w = target_map.shape
    a, b = math.cos(theta), math.sin(theta)

    p1_x, p1_y = x - (l / 2) * a, y - (l / 2) * b
    p2_x, p2_y = x + (l / 2) * a, y + (l / 2) * b

    num_samples = int(l)
    if num_samples == 0: return 0

    x_val = np.linspace(p1_x, p2_x, num_samples).astype(int)
    y_val = np.linspace(p1_y, p2_y, num_samples).astype(int)

    valid = (x_val >= 0) & (x_val < w) & (y_val >= 0) & (y_val < h)
    if not np.any(valid): return 0

    return np.mean(target_map[y_val[valid], x_val[valid]])


def select_parent_tournament(population, scores):
    idx1 = np.random.randint(len(population))
    idx2 = np.random.randint(len(population))
    if scores[idx1] > scores[idx2]:
        return population[idx1]
    return population[idx2]


def love_crossover(p1, p2):
    return (
        p1[0] if random.random() > 0.5 else p2[0],
        p1[1] if random.random() > 0.5 else p2[1],
        p1[2] if random.random() > 0.5 else p2[2],
        p1[3] if random.random() > 0.5 else p2[3]
    )


def mutate(ind, w, h):
    x, y, t, l = ind
    if random.random() < 0.2: x = np.clip(x + np.random.randint(-15, 15), 0, w)
    if random.random() < 0.2: y = np.clip(y + np.random.randint(-15, 15), 0, h)
    if random.random() < 0.2: t += np.random.uniform(-0.15, 0.15)
    if random.random() < 0.2: l = max(10, l + np.random.randint(-10, 10))
    return (x, y, t, l)


# ==========================================
# 3. VISUALIZATION ENGINE
# ==========================================

def visualize_state(bg_img, population, color, title_text, wait_ms=10):
    display = bg_img.copy()

    # Draw population
    for (x, y, theta, l) in population:
        a, b = math.cos(theta), math.sin(theta)
        p1 = (int(x - (l / 2) * a), int(y - (l / 2) * b))
        p2 = (int(x + (l / 2) * a), int(y + (l / 2) * b))
        cv2.line(display, p1, p2, color, 1)

    # Draw UI
    cv2.rectangle(display, (0, 0), (600, 50), (0, 0, 0), -1)
    cv2.putText(display, title_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Evolution Lifecycle", display)
    cv2.waitKey(wait_ms)


# ==========================================
# 4. MAIN EVOLUTION LOGIC
# ==========================================

def evolve_shape(target_map, display_bg, width, height, n_pop=100, generations=20):
    # 1. INITIAL RANDOM POPULATION
    population = generate_random_population(n_pop, width, height)

    # SLOWDOWN: Wait 2000ms (2 seconds) to see the start
    visualize_state(display_bg, population, (0, 0, 255), "1. Random Start", wait_ms=2000)

    for gen in range(generations):
        scores = [fitness(ind, target_map) for ind in population]

        # 2. POPULATION DOUBLES (Birth)
        children = []
        for _ in range(n_pop):
            p1 = select_parent_tournament(population, scores)
            p2 = select_parent_tournament(population, scores)
            child = love_crossover(p1, p2)
            children.append(child)

        double_population = population + children

        # SLOWDOWN: Wait 800ms
        visualize_state(display_bg, double_population, (0, 255, 255),
                        f"Gen {gen}: 2. Double (Pop: {len(double_population)})", wait_ms=800)

        # 3. MUTATION
        mutated_population = []
        mutated_population.extend(population)  # Parents stay safe
        mutated_population.extend([mutate(c, width, height) for c in children])  # Children mutate

        # SLOWDOWN: Wait 800ms
        visualize_state(display_bg, mutated_population, (255, 0, 255), f"Gen {gen}: 3. Mutation", wait_ms=800)

        # 4. SELECTION (Death)
        all_scores = [fitness(ind, target_map) for ind in mutated_population]
        zipped = sorted(zip(mutated_population, all_scores), key=lambda x: x[1], reverse=True)
        survivors = [z[0] for z in zipped[:n_pop]]
        population = survivors

        # SLOWDOWN: Wait 800ms
        visualize_state(display_bg, population, (0, 255, 0), f"Gen {gen}: 4. Survivors (Pop: {len(population)})",
                        wait_ms=800)

    final_scores = [fitness(ind, target_map) for ind in population]
    good_lines = [p for p, s in zip(population, final_scores) if s > 60]
    return good_lines


def main():
    w, h = 600, 600
    clean_display, ai_brain_map = generate_ground_truth_image(w, h)
    final_result_img = clean_display.copy()

    print("Press any key to start...")
    cv2.imshow("Evolution Lifecycle", final_result_img)
    cv2.waitKey(0)

    for i in range(3):
        # Run visual lifecycle
        found_lines = evolve_shape(ai_brain_map, final_result_img, w, h, n_pop=10000, generations=10)

        if found_lines:
            # Draw found lines permanently
            for (x, y, theta, l) in found_lines:
                a, b = math.cos(theta), math.sin(theta)
                p1 = (int(x - (l / 2) * a), int(y - (l / 2) * b))
                p2 = (int(x + (l / 2) * a), int(y + (l / 2) * b))
                cv2.line(final_result_img, p1, p2, (0, 255, 0), 2)

                # Erase from AI brain
                cv2.line(ai_brain_map, p1, p2, 0, 25)
                cv2.circle(ai_brain_map, (int(x), int(y)), 20, 0, -1)
        else:
            print("Evolution failed to converge.")

    cv2.putText(final_result_img, "DONE! Press key to exit.", (10, 550), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255),
                2)
    cv2.imshow("Evolution Lifecycle", final_result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
