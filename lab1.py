import numpy as np
import matplotlib.pyplot as plt
import os


def main():
    # Создаем папку для результатов
    os.makedirs('output', exist_ok=True)

    # 1. Ввод номера варианта
    try:
        n_input = input("Введите номер варианта [1-30]: ")
        n = int(n_input)
    except ValueError:
        print("Ошибка: нужно целое число.")
        return

    if n < 1: n = 1
    if n > 30: n = 30

    # --- ИСХОДНЫЕ ДАННЫЕ (стр. 10) ---
    Aish = np.array([
        [3, 4, 3, 8, 9],
        [5, 2, 1, 4, 3],
        [4, 9, 4, 6, 7],
        [3, 4, 11, 5, 4],
        [8, 9, 8, 7, 1]
    ], dtype=float)
    Bish = np.array([[61, 43, 79, 87, 58]], dtype=float).T

    # --- 1. Получить исходные матрицы A и B ---
    A = Aish + (2 * n - 1)
    B = Bish + (9 * n - 4)

    # --- 2. Транспонировать матрицы A и B ---
    At = A.T
    Bt = B.T

    # --- 3. Обратная матрица A и проверка ---
    A_inv = np.linalg.inv(A)
    check_inv = A @ A_inv

    # --- 4. Проверка матрицы A на ортогональность (At - A_inv) ---
    ortho_check = At - A_inv

    # --- 5. Матрица нормированных коэффициентов C ---
    C = (Bt - np.min(Bt)) / (np.max(Bt) - np.min(Bt))

    # --- 6. Умножение матриц [C * B] и [B * C] ---
    CB = C @ B  # Число (1x1)
    BC = B @ C  # Матрица (5x5)

    # --- 7. Определители матриц [B * C] и A ---
    det_A = np.linalg.det(A)
    det_BC = np.linalg.det(BC)

    # --- 8. Главные (угловые) миноры матрицы A и алгебраические дополнения ---
    corner_minors = []
    for i in range(1, 6):
        corner_minors.append(np.linalg.det(A[:i, :i]))

    # Матрица алгебраических дополнений (для полноты пункта 8)
    def get_adj_matrix(mat):
        size = len(mat)
        adj = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                minor = np.delete(np.delete(mat, i, 0), j, 1)
                adj[i, j] = ((-1) ** (i + j)) * np.linalg.det(minor)
        return adj

    Algebraic_Complements = get_adj_matrix(A)

    # --- 9. Решение СЛАУ методом Гаусса ---
    X_gauss = np.linalg.solve(A, B)

    # --- 10. Решение СЛАУ методом обратной матрицы ---
    X_inv_meth = A_inv @ B

    # --- ЗАПИСЬ ПОЛНОГО ОТЧЕТА В TXT (Пункты 1-10) ---
    txt_path = os.path.join('output', f'Report_Var_{n}.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"ОТЧЕТ ПО ЛАБОРАТОРНОЙ РАБОТЕ №1\nВариант: {n}\n")
        f.write("=" * 60 + "\n")
        f.write(f"1. Матрица A:\n{A}\n\nМатрица B:\n{B}\n\n")
        f.write(f"2. Транспонированная A^T:\n{At}\n\nТранспонированная B^T:\n{Bt}\n\n")
        f.write(f"3. Обратная матрица A^-1:\n{A_inv}\n\nПроверка (A*A^-1):\n{check_inv}\n\n")
        f.write(f"4. Проверка на ортогональность (A^T - A^-1):\n{ortho_check}\n\n")
        f.write(f"5. Нормированная матрица C:\n{C}\n\n")
        f.write(f"6. Результат [C * B]: {CB[0, 0]:.4f}\n\nРезультат [B * C]:\n{BC}\n\n")
        f.write(f"7. Определитель det(A): {det_A:.4f}\nОпределитель det(BC): {det_BC:.4f}\n\n")
        f.write(f"8. Угловые миноры A (1-5 порядки):\n{corner_minors}\n\n")
        f.write(f"   Матрица алгебраических дополнений A:\n{Algebraic_Complements}\n\n")
        f.write(f"9. Решение СЛАУ (метод Гаусса) X:\n{X_gauss}\n\n")
        f.write(f"10. Решение СЛАУ (метод обратной матрицы) X:\n{X_inv_meth}\n")

    # --- 11-12. ГРАФИЧЕСКОЕ РЕШЕНИЕ ---
    # Параметры k и w (стр. 12)
    k = round(((32 - n) / (41 - n)) * n)
    w = round((n - k + 6) / (n + 1))

    # 11. Функция принадлежности (стр. 12)
    AAx = np.arange(1, 26)
    muAAx = (AAx - 1) / (AAx * (n + 39) / (n + 31))

    # 12. Целевая функция (стр. 14)
    t = np.linspace(-4 * np.pi, 3 * np.pi, 1000)
    V1 = k * np.cos(w * t) + (n / (n + 3)) * np.cos(3 * w * t)
    V2 = (k / 2) + w * t - 1

    # Логика MIN/MAX
    if n % 2 != 0:
        target_f = np.minimum(V1, V2)
        target_label = "F(t) = MIN(V1, V2)"
    else:
        target_f = np.maximum(V1, V2)
        target_label = "F(t) = MAX(V1, V2)"

    # Рисование
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(AAx, muAAx, 'b-o')
    ax1.set_title("Пункт 11: Функция принадлежности")
    ax1.grid(True)

    ax2.plot(t, V1, 'r--', alpha=0.5, label='V1(t)')
    ax2.plot(t, V2, 'g--', alpha=0.5, label='V2(t)')
    ax2.plot(t, target_f, 'k', linewidth=2, label=target_label)
    ax2.set_title(f"Пункт 12: Целевая функция (k={k}, w={w})")
    ax2.legend()
    ax2.grid(True)

    img_path = os.path.join('output', f'Plots_Var_{n}.png')
    plt.savefig(img_path)

    print(f"\n[УСПЕХ] Все 12 пунктов выполнены!")
    print(f"Текстовый отчет: {txt_path}")
    print(f"Графическое решение: {img_path}")
    plt.show()


if __name__ == "__main__":
    main()