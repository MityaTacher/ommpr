import numpy as np
import matplotlib.pyplot as plt
import os


def main():
    # Создаем папку для результатов
    os.makedirs('output', exist_ok=True)

    # 1. Ввод номера варианта
    try:
        variant_input = input("Введите номер варианта [1 ... 30]: ")
        n = int(variant_input)
    except ValueError:
        print("Ошибка: введите целое число.")
        return

    # Ограничения согласно методичке
    if n <= 0: n = 1
    if n > 30: n = 30

    print(f"\nВыполняется полный расчет по заданию 1.4.2 для варианта №{n}...")

    # --- ПУНКТ 1: Получение исходных матриц A и B (стр. 10) ---
    Aish = np.array([
        [3, 4, 3, 8, 9],
        [5, 2, 1, 4, 3],
        [4, 9, 4, 6, 7],
        [3, 4, 11, 5, 4],
        [8, 9, 8, 7, 1]
    ], dtype=float)
    Bish = np.array([[61], [43], [79], [87], [58]], dtype=float)

    A = Aish + (2 * n - 1)
    B = Bish + (9 * n - 4)

    # --- ПУНКТ 2: Транспонирование ---
    At = A.T
    Bt = B.T  # Вектор-строка (1x5)

    # --- ПУНКТ 3: Обратная матрица и проверка ---
    A_inv = np.linalg.inv(A)
    provA = A @ A_inv  # Должна быть единичной матрицей

    # --- ПУНКТ 4: Проверка на ортогональность ---
    # Матрица ортогональна, если A^T = A^-1. Проверяем разность.
    Eort = At - A_inv

    # --- ПУНКТ 5: Матрица нормированных коэффициентов C (стр. 11, 13) ---
    # C формируется на основе Bt
    C = (Bt - np.min(Bt)) / (np.max(Bt) - np.min(Bt))  # Вектор-строка (1x5)

    # --- ПУНКТ 6: Умножение матриц [C*B] и [B*C] ---
    Fcb = C @ B  # Результат 1х1 (скаляр)
    Fbc = B @ C  # Результат 5х5 (матрица)

    # --- ПУНКТ 7: Определители [B*C] и A ---
    det_Fbc = np.linalg.det(Fbc)
    det_A = np.linalg.det(A)

    # --- ПУНКТ 8: Главные (угловые) миноры матрицы A ---
    # Угловой минор k-го порядка — это определитель субматрицы k x k в верхнем левом углу
    minors_A = []
    for k in range(1, 6):
        sub_matrix = A[:k, :k]
        minors_A.append(np.linalg.det(sub_matrix))

    # --- ПУНКТ 9-10: Решение СЛАУ Ax = B ---
    # Метод Гаусса
    X_gauss = np.linalg.solve(A, B)
    # Метод обратной матрицы
    X_inv_method = A_inv @ B

    # --- СОХРАНЕНИЕ ОТЧЕТА В ФАЙЛ ---
    txt_path = os.path.join('output', f'Lab1_FullReport_var{n}.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"ПОЛНЫЙ ОТЧЕТ ПО ЛАБОРАТОРНОЙ РАБОТЕ №1 (Вариант {n})\n")
        f.write("=" * 60 + "\n")
        f.write(f"1. Исходная матрица A:\n{A}\n\n")
        f.write(f"   Исходная матрица B:\n{B}\n\n")
        f.write(f"2. Транспонированная матрица A^T:\n{At}\n\n")
        f.write(f"   Транспонированная матрица B^T:\n{Bt}\n\n")
        f.write(f"3. Обратная матрица A^-1:\n{A_inv}\n\n")
        f.write(f"   Проверка (A * A^-1):\n{provA}\n\n")
        f.write(f"4. Проверка на ортогональность (A^T - A^-1):\n{Eort}\n\n")
        f.write(f"5. Матрица нормированных коэфф. C:\n{C}\n\n")
        f.write(f"6. Результат [C * B] (скаляр): {Fcb[0, 0]:.4f}\n\n")
        f.write(f"   Результат [B * C] (матрица 5x5):\n{Fbc}\n\n")
        f.write(f"7. Определитель A: {det_A:.4f}\n")
        f.write(f"   Определитель B*C: {det_Fbc:.4f}\n\n")
        f.write(f"8. Главные (угловые) миноры матрицы A:\n")
        for idx, m in enumerate(minors_A, 1):
            f.write(f"   Порядок {idx}: {m:.4f}\n")
        f.write(f"\n9. Решение методом Гаусса X:\n{X_gauss}\n\n")
        f.write(f"10. Решение методом обратной матрицы X:\n{X_inv_method}\n")

    # --- ПУНКТ 11-12: ГРАФИКИ ---
    plt.figure(figsize=(14, 6))

    # График 11: Аналитическая функция принадлежности (стр. 12)
    AAx = np.arange(1, 26)
    muAAx = (AAx - 1) / (AAx * (n + 39) / (n + 31))

    plt.subplot(1, 2, 1)
    plt.plot(AAx, muAAx, 'b-s', linewidth=1.5, label=r'$\mu(AAx)$')
    plt.title(f"Функция принадлежности (Вар {n})")
    plt.xlabel("Аргумент AAx")
    plt.ylabel("Значение mu")
    plt.grid(True, linestyle='--')
    plt.legend()

    # График 12: Целевая функция (стр. 14)
    # Расчет параметров k и w
    k_val = round(((32 - n) / (41 - n)) * n)
    w_val = round((n - k_val + 6) / (n + 1))
    t = np.linspace(-4 * np.pi, 3 * np.pi, 1000)

    V1 = k_val * np.cos(w_val * t) + (n / (n + 3)) * np.cos(3 * w_val * t)
    V2 = (k_val / 2) + w_val * t - 1

    plt.subplot(1, 2, 2)
    plt.plot(t, V1, 'r-', label='V1 (Нелинейная)')
    plt.plot(t, V2, 'g--', label='V2 (Линейная)')

    # Визуальное решение (поиск min/max согласно варианту)
    # Для нечетных - MIN, для четных - MAX
    if n % 2 != 0:
        f_target = np.minimum(V1, V2)
        plt.plot(t, f_target, 'k', linewidth=2, label='F(t) = MIN(V1,V2)')
    else:
        f_target = np.maximum(V1, V2)
        plt.plot(t, f_target, 'k', linewidth=2, label='F(t) = MAX(V1,V2)')

    plt.title(f"Решение целевой функции (k={k_val}, w={w_val})")
    plt.xlabel("t")
    plt.grid(True, alpha=0.3)
    plt.legend()

    img_path = os.path.join('output', f'Lab1_Plot_var{n}.png')
    plt.savefig(img_path, dpi=200)

    print(f"Готово! Все данные сохранены в папку 'output':")
    print(f"- Текстовый отчет со всеми матрицами и минорами.")
    print(f"- Графики (принадлежность и целевая функция).")

    plt.show()


if __name__ == "__main__":
    main()