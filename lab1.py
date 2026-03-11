import numpy as np
import matplotlib.pyplot as plt
import os


def main():
    os.makedirs('output', exist_ok=True)

    # Ввод варианта
    try:
        n = int(input("Введите номер варианта (1-30): "))
    except:
        return

    # --- РАСЧЕТ ПАРАМЕТРОВ ДЛЯ 11 И 12 ПУНКТОВ (взято из примера на стр. 12) ---
    # Эти формулы "спрятаны" внутри примера кода в методичке
    k = round(((32 - n) / (41 - n)) * n)
    w = round((n - k + 6) / (n + 1))

    print(f"Вариант {n}: параметры k = {k}, w = {w}")

    # Подготовка данных для матричной части (кратко для работы скрипта)
    Aish = np.array([[3, 4, 3, 8, 9], [5, 2, 1, 4, 3], [4, 9, 4, 6, 7], [3, 4, 11, 5, 4], [8, 9, 8, 7, 1]], dtype=float)
    A = Aish + (2 * n - 1)
    B = (np.array([[61, 43, 79, 87, 58]], dtype=float) + (9 * n - 4)).T

    # --- ПУНКТ 11: График функции принадлежности ---
    # Формула из примера Octave (стр. 12): mu = (AAx - 1) / (AAx * (n+39)/(n+31))
    AAx = np.arange(1, 26)
    muAAx = (AAx - 1) / (AAx * (n + 39) / (n + 31))

    # --- ПУНКТ 12: Графическое решение целевой функции ---
    # Интервал t от -4*pi до 3*pi (как в условии на скрине)
    t = np.linspace(-4 * np.pi, 3 * np.pi, 1000)

    # Формулы V1 и V2 со страницы 14 (пункт 12)
    V1 = k * np.cos(w * t) + (n / (n + 3)) * np.cos(3 * w * t)
    V2 = (k / 2) + (w * t) - 1

    # Логика: для нечетных MIN, для четных MAX
    if n % 2 != 0:
        F_t = np.minimum(V1, V2)
        label_f = "F(t) = MIN(V1, V2)"
    else:
        F_t = np.maximum(V1, V2)
        label_f = "F(t) = MAX(V1, V2)"

    # --- ПОСТРОЕНИЕ ГРАФИКОВ ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Рисуем 11 пункт
    ax1.plot(AAx, muAAx, 'b-o', label='$\mu(AAx)$')
    ax1.set_title(f"Пункт 11: Функция принадлежности\n(Вариант {n})")
    ax1.set_xlabel("AAx")
    ax1.set_ylabel("$\mu$")
    ax1.grid(True)
    ax1.legend()

    # Рисуем 12 пункт
    ax2.plot(t, V1, 'r--', alpha=0.6, label='$V_1(t)$')
    ax2.plot(t, V2, 'g--', alpha=0.6, label='$V_2(t)$')
    ax2.plot(t, F_t, 'k', linewidth=2, label=label_f)  # Итоговое решение жирным
    ax2.set_title(f"Пункт 12: Целевая функция\n(k={k}, w={w}, t $\in$ [-4$\pi$, 3$\pi$])")
    ax2.set_xlabel("t")
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"output/solution_v{n}.png")
    print(f"Графики 11 и 12 пунктов сохранены в 'output/solution_v{n}.png'")
    plt.show()


if __name__ == "__main__":
    main()