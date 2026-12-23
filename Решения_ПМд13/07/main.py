from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

BASE = Path(__file__).resolve().parent
CSV = BASE / "data.csv"
THRESHOLD = 50
NEW_STUDENT = (87, 10, 10)

def main():
    print("=" * 65)
    print("ПРАКТИЧЕСКИЙ БИЛЕТ №07")
    print("=" * 65)

    # 1. Загрузка и подготовка данных
    df = pd.read_csv(CSV)
    print("\n1. ПОДГОТОВКА ДАННЫХ")
    print("\nПервые 5 строк исходных данных:")
    print(df.head())
    print("\nТипы столбцов:")
    print(df.dtypes)
    print("\nПропуски по столбцам до обработки:")
    print(df.isna().sum())
    print("\nКоличество полных повторов:", df.duplicated().sum())

    df = df.drop_duplicates().copy()
    homework_mean = df["homework"].mean()
    df["homework"] = df["homework"].fillna(homework_mean)
    print("\nПосле удаления повторов и заполнения homework средним:")
    print("Строк:", len(df))
    print("Пропуски:")
    print(df.isna().sum())
    print("Полные повторы:", df.duplicated().sum())
    print(f"Среднее homework, использованное для заполнения: {homework_mean:.2f}")

    # 2. Описательный анализ
    print("\n2. АНАЛИЗ ДАННЫХ")
    mean_att = df["attendance"].mean()
    max_hours = df["study_hours"].max()
    passed_count = int((df["passed"] == 1).sum())
    passed_pct = passed_count / len(df) * 100
    low = df.loc[df["attendance"] < THRESHOLD, "student_id"].tolist()
    print(f"Средняя посещаемость: {mean_att:.2f}%")
    print(f"Максимум часов подготовки: {max_hours:g}")
    print(f"Сдали: {passed_count} из {len(df)} ({passed_pct:.2f}%)")
    print(f"ID студентов с посещаемостью строго ниже {THRESHOLD}%: {low}")
    print(f"Количество таких студентов: {len(low)}")
    print("Вывод: этим студентам стоит предложить консультацию, поскольку низкая "
          "посещаемость означает пропуски занятий и возможные пробелы в знаниях.")

    # 3. Графики
    print("\n3. ВИЗУАЛИЗАЦИЯ")
    plt.figure(figsize=(8, 5))
    plt.hist(df["attendance"].dropna(), bins=10, edgecolor="black")
    plt.title("Распределение посещаемости студентов")
    plt.xlabel("Посещаемость, %")
    plt.ylabel("Количество студентов")
    plt.tight_layout()
    plt.savefig(BASE / "attendance_histogram.png", dpi=150)
    plt.close()

    counts = df["passed"].value_counts().reindex([0, 1], fill_value=0)
    plt.figure(figsize=(7, 5))
    bars = plt.bar(["Не сдал (0)", "Сдал (1)"], [counts[0], counts[1]])
    plt.title("Количество сдавших и не сдавших")
    plt.xlabel("Результат экзамена")
    plt.ylabel("Количество студентов")
    for bar, value in zip(bars, [counts[0], counts[1]]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 str(value), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(BASE / "exam_results.png", dpi=150)
    plt.close()
    print(f"Гистограмма: средняя посещаемость составляет {mean_att:.2f}%.")
    print(f"Столбчатая диаграмма: сдали {counts[1]}, не сдали {counts[0]}.")
    print("Графики сохранены: attendance_histogram.png, exam_results.png")

    # 4. Кластеризация и дерево решений
    print("\n4. КЛАСТЕРИЗАЦИЯ И КЛАССИФИКАЦИЯ")
    cluster_data = df[["attendance", "study_hours"]].copy()
    cluster_scaled = StandardScaler().fit_transform(cluster_data)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    df["cluster"] = kmeans.fit_predict(cluster_scaled)
    sizes = df["cluster"].value_counts().sort_index()
    means = df.groupby("cluster")["attendance"].mean()
    print("Размеры кластеров:")
    print(sizes)
    print("Средняя посещаемость по кластерам:")
    print(means.round(2))
    lowest_cluster = int(means.idxmin())
    print(f"Самая низкая средняя посещаемость в кластере {lowest_cluster}: "
          f"{means.loc[lowest_cluster]:.2f}%")

    # Для моделей используем исходную очищенную таблицу. Импутация и
    # масштабирование обучаются только на тренировочной части.
    features = ["attendance", "homework", "study_hours"]
    X = df[features]
    y = df["passed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    prep = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
    train = prep.fit_transform(X_train)
    test = prep.transform(X_test)

    tree3 = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree3.fit(train, y_train)
    print("Дерево решений глубины 3 обучено.")

    # 5. Сравнение моделей и прогноз
    print("\n5. ПРОГНОЗИРОВАНИЕ")
    tree5 = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree5.fit(train, y_train)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(train, y_train)
    models = {"tree3": tree3, "tree5": tree5, "lr": lr}
    scores = {}
    for name, model in models.items():
        pred = model.predict(test)
        scores[name] = accuracy_score(y_test, pred)
        print(f"Accuracy {name}: {scores[name]:.3f}")

    best_name = max(scores, key=scores.get)
    best = models[best_name]
    student = pd.DataFrame([NEW_STUDENT], columns=features)
    prepared_student = prep.transform(student)
    result = int(best.predict(prepared_student)[0])
    print(f"Лучшая модель: {best_name} (Accuracy={scores[best_name]:.3f})")
    print("Данные нового студента:", dict(zip(features, NEW_STUDENT)))
    print("Прогноз:", result, "—", "сдаст экзамен" if result == 1 else "не сдаст экзамен")
    print("Ориентир Accuracy >= 0.75:", "достигнут" if scores[best_name] >= 0.75 else "не достигнут")
    if result == 1:
        print("Рекомендация: сохранить текущую подготовку; консультация может быть "
              "полезна для закрепления материала.")
    else:
        print("Рекомендация: предложить дополнительную подготовку и консультацию, "
              "особенно по темам, которые вызывают затруднения.")
    print("\nВажно: Accuracy измерена на одном отложенном наборе и зависит от "
          "разбиения данных; это учебная оценка, а не гарантия результата.")

if __name__ == "__main__":
    main()
