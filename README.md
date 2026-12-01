# Logic vs Bookmaker

**PL:** Czy można przewidzieć wynik meczu piłkarskiego (Premier League) lepiej niż bukmacher?  
**RU:** Можно ли предсказать исход футбольного матча (Premier League) лучше, чем букмекер?  
**EN:** Can we predict the outcome of a football match (Premier League) better than a bookmaker?

[Polski](#polski) · [Русский](#русский) · [English](#english)

---

## Polski

**Autorzy:** Vladyslav Solonskyi, Maksym Bezpalyi

### Struktura projektu

Cały potok przetwarzania — od pobrania i oczyszczenia danych, przez inżynierię cech i klasteryzację, aż po trenowanie i ocenę modeli — znajduje się w jednym odtwarzalnym notatniku Jupyter [`logic_vs_bookmaker.ipynb`](logic_vs_bookmaker.ipynb):

```
logic vs bookmaker/
├── data/
│   ├── epl_raw.csv               surowe dane (football-data.co.uk)
│   ├── matches.csv               etap 1: oczyszczone mecze
│   ├── features.csv              etap 2: cechy + prawdopodobieństwa Bet365 + podział
│   ├── team_season_clusters.csv  etap 3: klaster każdej drużyny w każdym sezonie
│   └── model_dataset.csv         finalna tabela do modelowania (etap 2 + etap 3)
├── figures/
│   ├── 01_choose_k.png           dobór liczby klastrów (metoda łokcia i sylwetka)
│   ├── 02_clusters_pca.png       rzutowanie klastrów na płaszczyznę PCA
│   ├── 03_cluster_profiles.png   mapa ciepła ustandaryzowanych centroidów klastrów
│   ├── 04_model_comparison.png   porównanie Log Loss i Accuracy modeli z Bet365
│   ├── 05_elo_vs_bookmaker.png   korelacja rankingu Elo z prawdopodobieństwem Bet365
│   └── 06_confusion_matrix.png   macierze pomyłek najlepszego modelu i Bet365 na zbiorze test
├── logic_vs_bookmaker.ipynb      jednolity notatnik obejmujący wszystkie etapy i wyniki
├── presentation.pdf              prezentacja projektu (9 slajdów, 16:9)
├── requirements.txt
└── README.md
```

### Uruchomienie

```bash
pip install -r requirements.txt
jupyter notebook logic_vs_bookmaker.ipynb
```

Notatnik można uruchomić od góry do dołu (`Run All`). Jeśli plik `data/epl_raw.csv` jest już zapisany lokalnie, zostanie wczytany bezpośrednio; w przeciwnym razie dane zostaną pobrane automatycznie z serwisu `football-data.co.uk`.

### Dane

- 10 sezonów angielskiej Premier League (`2016/17 – 2025/26`), **3800 meczów**, 20 drużyn w sezonie.
- Źródło: [football-data.co.uk](https://www.football-data.co.uk/englandm.php) (liga `E0`).
- Dla każdego meczu: drużyny, gole, wynik, strzały, strzały celne, rzuty rożne, kartki oraz kursy bukmachera **Bet365**.
- Wynik meczu (`result`): `H` — wygrana gospodarzy (44,6%), `A` — wygrana gości (32,1%), `D` — remis (23,2%).
- Braki danych: 0, duplikaty: 0.

### Etapy w notatniku

1. **Przygotowanie danych:** ujednolicenie nazw kolumn, kontrola jakości (braki, duplikaty, poprawność kursów > 1), sortowanie chronologiczne i nadanie `match_id`.
2. **Inżynieria cech (bez wycieku danych — *data leakage*):**
   - *Forma drużyny* z ostatnich 5 meczów (`shift(1)`, minimum 3 mecze): gole, strzały celne oraz punkty (gospodarze, goście i różnica `diff_form_*`).
   - *Ranking Elo*: start `1500` (beniaminkowie `1450`), `K = 20`, premia własnego boiska `+65`, mnożnik za różnicę bramek `G`, powrót o 25% do średniej `1500` między sezonami. Korelacja `elo_expected_home` z prawdopodobieństwem Bet365 wynosi **0,925**.
   - *Prawdopodobieństwa Bet365* (punkt odniesienia, średnia marża 4,68%) oraz ścisły podział czasowy: `train` (`2016/17–2022/23`, 2660 meczów), `valid` (`2023/24`, 380 meczów), `test` (`2024/25–2025/26`, 760 meczów).
3. **Klasteryzacja (K-means):**
   - 200 profili „drużyna × sezon” (10 uśrednionych statystyk meczowych); standaryzacja i K-means dopasowane **wyłącznie na `train`**.
   - Wybrano **`k = 4`** (metoda łokcia + wskaźnik sylwetki): `Dominant` (30), `Strong` (48), `Mid-table` (71), `Struggling` (51). Pierwsza składowa PCA wyjaśnia 68% wariancji — klastry dzielą drużyny przede wszystkim według siły sportowej.
   - Do zbioru modelowego dołączany jest klaster z **poprzedniego** sezonu (`-1` = `Promoted / unknown`), co wyklucza wyciek informacji z przyszłości.
4. **Modelowanie i porównanie (Regresja logistyczna i MLP):**
   - Po odrzuceniu 71 początkowych spotkań z niepełną formą pozostaje **3729 meczów** (`train`: 2595, `valid`: 377, `test`: 757).
   - Porównano dwa zestawy cech: **Set A** (6 cech numerycznych: `elo_diff` + 5 różnic formy) oraz **Set B** (Set A + 10 zakodowanych metodą *one-hot* kolumn klastrów z poprzedniego sezonu).

### Wyniki

| Model | Valid Log Loss | Valid Accuracy | Test Log Loss | Test Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression (bez klastrów, Set A) | 0.9253 | 58.1% | 1.0119 | 51.3% |
| Logistic Regression (z klastrami, Set B) | 0.9266 | 58.4% | **1.0106** | 51.3% |
| MLP (bez klastrów, Set A) | **0.9239** | 58.1% | 1.0157 | 50.9% |
| MLP (z klastrami, Set B) | 0.9500 | 57.6% | 1.0276 | **51.4%** |
| **Bet365 Bookmaker (benchmark)** | **0.9132** | **59.4%** | **0.9963** | **51.4%** |
| Zawsze gospodarze (baseline) | — | 45.9% | — | 41.7% |

**Główny wniosek:** oba modele zbliżyły się bardzo blisko do Bet365 (różnica ok. `0,011` Log Loss na walidacji i ok. `0,014` na teście), ale nie pokonały bukmachera. Dodanie klastrów z poprzedniego sezonu nie przyniosło istotnego zysku, ponieważ aktualny ranking Elo i forma z ostatnich 5 meczów niosą bardziej bieżącą informację o sile drużyn, a w sieci MLP dodatkowe cechy zwiększyły przeuczenie.

---

## Русский

### Структура проекта

Весь пайплайн — от загрузки и очистки данных до кластеризации и оценки моделей — собран в одном воспроизводимом Jupyter-ноутбуке [`logic_vs_bookmaker.ipynb`](logic_vs_bookmaker.ipynb):

```
logic vs bookmaker/
├── data/
│   ├── epl_raw.csv               исходные данные (football-data.co.uk)
│   ├── matches.csv               этап 1: очищенные матчи
│   ├── features.csv              этап 2: признаки + вероятности Bet365 + разделение
│   ├── team_season_clusters.csv  этап 3: кластер каждой команды в каждом сезоне
│   └── model_dataset.csv         итоговая таблица для моделей (этап 2 + этап 3)
├── figures/
│   ├── 01_choose_k.png           выбор числа кластеров (метод локтя и силуэт)
│   ├── 02_clusters_pca.png       проекция кластеров на плоскость PCA
│   ├── 03_cluster_profiles.png   тепловая карта центров кластеров
│   ├── 04_model_comparison.png   сравнение Log Loss и Accuracy моделей с Bet365
│   ├── 05_elo_vs_bookmaker.png   корреляция рейтинга Elo с вероятностью Bet365
│   └── 06_confusion_matrix.png   матрицы ошибок лучшей модели и Bet365 на test
├── logic_vs_bookmaker.ipynb      единый ноутбук со всеми этапами и результатами
├── presentation.pdf              презентация проекта (9 слайдов, 16:9)
├── requirements.txt
└── README.md
```

### Запуск

```bash
pip install -r requirements.txt
jupyter notebook logic_vs_bookmaker.ipynb
```

Ноутбук можно запускать сверху вниз (`Run All`). Если `data/epl_raw.csv` уже есть локально, он загружается напрямую; при его отсутствии данные автоматически скачиваются с `football-data.co.uk`.

### Данные

- 10 сезонов Premier League (`2016/17 – 2025/26`), **3800 матчей**, 20 команд в сезоне.
- Источник: [football-data.co.uk](https://www.football-data.co.uk/englandm.php) (лига `E0`).
- Для каждого матча: команды, голы, итог, удары, удары в створ, угловые, карточки и коэффициенты **Bet365**.
- Итог матча (`result`): `H` — победа хозяев (44.6%), `A` — победа гостей (32.1%), `D` — ничья (23.2%).
- Пропусков: 0, дубликатов: 0.

### Этапы в ноутбуке

1. **Подготовка данных:** переименование колонок, проверка целостности (пропуски, дубликаты, корректность коэффициентов > 1), сортировка по дате и присвоение `match_id`.
2. **Инженерия признаков (без утечки данных):**
   - *Форма команды* за последние 5 матчей (`shift(1)`, минимум 3 матча): голы, удары в створ и очки (хозяева, гости, разница `diff_form_*`).
   - *Рейтинг Elo*: старт `1500` (новички `1450`), `K = 20`, бонус домашнего поля `+65`, множитель разницы голов `G`, возврат к 1500 на 25% между сезонами. Корреляция `elo_expected_home` с вероятностью Bet365 — **0.925**.
   - *Вероятности Bet365* (эталон, средняя маржа 4.68%) и строгое разделение по времени: `train` (`2016/17–2022/23`, 2660 матчей), `valid` (`2023/24`, 380 матчей), `test` (`2024/25–2025/26`, 760 матчей).
3. **Кластеризация (K-means):**
   - 200 профилей «команда × сезон» (10 средних статистик за матч), стандартизация и K-means обучены **только на `train`**.
   - Выбрано **`k = 4`** (метод локтя + силуэт): `Dominant` (30), `Strong` (48), `Mid-table` (71), `Struggling` (51). Первая компонента PCA объясняет 68% дисперсии — кластеры разделяют команды прежде всего по силе.
   - В датасет добавляется кластер **прошлого** сезона (`-1` = `Promoted / unknown`), чтобы исключить утечку будущего.
4. **Моделирование и финальное сравнение (логистическая регрессия и MLP):**
   - После удаления 71 раннего матча без формы остаётся **3729 матчей** (`train`: 2595, `valid`: 377, `test`: 757).
   - Сравниваются два набора признаков: **Set A** (6 числовых признаков: `elo_diff` + 5 разниц формы) и **Set B** (Set A + 10 one-hot колонок кластеров прошлого сезона).

### Результаты

| Модель | Valid Log Loss | Valid Accuracy | Test Log Loss | Test Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression (без кластеров, Set A) | 0.9253 | 58.1% | 1.0119 | 51.3% |
| Logistic Regression (с кластерами, Set B) | 0.9266 | 58.4% | **1.0106** | 51.3% |
| MLP (без кластеров, Set A) | **0.9239** | 58.1% | 1.0157 | 50.9% |
| MLP (с кластерами, Set B) | 0.9500 | 57.6% | 1.0276 | **51.4%** |
| **Bet365 Bookmaker (эталон)** | **0.9132** | **59.4%** | **0.9963** | **51.4%** |
| Всегда хозяева (baseline) | — | 45.9% | — | 41.7% |

**Главный вывод:** обе модели подходят очень близко к Bet365 (разница по log loss ~`0.011` на валидации и ~`0.014` на тесте), но не обыгрывают букмекера. Добавление кластеров прошлого сезона практически не улучшает качество, так как рейтинг Elo и свежая форма уже содержат более актуальную информацию о силе команд, а для MLP дополнительные признаки усиливают переобучение.

---

## English

### Project Structure

The entire pipeline — from data loading and cleaning to clustering, modeling, and evaluation — lives in one reproducible Jupyter notebook: [`logic_vs_bookmaker.ipynb`](logic_vs_bookmaker.ipynb).

```
logic vs bookmaker/
├── data/
│   ├── epl_raw.csv               raw data (football-data.co.uk)
│   ├── matches.csv               stage 1: cleaned matches
│   ├── features.csv              stage 2: features + Bet365 probabilities + split
│   ├── team_season_clusters.csv  stage 3: cluster of every team in every season
│   └── model_dataset.csv         final modelling table (stage 2 + stage 3)
├── figures/
│   ├── 01_choose_k.png           elbow method & silhouette score
│   ├── 02_clusters_pca.png       2D PCA projection of team clusters
│   ├── 03_cluster_profiles.png   heatmap of standardized cluster centers
│   ├── 04_model_comparison.png   model vs Bet365 Log Loss & Accuracy comparison
│   ├── 05_elo_vs_bookmaker.png   pre-match Elo vs Bet365 home probability
│   └── 06_confusion_matrix.png   test-set confusion matrices (LogReg vs Bet365)
├── logic_vs_bookmaker.ipynb      unified notebook covering all stages
├── presentation.pdf              project presentation (9 slides, 16:9)
├── requirements.txt
└── README.md
```

### How to Run

```bash
pip install -r requirements.txt
jupyter notebook logic_vs_bookmaker.ipynb
```

Run all cells top-to-bottom (`Run All`). If `data/epl_raw.csv` already exists locally it is loaded directly; otherwise it is downloaded automatically from `football-data.co.uk`.

### Summary of Results

Evaluated on 3,729 valid-form Premier League matches (`train`: 2,595, `valid`: 377, `test`: 757) with zero data leakage:

| Model | Valid Log Loss | Valid Accuracy | Test Log Loss | Test Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression (Set A: no clusters) | 0.9253 | 58.1% | 1.0119 | 51.3% |
| Logistic Regression (Set B: with clusters) | 0.9266 | 58.4% | **1.0106** | 51.3% |
| MLP (Set A: no clusters) | **0.9239** | 58.1% | 1.0157 | 50.9% |
| MLP (Set B: with clusters) | 0.9500 | 57.6% | 1.0276 | **51.4%** |
| **Bet365 Bookmaker (Benchmark)** | **0.9132** | **59.4%** | **0.9963** | **51.4%** |
| Always Home (Baseline) | — | 45.9% | — | 41.7% |

Both models come remarkably close to Bet365 (~`0.011` log loss gap on validation and ~`0.014` on test) without beating the bookmaker. Adding previous-season clusters offers little to no gain because current Elo ratings and 5-match rolling form already capture up-to-date team strength, while extra one-hot dimensions increase overfitting in MLP.
