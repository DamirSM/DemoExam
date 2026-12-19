# Модуль А • Работа по порядку

Открой свой отчёт. Копируй по одному блоку сверху вниз. Каждая рамка — одна ячейка Code. Выводы пиши под результатом в Markdown. Перед запуском меняй строки с ✎ в разделах 1 и 4. Остальные блоки для обычной таблицы можно запускать подряд, даже если пропусков и повторов нет.

[Загрузка](#load) · [Первый анализ](#look) · [Дубликаты](#repeat) · [Настройки](#choice) · [Разбиение](#split) · [Графики](#plot) · [Пропуски](#missing) · [Категории](#encode) · [Архив](#save)

Если в своём ноутбуке ты уже дошёл до `data.duplicated().sum()`, выполни импорты из раздела 1, затем продолжай со второго блока раздела 3. Таблица должна называться `data`. Весь путь подходит для одной таблицы с независимыми строками. Если train и test уже выданы, данные упорядочены по времени или есть несколько наблюдений одного пациента, разделение нужно адаптировать.

<a id="load"></a>

## 1. Инициализация проекта

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:,.2f}'.format)
```

**✎ 1 из 2. Загрузка.** Впиши путь к файлу. Между названиями в первой строке CSV стоит запятая — ставь `sep=','`, точка с запятой — `sep=';'`. Для Excel замени первую строку на `data = pd.read_excel('file.xlsx')`.

*После запуска.* Если все названия оказались в одной колонке, исправь разделитель и повтори ячейку.

```python
# ✎ 1. Файл и разделитель
data = pd.read_csv('file.csv', sep=',')
data.columns = data.columns.str.strip()
data.head(10)
```

Дополнительно · [Чтение CSV и вывод таблицы](https://github.com/DamirSM/DemoExam/blob/main/Classification/Ex2/Lab1_%D0%A1lass_.ipynb) → Ctrl + F → `display.max_columns`.

<a id="look"></a>

## 2. Исследование исходных данных

```python
data.shape
```

```python
data.info()
```

```python
data.describe()
```

```python
data.isna().sum()
```

```python
data[data.isna().any(axis=1)].head(10)
```

*Что написать.* Укажи размер таблицы, названия полей с пропусками и подозрительные значения. В info число non-null означает, сколько ячеек заполнено. В isna().sum() сразу показано, сколько пустых. Если везде 0, напиши «Пропуски не обнаружены». В describe смотри min, 50% (медиану) и max. Текстовые столбцы могут отсутствовать в этой сводке.

Дополнительно · [Первичный анализ](https://github.com/DamirSM/DemoExam/blob/main/Regression/Ex2/dataset_regress.ipynb) → Ctrl + F → `data.describe()`.

<a id="repeat"></a>

## 3. Проверка дубликатов

```python
data.duplicated().sum()
```

```python
data[data.duplicated(keep=False)].head(10)
```

*Что написать.* При 0 оставь повторы без изменений. При 1 видны две копии, из них одна лишняя, если это одно и то же событие. Проверь смысл строки. Повторные замеры могут быть самостоятельными наблюдениями.

Дополнительно · [Проверка повторов](https://github.com/DamirSM/DemoExam/blob/main/Classification/Ex2/Lab1_%D0%A1lass_.ipynb) → Ctrl + F → `duplicated().sum()`.

<a id="choice"></a>

## 4. Выбор признаков и исправление ошибок

```python
data.columns.tolist()
```

**✎ 2 из 2. Выбор по заданию.** Скопируй точные имена из результата выше. Укажи цель обязательно. Остальные строки меняй, только если подходят. Список из двух полей записывается так — `['поле1', 'поле2']`.

| Что увидел | Что поставить |
|---|---|
| Просят предсказать величину | `classification = False` |
| Просят определить класс, включая «да / нет» | `classification = True` |
| Служебные номера или подсказки, неизвестные при прогнозе | Перечисли в `drop_cols`. Не включай сюда цель |
| Подтверждённое повторное внесение записей | `remove_duplicates = True` |
| Числа, для которых минус невозможен | Перечисли в `nonnegative`. Температуру в °C сюда не добавляй |
| Категории записаны числами | Перечисли в `category_codes`. Обычные текстовые категории определятся сами |

*В отчёт.* По описанию задания составь таблицу «поле / смысл и единицы / роль». Объясни, какие поля исключаешь и почему.

```python
# ✎ 2. Решения по данным
target = 'ИМЯ_ЦЕЛИ'
classification = False   # True, если предсказываем класс
drop_cols = []           # служебные поля
remove_duplicates = False  # True, если повтор ошибочный
nonnegative = []         # поля, в которых минус невозможен
category_codes = []      # категории, записанные числами
```

```python
assert target in data.columns, 'Скопируй имя цели из списка столбцов'
assert target not in drop_cols + nonnegative + category_codes, 'Проверь списки входных полей'
clean = data.copy()
if remove_duplicates:
    clean = clean.drop_duplicates()
clean.shape
```

*Если список nonnegative пуст, проверка ниже просто покажет пустую таблицу. Все блоки можно выполнять по порядку.*

```python
bad = clean[nonnegative] < 0
clean[bad.any(axis=1)].head()
```

*Если строки найдены, убедись, что минус действительно невозможен. Следующая ячейка заменяет такие значения пропусками.*

```python
for col in nonnegative:
    clean.loc[clean[col] < 0, col] = float('nan')

clean.isna().sum()
```

*Если пропуск в цели, не подставляй среднее. Записи без известного ответа останутся в without_target. Если таких нет, размер таблицы сохранится.*

```python
without_target = clean[clean[target].isna()]
clean = clean.dropna(subset=[target]).copy()
print('С ответом', len(clean), 'Без ответа', len(without_target))
```

*Что написать.* Сколько строк было и осталось? Если количество изменилось, укажи причину. Если нет, так и напиши.

<a id="split"></a>

## 5. Разделение на обучающую и тестовую выборки

*Проверь условие.* Для независимых записей без заданной пропорции здесь взято 80/20. Если в задании указаны доля теста и seed, замени их в этом разделе. При классификации сохраняем пропорции классов. Для этого в каждом классе нужно хотя бы два примера и в каждой части должно хватать мест для всех классов.

```python
X = clean.drop(columns=[target] + drop_cols)
y = clean[target]
if classification:
    print(y.value_counts())
```

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y if classification else None
)
print('Обучение', X_train.shape, 'Тест', X_test.shape)
```

*Что написать.* Укажи количество строк в каждой части и почему выбрал такое разбиение. X — входные столбцы, y — ответы.

Дополнительно · [Повторные измерения одного объекта](https://github.com/DamirSM/DemoExam/blob/main/S_ModuleB/B_classification.ipynb) → Ctrl + F → `GroupShuffleSplit`.

<a id="plot"></a>

## 6. Исследование основных параметров

*Сверь два списка с описанием полей. Если числовой код класса попал в числа, добавь его в category_codes в разделе 4 и повтори с раздела 4. Если число прочитано текстом, сначала проверь исходный формат.*

```python
num = X_train.select_dtypes(include='number').columns.tolist()
num = [col for col in num if col not in category_codes]
cat = [col for col in X_train if col not in num]
print('Числовые', num)
print('Категориальные', cat)
```

```python
if num:
    X_train[num[:6]].hist(bins=12, figsize=(9, 4))
    plt.tight_layout()
    plt.show()
```

```python
for col in num[:6]:
    X_train.boxplot(column=col, vert=False, figsize=(7, 1.6))
    plt.show()
```

*Графики показаны для первых шести числовых полей. Подсчёт ниже охватывает все числовые поля. Если их нет, переход к заполнению безопасен.*

```python
q1 = X_train[num].quantile(0.25)
q3 = X_train[num].quantile(0.75)
iqr = q3 - q1
```

```python
outliers = (X_train[num] < q1 - 1.5 * iqr) | (X_train[num] > q3 + 1.5 * iqr)
outliers.sum()
```

```python
X_train[outliers.any(axis=1)].head(10)
```

*Что написать.* Если все счётчики равны 0, укажи, что IQR не выделил наблюдений. Если есть строки, оцени их по смыслу. Объясни, почему сохраняешь или исправляешь их. Само превышение границы не доказывает ошибку.

Дополнительно · [IQR и Z-score](https://github.com/DamirSM/DemoExam/blob/main/Templates/outlier_detection.ipynb) → Ctrl + F → `mask_iqr`.

<a id="missing"></a>

## 7. Обработка пропущенных значений

```python
pd.DataFrame({'Обучение': X_train.isna().sum(), 'Тест': X_test.isna().sum()})
```

*При нулях следующие блоки ничего не заполнят. При пропусках в числах используем медиану train, в категориях — отдельное обозначение. Если числовой столбец целиком пуст в train, вернись к разделу 4 и проверь, можно ли исключить его через drop_cols.*

```python
train = X_train.copy()
test = X_test.copy()
medians = train[num].median()
medians
```

```python
train[num] = train[num].fillna(medians)
test[num] = test[num].fillna(medians)
```

```python
for col in cat:
    train[col] = train[col].astype('string').fillna('Unknown')
    test[col] = test[col].astype('string').fillna('Unknown')
```

```python
print('Осталось пропусков', train.isna().sum().sum(), test.isna().sum().sum())
```

*Что написать.* Два нуля означают, что в обеих частях пропусков нет. При других числах найди проблемные поля через train.isna().sum() и test.isna().sum().

Дополнительно · [Заполнение медианой](https://github.com/DamirSM/DemoExam/blob/main/S_ModuleB/B_regression.ipynb) → Ctrl + F → `SimpleImputer(strategy=`.

<a id="encode"></a>

## 8. Преобразование категориальных признаков

*Если список cat пуст, блок оставит данные без изменений. Для категорий без порядка получатся столбцы с 0 и 1. Не применяй такой подход к свободному тексту или уникальным номерам.*

```python
if cat:
    train = pd.get_dummies(train, columns=cat, dtype=int)
    test = pd.get_dummies(test, columns=cat, dtype=int)
    test = test.reindex(columns=train.columns, fill_value=0)
train.head()
```

```python
train.columns.equals(test.columns)
```

*Что написать.* При True перечисли, какие категории кодировал. Если их не было, напиши, что входные признаки уже числовые.

Дополнительно · [Другой способ кодирования](https://github.com/DamirSM/DemoExam/blob/main/S_ModuleB/B_classification.ipynb) → Ctrl + F → `OneHotEncoder(handle_unknown`.

<a id="save"></a>

## 9. Проверка и сохранение результатов

*В примере сдаём два CSV с ответами в data.zip. Если в задании другие имена, состав файлов или раздельные X и y, измени этот раздел. Повторный запуск перезапишет data.zip в рабочей папке.*

```python
assert train.columns.equals(test.columns)
assert not train.isna().any().any() and not test.isna().any().any()
assert set(train.index).isdisjoint(test.index)
assert len(train) + len(test) == len(clean)
```

```python
train_data = train.copy()
test_data = test.copy()
train_data[target] = y_train
test_data[target] = y_test
print(train_data.shape, test_data.shape)
```

```python
from zipfile import ZipFile, ZIP_DEFLATED

with ZipFile('data.zip', 'w', ZIP_DEFLATED) as archive:
    archive.writestr('train.csv', train_data.to_csv(index=False))
    archive.writestr('test.csv', test_data.to_csv(index=False))
```

```python
with ZipFile('data.zip') as archive:
    print(archive.namelist())
```

## Общие выводы

*Своими словами опиши, что загрузил, какие проблемы нашёл и какие решения принял. Укажи размеры итоговых таблиц и содержимое архива. Сохрани сам ноутбук с выполненными ячейками отдельно.*

[Пример упаковки результатов](https://github.com/pooryarick/practicum_5_semester/blob/main/notebooks/worldskills/module_a.ipynb) → Ctrl + F → `ZipFile(output`.

### Если появилась ошибка

| Вижу | Что проверить |
|---|---|
| FileNotFoundError | Выполни `import os`, затем `print(os.getcwd(), os.listdir())`. Посмотри, виден ли файл |
| NameError | Выполни ячейку, где слева от знака равно впервые появляется нужная переменная |
| KeyError | Скопируй имя из `data.columns.tolist()` в разделе 4. Проверь заглавные буквы |
| AssertionError в разделе 9 | Посмотри, какая строка подсвечена. Проверь пропуски в разделе 7 и совпадение колонок в разделе 8 |
