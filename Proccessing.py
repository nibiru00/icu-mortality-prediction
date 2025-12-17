# %% [markdown]
# # This is a sample Jupyter Notebook
# 
# Below is an example of a code cell. 
# Put your cursor into the cell and press Shift+Enter to execute it and select the next one, or click 'Run Cell' button.
# 
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
# 
# To learn more about Jupyter Notebooks in PyCharm, see [help](https://www.jetbrains.com/help/pycharm/ipython-notebook-support.html).
# For an overview of PyCharm, go to Help -> Learn IDE features or refer to [our documentation](https://www.jetbrains.com/help/pycharm/getting-started.html).

# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.io import arff
from scipy.stats import mode
from tqdm import tqdm

# %%
# Путь к файлам
path_main = r'D:\Personal_files\ПМ-ПУ\НИР\Second_attempt\predicting-mortality-of-icu-patients-the-physionetcomputing-in-cardiology-challenge-2012-1.0.0\predicting-mortality-of-icu-patients-the-physionet-computing-in-cardiology-challenge-2012-1.0.0'

# %%
time_series_vars = [
    "Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine", "DiasABP",
    "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg", "MAP", "MechVent", "Na",
    "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets", "RespRate", "SaO2",
    "SysABP", "Temp", "TropI", "TropT", "Urine", "WBC", "Weight"
]

# %% [markdown]
# ## Процесс подготовки данных

# %%
# Функция обработки одного файла
def process_file_(filepath):
    # Чтение данных
    df = pd.read_csv(filepath)

    # Заменяем -1 на np.nan
    df['Value'] = df['Value'].replace(-1, np.nan)

    # Статические параметры
    static_features = ["RecordID", "Age", "Gender", "Height", "ICUType"]
    static_vars = df[df['Time'] == "00:00"]
    static_dict = {row["Parameter"]: row["Value"] for _, row in static_vars.iterrows()}

    # Агрегация временных переменных
    result = {}
    for var in time_series_vars:
        var_data = df[df['Parameter'] == var]['Value']
        if not var_data.empty:
            result[f"{var}_min"] = var_data.min() if not var_data.isna().all() else np.nan
            result[f"{var}_max"] = var_data.max() if not var_data.isna().all() else np.nan
            result[f"{var}_mean"] = var_data.mean() if not var_data.isna().all() else np.nan
            result[f"{var}_median"] = var_data.median() if not var_data.isna().all() else np.nan
            result[f"{var}_mode"] = mode(var_data.dropna())[0] if not var_data.dropna().empty else np.nan
            result[f"{var}_first"] = var_data.iloc[0] if not var_data.isna().all() else np.nan
            result[f"{var}_last"] = var_data.iloc[-1] if not var_data.isna().all() else np.nan
        else:
            # Если данных нет, заполняем NaN
            for agg in ["min", "max", "mean", "median", "mode", "first", "last"]:
                result[f"{var}_{agg}"] = np.nan

    # Объединяем со статичными переменными
    static_result = {key: static_dict.get(key, np.nan) for key in ["RecordID", "Age", "Gender", "Height", "ICUType", "Weight"]}
    new_result = static_result
    new_result.update(result)
    # result.update(static_result)
    return new_result

# %%
def process_all_files(path, folder):
    data = []
    path = os.path.join(path, folder)
    filenames = [filename for filename in os.listdir(path) if filename.endswith(".txt")]
    for filename in tqdm(filenames, desc="Processing files"):
        filepath = os.path.join(path, filename)
        data.append(process_file_(filepath))
    return pd.DataFrame(data)

# %%
def main_create_data(path, folder_1 = 'set-a', folder_2 = 'set-b', answer_1 = 'Outcomes-a.txt', answer_2 = 'Outcomes-b.txt'):
    outcome_a = pd.read_csv(os.path.join(path, answer_1))
    outcome_b = pd.read_csv(os.path.join(path, answer_2))
    data_a = process_all_files(path, folder_1)
    data_b = process_all_files(path, folder_2)


    # Объединяем данные по RecordID
    combined_data_a = data_a.merge(outcome_a, on="RecordID", how="left")
    combined_data_b = data_b.merge(outcome_b, on="RecordID", how="left")

    result = pd.concat([combined_data_a, combined_data_b])
    return result




# %%
# Обработка данных
df_full = main_create_data(path_main)

# %%
# Подсчёт не Nan значений для каждой фичи, сгруппированных по смертности
temp = df_full.groupby('In-hospital_death').count()

# %%
"""
Получаем датафрейм, в котором нет копий признаков
(нет max, mean, median, mode, first, last)
Есть только min и const признаки.
Чтобы иметь более четкое представление, сколько Nan есть в разных столбцах.
Количество Nan в столбцах min, max, mean и т.д. совпадает.
"""
filt_columns = []
suf = ['max', 'mean', 'median', 'mode', 'first', 'last']
for col in temp.columns:
    if not any(col.endswith(suffix) for suffix in suf):
        filt_columns.append(col)

# %%
temp[filt_columns]

# %%
# Подготовка данных
# grouped = df_full.groupby('In-hospital_death').apply(lambda group: group.notna().sum())

# Построение графика
# ax = temp[filt_columns].T.plot(kind="barh", figsize=(20, 20), width=1, colormap="coolwarm", edgecolor="black")
# ax.set_title("Количество ненулевых значений для каждой фичи в разрезе классов (умер/нет)", fontsize=14)
# ax.set_xlabel("Признаки", fontsize=15)
# ax.set_ylabel("Количество ненулевых значений", fontsize=30)
# ax.legend(title="In-hospital_death", loc="upper right", fontsize=20)
# ax.grid(axis="y", linestyle="--", alpha=0.7)
# plt.xticks(rotation=45, ha="right", fontsize=20)
# plt.yticks(fontsize=15)
# plt.tight_layout()
# plt.show()

# %%
temp[filt_columns].sum().sort_values(ascending=True)

# %%
# Дропаем TropT, TropI, Cholesterol, т.к. имеют мало информации
"""
Ю.Е. сказала Cholesterol оставить (ИСПРАВИТЬ!!!)
"""

df_full_2 = df_full.copy()
# pref = ['TropT', 'TropI', 'Cholesterol']
pref = ['TropT', 'TropI']
for name_column in df_full_2.columns:
    if any(name_column.startswith(pre) for pre in pref):
        df_full_2.drop(name_column, axis=1, inplace=True)

# %%
"""
Отделяем датафрейм, в котором содержатся
переменные напрямую связанные с таргетом (In-hospital_death)
"""

answer_df_full = df_full_2[['RecordID','SAPS-I', 'SOFA', 'Length_of_stay', 'Survival', 'In-hospital_death']]
df_full_2 = df_full_2.drop(columns=['SAPS-I', 'SOFA', 'Length_of_stay', 'Survival', 'In-hospital_death'])

# %%
df_full_2

# %%
df_full_2.count().sort_values(ascending=True)

# %% [markdown]
# ## Импутация данных

# %%
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

# %%
scaler = StandardScaler()
normalized_data = scaler.fit_transform(df_full_2)


# %%
imputer = KNNImputer(n_neighbors=5, weights='distance')

# %%
imputed_data = imputer.fit_transform(normalized_data)

# %%
final_data = scaler.inverse_transform(imputed_data)

# %%
final_data_df = pd.DataFrame(final_data, columns=df_full_2.columns)

# %%
final_data_df.count()

# %%
"""
Т.к. признаки Gender и ICUType имеют значения целочисленные,
то нужно сделать округление, чтобы понять к какому классу относится sample
"""
final_data_df['Gender'].value_counts()

# %%
final_data_df['ICUType'].value_counts()

# %%
final_data_df.loc[:,'Gender'] = final_data_df['Gender'].apply(lambda x: round(x))

# %%
final_data_df['Gender'].value_counts()

# %%
# Изменяем тип данных RecordID
final_data_df.loc[:, 'RecordID'] = final_data_df['RecordID'].apply(lambda x: int(x))

# %%
# Соединяем датасет без nan c датасетом с ответами
df_without_nan_full = final_data_df.merge(answer_df_full, how='left', on='RecordID')

# %%
df_without_nan_full.isna().sum().sort_values(ascending=False)

# %%
df_without_nan_full

# %%
df_without_nan_full.to_csv('df_without_nan_full.csv', index=False)

# %%
df_full_2.Age

# %% [markdown]
# ## Исследовательский анализ

# %%
corr_matrix = df_without_nan_full.corr()

# %%
"""
Визуализация матрицы корреляций в восстановленном датасете.
"""
plt.figure(figsize=(20, 16))  # Увеличиваем размер фигуры
sns.set(font_scale=1.2)  # Увеличиваем размер шрифта
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', fmt='.2f', annot_kws={"size": 10})
plt.title('Матрица корреляций', fontsize=16)

# %%
"""
Построение матрицы корреляций в датасете с Nan.
"""
plt.figure(figsize=(20, 16))  # Увеличиваем размер фигуры
sns.set(font_scale=1.2)  # Увеличиваем размер шрифта
sns.heatmap(df_full_2.corr(), annot=False, cmap='coolwarm', fmt='.2f', annot_kws={"size": 10})
plt.title('Матрица корреляций', fontsize=16)

# %%
matrix_corr = df_full_2.corr()

# %%
matrix_corr['Gender'].sort_values(ascending=False)

# %%
import plotly.express as px

fig = px.imshow(matrix_corr, color_continuous_scale="viridis", aspect="auto", text_auto=True)
fig.update_layout(width=1000, height=800)
fig.show()

# %%
# Построение гистограммы распределения возраста
age_df = df_full_2['Age']

sns.kdeplot(age_df, fill=True, color='blue')
sns.rugplot(age_df, color='blue')

plt.title('Age Distribution Density')
plt.xlabel('Age')

plt.show()

# %%


# %% [markdown]
# ## Обучение моделей

# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# %%
answer_col = ['SAPS-I', 'SOFA', 'Length_of_stay', 'Survival', 'In-hospital_death']

# %%
X = df_without_nan_full.drop(answer_col, axis=1)
y = df_without_nan_full['In-hospital_death']

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %%
# Масштабирование данных
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Логистическая регрессия с увеличением числа итераций
lr_model = LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_scaled, y_train)


# %%
lr_pred = lr_model.predict(X_test_scaled)

# %%
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("Classification Report:")
print(classification_report(y_test, lr_pred))

# %%
print("Confusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

# %%
xgb_model = XGBClassifier(scale_pos_weight=sum(y_train==0)/sum(y_train==1))
xgb_model.fit(X_train, y_train)

# %%
xgb_pred = xgb_model.predict(X_test)

# %%
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print("Classification Report:")
print(classification_report(y_test, xgb_pred))

# %%
print("Confusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))

# %%



