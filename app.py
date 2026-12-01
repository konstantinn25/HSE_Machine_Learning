from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent


# Загрузка сохранённой модели и объектов предобработки
@st.cache_resource
def load_model():
    with open(BASE_DIR / 'model.pickle', 'rb') as file:
        return pickle.load(file)


model_data = load_model()
model = model_data['model']
encoder = model_data['encoder']
cat_features = model_data['cat_features']
feature_columns = model_data['feature_columns']

# Категории, известные обученному кодировщику
categories = dict(zip(cat_features, encoder.categories_))

st.title('Предсказание стоимости автомобиля')

eda_tab, predict_tab, weights_tab = st.tabs([
    'Анализ данных', 'Предсказание стоимости', 'Коэффициенты модели'
])

# Графики из EDA
with eda_tab:
    st.subheader('Матрица корреляций')
    st.image(str(BASE_DIR / 'assets' / 'correlation.png'))
    st.subheader('Стоимость автомобилей по типу коробки передач')
    st.image(str(BASE_DIR / 'assets' / 'transmission.png'))

# Ввод характеристик автомобиля
with predict_tab:
    with st.form('car'):
        left, right = st.columns(2)
        with left:
            year = st.number_input('Год выпуска', min_value=1900, value=2015, step=1)
            km_driven = st.number_input('Пробег, км', min_value=0, value=70000, step=1000)
            mileage = st.number_input('Топливная экономичность, км/л или км/кг', min_value=0.0, value=19.5)
            engine = st.number_input('Объём двигателя, см³', min_value=1, value=1500, step=1)
            max_power = st.number_input('Мощность двигателя, л.с.', min_value=0.0, value=90.0)
        with right:
            fuel = st.selectbox('Тип топлива', categories['fuel'].tolist())
            seller_type = st.selectbox('Тип продавца', categories['seller_type'].tolist())
            transmission = st.selectbox('Коробка передач', categories['transmission'].tolist())
            owner = st.selectbox('Категория владельца', categories['owner'].tolist())
            seats = st.selectbox('Количество мест', categories['seats'].tolist())
        submitted = st.form_submit_button('Предсказать стоимость')

    if submitted:
        car = pd.DataFrame([{
            'year': year,
            'km_driven': km_driven,
            'mileage': mileage,
            'engine': engine,
            'max_power': max_power,
            'fuel': fuel,
            'seller_type': seller_type,
            'transmission': transmission,
            'owner': owner,
            'seats': seats
        }])

        # Кодирование категориальных признаков
        encoded = encoder.transform(car[cat_features])
        encoded = pd.DataFrame(
            encoded,
            columns=encoder.get_feature_names_out(),
            index=car.index
        )
        car_encoded = pd.concat(
            [car.drop(columns=cat_features), encoded], axis=1
        )
        car_encoded = car_encoded[feature_columns]

        # Стандартизация и прогноз с помощью сохранённого пайплайна
        prediction = model.predict(car_encoded)[0]
        st.success(f'Предсказанная стоимость: {prediction:,.2f}')

# Визуализация коэффициентов Ridge-регрессии
with weights_tab:
    coefficients = pd.Series(
        model.named_steps['model'].coef_, index=feature_columns
    ).sort_values()

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(coefficients.index, coefficients.values)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Коэффициент модели')
    ax.set_title('Веса Ridge-регрессии на стандартизованных признаках')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)