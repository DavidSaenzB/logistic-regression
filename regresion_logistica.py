# 
# 
# ## Aprendizaje no supervisado
# 
# 1. Importar Librerias
# 2. Cargar los datos
# 3. Preprocesar los datos (Limpiar, Transformar, normalizar)
# 4. Dividir los datos (Entrenamiento- Prueba)
# 5. Estandarizar / Normalizar
# 6. Implementacion del modelo Clasificacion
# 
# 
# 
# 


from google.colab import drive
drive.mount('/content/drive')



# ##Contexto
# 
# Contexto
# En el marco de las nuevas políticas de salud pública para el Valle del Cauca,
# la Secretaría de Salud de Cali ha lanzado en septiembre de 2025 una iniciativa
# estratégica para combatir el aumento de enfermedades crónicas no transmisibles.
# Se ha observado que, debido a cambios en el estilo de vida y la dieta en la población
# urbana, la prevalencia de la diabetes mellitus tipo 2 ha crecido de manera constante,
# ejerciendo una presión significativa sobre los recursos de las Entidades Promotoras
# de Salud (EPS) y la red hospitalaria local. El enfoque actual del sistema de salud se
# ha centrado en el tratamiento de la enfermedad una vez diagnosticada, pero existe un
# consenso creciente sobre la necesidad de migrar hacia un modelo más proactivo y preventivo
# que permita anticipar los riesgos en la población general.
# 
# ## Problema
# 
# El principal desafío operativo para la red de salud de Cali es la identificación eficiente
# y a bajo costo de individuos asintomáticos que presentan un alto riesgo de desarrollar diabetes
# en el futuro. Los métodos de diagnóstico actuales, como la prueba de tolerancia a la glucosa oral,
# son precisos pero demasiado costosos y logísticamente complejos para ser aplicados como una
# herramienta de tamizaje masivo. Por lo tanto, se requiere desarrollar un modelo predictivo que,
# utilizando datos demográficos y biométricos básicos que ya se recolectan en las consultas de atención
# primaria (como edad, índice de masa corporal, presión arterial y embarazos previos), pueda clasificar
# a los pacientes según su nivel de riesgo. La solución permitiría a los profesionales de la salud priorizar
# y canalizar recursos de prevención, como programas de nutrición y seguimiento médico, hacia aquellos
# ciudadanos que más lo necesitan, optimizando el impacto de las intervenciones antes de que la enfermedad
# se manifieste clínicamente.


# ##1. Importar Librerias


import pandas as pd # Para la carga de datos
import matplotlib.pyplot as plt # Para visualizacion
import seaborn as sns # Para visualizacion
import numpy as np # Para calculos matematicos, trabajar con arreglos
# Librerias asociadas a Machine learning
from sklearn.model_selection import train_test_split # Para dividir los datos
from sklearn.preprocessing import StandardScaler # # Funcion para normalizar los datos
from sklearn.linear_model import LogisticRegression # Funcion para implementar la regresion logistica
from sklearn.ensemble import RandomForestClassifier # Funcion para implementar el modelo de RandomForest
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report # Para evaluar el modelo





# ##2. Cargar los Datos


# ### Diccionario de Datos: Dataset de Diabetes (Pima Indians)
# 
# Esta tabla describe cada una de las variables utilizadas en el análisis predictivo para la detección de diabetes.
# 
# | Variable                  | Descripción                                                                 | Tipo de Dato        | Rol                     |
# |---------------------------|-----------------------------------------------------------------------------|---------------------|-------------------------|
# | `Pregnancies`             | Número de veces que la paciente ha estado embarazada.                       | Numérico (Entero)   | Variable Independiente  |
# | `Glucose`                 | Concentración de glucosa en plasma a 2 horas en un test oral de tolerancia a la glucosa (PTGO). | Numérico (Entero)   | Variable Independiente  |
# | `BloodPressure`           | Presión arterial diastólica (mm Hg).                                        | Numérico (Entero)   | Variable Independiente  |
# | `SkinThickness`           | Grosor del pliegue cutáneo del tríceps (mm).                                | Numérico (Entero)   | Variable Independiente  |
# | `Insulin`                 | Nivel de insulina en suero a las 2 horas (mu U/ml).                         | Numérico (Entero)   | Variable Independiente  |
# | `BMI`                     | Índice de Masa Corporal (peso en kg / (altura en m)^2).                     | Numérico (Decimal)  | Variable Independiente  |
# | `DiabetesPedigreeFunction`| Función que evalúa la probabilidad de diabetes según el historial familiar. | Numérico (Decimal)  | Variable Independiente  |
# | `Age`                     | Edad de la paciente en años.                                                | Numérico (Entero)   | Variable Independiente  |
# | `Outcome`                 | **Variable objetivo:** indica si la paciente tiene diabetes (1) o no (0).   | Numérico (Binario)  | **Variable Dependiente**|


datos = pd.read_csv("/content/drive/MyDrive/Colab Notebooks/diabetes.csv")
datos.head()



datos.info()



datos.describe(include='all')



# ## 3. Preprocesar los datos (Limpiar, Transformar, normalizar)


# Replace 0 values with NaN in specified columns
cols_to_replace_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
datos[cols_to_replace_zero] = datos[cols_to_replace_zero].replace(0, np.nan)
datos.fillna(datos.mean(), inplace=True)

# Display the number of missing values after replacement
print("Missing values after replacing 0s with NaN:")
print(datos.isnull().sum())



datos.describe(include='all')



# Separar las caracteristicas (variable independiente) de la variable objetivo(dependiente)


#Separamos las variables independientes (x) de la variable objetivo (y---> independiente)
x = datos.drop('Outcome', axis=1)
y = datos['Outcome']



sns.countplot(x='Outcome', data=datos)
plt.title('Distribución de la variable objetivo (0: No diabetes, 1: Diabetes)')
plt.show()
print(datos['Outcome'].value_counts(normalize=True))



# ## 4. Dividir los datos (Entrenamiento- Prueba)


#Dividimos los datos en conjuntos de entrenamiento y prueba

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

print("Proporcion de la variable dependiente en el conjunto de entrenamiento:")
print(y_train.value_counts(normalize=True))

print("\nProporcion de la variable dependiente en el conjunto de prueba:")
print(y_test.value_counts(normalize=True))




# ##5. Estandarizar / Normalizar


#Normalizar los datos
escalador = StandardScaler()
x_train_estandarizado = escalador.fit_transform(x_train)
x_test_estandarizado = escalador.transform(x_test)




# ##6. Implementacion del modelo Clasificacion


# Implementacion del modelo

modelo = LogisticRegression(max_iter=1000, random_state=42, tol=0.001, class_weight='balanced')
modelo.fit(x_train_estandarizado, y_train)






# ## 7. Evaluación del modelo


y_pred = modelo.predict(x_test_estandarizado)


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Sano', 'Diabetes'], yticklabels=['Sano','Diabetes'])
plt.title('Matriz de Confusión')
plt.xlabel('Predicciones')
plt.ylabel('Valores Verdaderos')
plt.show()




recall = recall_score(y_test, y_pred)
print("Recall del modelo:", recall)
precision = precision_score(y_test, y_pred)
print("Precision del modelo:", precision)
f1 = f1_score(y_test, y_pred)
print("F1 Score del modelo:", f1)



print(classification_report(y_test, y_pred))



# ##Implementamos modelo de RandomForest


# Modelo de RandomForest

modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
modelo_rf.fit(x_train_estandarizado, y_train)



accuracy_rf = modelo_rf.score(x_test_estandarizado, y_test)
print("Exactitud del modelo Random Forest:", accuracy_rf)



recall_rf = recall_score(y_test, y_pred)
print("Recall del modelo Random Forest:", recall_rf)
precision_rf = precision_score(y_test, y_pred)
print("Precision del modelo Random Forest:", precision_rf)
f1_rf = f1_score(y_test, y_pred)
print("F1 Score del modelo Random Forest:", f1_rf)




y_pred_rf = modelo_rf.predict(x_test_estandarizado)

cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', xticklabels=['Sano', 'Diabetes'], yticklabels=['Sano','Diabetes'])
plt.title('Matriz de Confusión (Random Forest)')
plt.xlabel('Predicciones')
plt.ylabel('Valores Verdaderos')
plt.show()


