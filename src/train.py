import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sympy import vectorize
from sklearn.preprocessing import OneHotEncoder
import re
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, chi2, SelectPercentile
from imblearn.over_sampling import RandomOverSampler, SMOTEN
from sklearn.model_selection import GridSearchCV

def filter_location(location):
    result = re.findall(",\\s[A-Z]{2}", location)
    if len(result) != 0:
        return result[0][2:]
    else: return location

data = pd.read_excel(r"D:\PYTHON\Khoa ML VietnguyenAI\personal prj\NLP-job-career-level-classification\dataset\job career level.ods", engine="odf", dtype=str)
data = data.dropna(axis = 0)
data["location"] = data["location"].apply(filter_location)
#print(len(data["function"].unique()))

target = "career_level"
x = data.drop(target, axis=1)
y = data[target]
ros = SMOTEN(random_state=0, k_neighbors=2 , sampling_strategy={
    "director_business_unit_leader": 500,
    "specialist": 500,
    "managing_director_small_medium_company": 500,
    "bereichsleiter": 1000
})

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42, stratify=y) #stratify=y # Keep the class distribution balanced between train and test sets
x_train, y_train = ros.fit_resample(x_train, y_train)

#print(data.isna().sum())    #Check for missing values

# Test TF-IDF on the description feature
# vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 1))
# res = vectorizer.fit_transform(x_train["description"])
# print(vectorizer.vocabulary_)
# print(len(vectorizer.vocabulary_))
# print(res.shape)


# Test One-Hot Encoding on the location feature
# encoder = OneHotEncoder()
# res = encoder.fit_transform(x_train[["location"]])
# print(res.shape)

preprocesser = ColumnTransformer(transformers=[
    ("title", TfidfVectorizer(stop_words="english", ngram_range=(1,1)), "title"),
    ("location", OneHotEncoder(handle_unknown="ignore"), ["location"]),
    ("descrip", TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=0.01, max_df=0.95), "description"),
    ("function", OneHotEncoder(handle_unknown="ignore"), ["function"]),
    ("industry", TfidfVectorizer(stop_words="english", ngram_range=(1, 1)), "industry")
])

classification = Pipeline(steps=[
    ("preprocesser", preprocesser),
#    ("feature_select", SelectKBest(chi2, k=800)),      #Select the top K features
    ("feature_select", SelectPercentile(chi2, percentile=5)),      #Select the top percentage of features
    ("model", RandomForestClassifier())
])

param = {
    "model__criterion": ["gini", "entropy", "log_loss"],
    "feature_select__percentile": [1,5,10]
}

gridsearch = GridSearchCV(estimator=classification, param_grid=param, cv=4, scoring="recall_weighted", verbose=2)

gridsearch.fit(x_train, y_train)
y_predicted = gridsearch.predict(x_test)
print(classification_report(y_test, y_predicted))

