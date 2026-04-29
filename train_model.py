import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# 1. Ma'lumotlarni o'qish
df = pd.read_excel('dataset.xlsx')
X = df.iloc[:, 1].astype(str) # Matn ustuni
y = df.iloc[:, 2].astype(str) # Huquq sohasi (label)

# 2. AI modelini yaratish
model = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
    ('nb', MultinomialNB(alpha=0.01))
])

# 3. O'qitish va saqlash
model.fit(X, y)
joblib.dump(model, 'lex_model.pkl')
print("✅ AI modeli 'lex_model.pkl' fayliga saqlandi!")