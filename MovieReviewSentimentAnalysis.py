#!/usr/bin/env python
# coding: utf-8

# ---
# ## Step 1-Understand the problem
# | Question | Answer |
# |---|---|
# | Target (what we predict) | The sentiment of the movie review |
# | Task | **classification** - 2 categories (Binary classification) |
# | Features (clues) | The words in the movie review |
# | Measure | Accuracy, Precision, Recall and F1 score |
# | User | Movie viewers and movie review platforms that want to identify positive or negative customer opinions |

# ---
# ## Step 2 - Import the libraries and load the data

# In[85]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# In[86]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\IMDB Dataset.csv")
df


# ---
# ## Step 3 - Explore the data

# In[87]:


df.head()


# In[88]:


df.shape


# In[89]:


df.info()
print("\n Missing values: ",df.isnull().sum())
print("\n Duplicate rows: ",df.duplicated().sum())


# In[90]:


df.describe()


# In[91]:


df['review_length']=df['review'].apply(len)


# In[92]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="sentiment",y="review_length")
plt.title("Sentiment vs Review")
plt.xlabel("Sentiment")
plt.ylabel("Review")
plt.show()


# In[93]:


plt.figure(figsize=(8,5))
sns.countplot(data=df,x="sentiment")
plt.title("Sentiment vs Count")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()


# In[94]:


plt.figure(figsize=(8,5))
sns.histplot(x=df["review_length"])
plt.show()


# In[95]:


print(df["sentiment"].value_counts())
df["sentiment"].value_counts().plot(kind="bar",title="sentiment per review")
plt.show()


# In[96]:


df['sentiment_num']=df['sentiment'].map({
    'positive':1,
    'negative':0
})
print(df["sentiment_num"].value_counts())


# In[97]:


from sklearn.feature_extraction.text import CountVectorizer
for emotion in df["sentiment"].unique():
    cv=CountVectorizer(stop_words="english",max_features=8)
    cv.fit(df.loc[df["sentiment"]==emotion,"review"])
    print(f"{emotion:9s}:{','.join(cv.get_feature_names_out())}")


# ---
# ## Step 4 - Clean the data

# In[99]:


df=df.drop_duplicates(subset="review")
def clean_text(review):
    review=str(review).lower()
    review=re.sub(r"<.*?>"," ",review)
    review=re.sub(r"http\s+"," ",review)
    review=re.sub(r"[^a-z\s]"," ",review)
    review=re.sub(r"\s+"," ",review).strip()
    return review
df["clean_text"]=df["review"].apply(clean_text)
df[["review","clean_text","sentiment"]].head()


# In[ ]:





# In[ ]:




