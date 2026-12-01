#!/usr/bin/env python
# coding: utf-8

# In[20]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[21]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\IMDB Dataset.csv")
df


# In[22]:


df.head()


# In[23]:


df.shape


# In[24]:


df.isnull().sum()


# In[25]:


df.describe()


# In[26]:


df.info()


# In[27]:


df['review_length']=df['review'].apply(len)


# In[28]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="sentiment",y="review_length")
plt.title("Sentiment vs Review")
plt.xlabel("Sentiment")
plt.ylabel("Review")
plt.show()


# In[29]:


plt.figure(figsize=(8,5))
sns.countplot(data=df,x="sentiment")
plt.title("Sentiment vs Count")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()


# In[30]:


sns.histplot(x=df["review_length"])


# In[31]:


df['sentiment_num']=df['sentiment'].map({
    'positive':1,
    'negative':0
})
df['review_length']=df['review'].apply(len)
plt.figure(figsize=(8,5))
sns.heatmap(df[['sentiment_num','review_length']].corr(),
           annot=True,
           cmap='coolwarm')
plt.title("Heatmap")
plt.show()


# In[ ]:




