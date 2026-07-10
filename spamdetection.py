import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

#is used for classification of the data whether it is spam or not
from sklearn.naive_bayes import MultinomialNB

#for creating a web app to diplay the resulr of thr model
import streamlit as st

#read the dataset
data = pd.read_csv("spam.csv")

#duplicate of data will read
data.drop_duplicates(inplace= True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not spam','Spam'])

#categorisedd into input set and outputset 
mess = data['Message'] #input dataset
cat = data['Category'] #output dataset
(mess_train,mess_test,cat_train,cat_test)= train_test_split(mess,cat,test_size=0.2)
#print(data.head())

cv = CountVectorizer(stop_words ='english')
features = cv.fit_transform(mess_train)

#creating a model

model = MultinomialNB()
model.fit(features, cat_train)

#test our model
features_test = cv.transform(mess_test)

#predicting data
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

st.header('Spam Detectioon')

output = predict('Congratulations! you won a loteery')
input_mess = st.text_input('Enter your messaage Here')

if st.button('Validate'):
    output = predict(input_mess)
    st.markdown (output) 