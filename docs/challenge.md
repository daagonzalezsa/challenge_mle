<h1> <strong> Change Solution </strong> </h1>
<hr>

<h2> Point 1 </h2>
<hr>

According to the data and the analysis, I've selected the xgboost model with the Feature Importance and Balanced. Reading the developed of the Data Scientist, the Logistic Regression and the xGBoost model with Feature Importance and Balance data had the best results. The two models had similar metrics, but XGBoost I consider that had the best results.

Defined the model, I started to implement it in the model.py file. I trained a model using the csv file in case that we want to predict a flight at the begining and I've saved like model.json.

In the preprocess instance, add the transformations that de DS did in the jupyter notebook, and add the Top 10 of importance variables to apply according to the dataset used. 

In the fit instance, I calculated the scale to get the data balanced. I've mantained the hyperparameters from the DS.

Finally, in the predict instance I did taking in accout two cases:
<ol>
<li> In the case that we put the data and the target variable, we first trained the model and according with this, do the prediction from the new data.
<li> In the case that we want to predict new flight, the code use the pre-trained model that was created using the Data.csv
</ol>

<h2> Point 2 </h2>
<hr>

I've developed the model using fastapi library. First define the structure that the data should have. Put restictions like TIPOVUELO must be 'N' or 'I'. 

In the root I putted a message to identify that the api is running.

Finally when the user access to /docs and add a new data to predict, the code takes the data, transform to pandas dataframe and use the model to predict if the flight is delay or not.

<h2> Point 3 </h2>
<hr>

To deploy, I tried to use a cloud run in GCP, but when I was trying to do it, generate an error related to the capacity. I had to use a Virtual Machine to deploy.

I've checked the libraries and add in the requeriments.txt

The api is running and the link is: http://34.60.253.156:8000/docs
