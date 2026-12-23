# NYC Airbnb Price Classification

Individual university data science project (AID427). It predicts whether a New York Airbnb listing costs more than the median price.

## What the notebook does

1. Cleans the Inside Airbnb `listings.csv` data and splits it 80/20 before fitting any preprocessing, so the test set stays unseen.
2. Compares nine feature selection methods with 5-fold cross-validation.
3. Explores the data with dimensionality reduction (PCA, t-SNE, UMAP and others) and clustering.
4. Compares logistic regression, random forest, gradient boosting and several neural networks.

## Run it

Open `airbnb_price_classification.ipynb` in Google Colab or Jupyter and run all cells. The notebook tries to download the data from [Inside Airbnb](https://insideairbnb.com/get-the-data/); if that fails, put `listings.csv` beside it.

A full run takes about 35-60 minutes on a Colab CPU. Set the environment variable `P2_FAST=1` for a quick test.

Requirements: `numpy pandas scikit-learn scipy matplotlib seaborn umap-learn`

## Results

The notebook was saved without outputs. Results will be added after a full run.
