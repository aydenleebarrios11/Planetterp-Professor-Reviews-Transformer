# PlanetTerp Professor Reviews Transformer

Can a model infer a student’s star rating from their review? I collected 1,390 reviews of five University of Maryland computer science professors through the PlanetTerp API and fine-tuned BERT to predict ratings from 1 to 5 stars.

[View saved results](PlanetTerp.ipynb) · [Open in Colab](https://colab.research.google.com/github/aydenleebarrios11/Planetterp-Professor-Reviews-Transformer/blob/main/PlanetTerp.ipynb) · [Project report](Professor%20Review%20Transformer%20%281%29.pdf) · [Original Python script](Professor_Reviews_Transformer.py)

## Results

BERT correctly predicted **79 of 105 held-out ratings (75.2%)**, with a mean absolute error of **0.33 stars**. Always predicting five stars would have correctly classified 52 reviews. BERT improved exact-match accuracy by **25.7 percentage points**.

| Model | Correct ratings | Test accuracy | Mean absolute error |
| --- | ---: | ---: | ---: |
| Always predict 5 stars | 52 / 105 | 49.5% | 1.32 stars |
| BERT base, uncased | 79 / 105 | 75.2% | 0.33 stars |

The counts come from slide 5 of the report. For new runs, the notebook selects the most common rating from the training set and scores that baseline on the test set.

### Which ratings were hardest?

Rows show the student’s actual rating and columns show BERT’s prediction. The diagonal counts are correct predictions.

| Actual ↓ / Predicted → | 1 star | 2 stars | 3 stars | 4 stars | 5 stars |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1 star** | **14** | 2 | 1 | 0 | 2 |
| **2 stars** | 3 | **4** | 2 | 1 | 0 |
| **3 stars** | 0 | 3 | **4** | 2 | 0 |
| **4 stars** | 0 | 1 | 3 | **8** | 3 |
| **5 stars** | 0 | 0 | 0 | 3 | **49** |

BERT recognized 49 of 52 five-star reviews. Of the nine three-star reviews, it correctly classified four, predicted two stars for three, and predicted four stars for two. After training, the notebook displays individual review texts alongside their actual and predicted ratings.

## Method

I removed empty and duplicate reviews, then split by review into training (85%), validation (7.5%) and test (7.5%) sets, stratified by rating. The tokenizer used up to 512 tokens per review. I tried DistilBERT first and used `bert-base-uncased` for the final experiment. These results measure performance on additional reviews from the same five professors. Measuring generalization to unseen professors would require a professor-level split.

## Run the notebook

1. Open the saved notebook to read the executed results and confusion matrix. To reproduce them, open in Colab and run the first two code cells on CPU.
2. To train on current reviews, select a GPU runtime and run the remaining cells. They fetch the reviews, compute a baseline, train BERT and display sample predictions.
3. The notebook follows the final report’s five-epoch configuration. The original script uses four epochs. The live API can return a different set of reviews over time.
