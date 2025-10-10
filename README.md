# Next Steps

1. Gather a small dataset of Smart Tourism Tools descriptions with consultant services and non-applicable examples.
2. Choose a language model to test the classification.
   - OpenRouter
   - Open-source models from HuggingFace (but this needs to run on INCD resources)
3. Prepare the system to read a description in html format, convert it to markdown, and then classify it.
   1. The all system needs to be model agnostic, so it can be easily changed to test different models, i.e., is calls for example a function `classify(description: str) -> List[str]` that can be implemented for different models.
   2. Save the results and at the end automatically calculate:
      - **Hamming Loss:** For a given instance, it's the number of misclassified labels (either predicted when they shouldn't be, or not predicted when they should be) divided by the total number of labels. The final metric is the average over all instances. A value closer to 0 is better. It represents the probability that a random label is incorrectly predicted.
      - **Micro avg, Macro avg, Weighted avg and Samples avg for Precision, Recall, F1-score:** [https://towardsdatascience.com/evaluating-multi-label-classifiers-a31be83da6ea/](https://towardsdatascience.com/evaluating-multi-label-classifiers-a31be83da6ea/)
