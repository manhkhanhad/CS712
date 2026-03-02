# Overview
Masked hash prediction is a sequence modeling task in which one token in a sequence is hidden and must be recovered. In this project, each instance consists of a sentence represented as a sequence of hashed tokens, where exactly one token is replaced with the special token MASK. You are required to design and train a model that, given the masked sequence, predicts the original hashed token at the masked position.

# Data

Training Data: It includes 20,000 sentences, provided in "train.txt". Every line represents a sentence. The file "vocab_eligible.txt" contains the complete list of eligible tokens that may be masked and predicted. Not every token in train.txt will be masked in the validation/test files. For example, stop words or extremely rare tokens are usually excluded. The eligible list defines the set of possible tokens that can appear as masked targets, so your model should only predict tokens from this set.

Public Data: It consists of 2,500 sentences; where every line represents a sentence, MASK represents the token to be predicted.

Private Data: It contains 2,500 sentences; where every line represents a sentence, MASK represents the token to be predicted.

Submission Sample: "sample-submission.zip". The submission should be text file of 2,500 lines, each represent the predicted token for the corresponding sentence from the validation or test data; zipped.

# Data Format
Each instance consists of a single sentence represented as a sequence of space-separated hashed tokens. For example:

18372 99231 44512 77812 ...

For the test data, exactly one token in each sentence is replaced by the special token MASK. For example:

18372 99231 MASK 77812 ...

Labels
The goal is to predict the original hashed token that was replaced by MASK. Each test instance contains exactly one masked position.

Problem Definition
You are required to design a model that, given a masked sequence of hashed tokens, predicts the correct original token at the masked position.

Formally, given a sequence

w₁ w₂ ... MASK ... w_L,

your model must predict the missing token w_i.

# Evaluation
Evaluation Metrics
Predictions are evaluated using two metrics: Absolute Accuracy and Relative Accuracy. The overall score is computed as the harmonic mean of these two metrics.

Absolute Accuracy
Absolute Accuracy measures exact correctness. A prediction is counted as correct only if the predicted hashed token exactly matches the ground-truth hashed token for the masked position.

Formally:

AbsoluteAccuracy = (Number of Exact Matches) / (Total Number of Test Instances).

Relative Accuracy
Relative Accuracy gives partial credit when the prediction is close to the ground-truth token in terms of their bit-level Hamming distance (treating each hashed token as a fixed-length binary code).

First, the predicted token must be a valid token from the training vocabulary. If the predicted token does not appear in the training vocabulary, its Relative Accuracy contribution is 0 for that instance.

Otherwise, let HD(pred, truth) be the Hamming distance between the two hashed tokens (i.e., the number of differing bits). If the hash uses k bits, the per-instance Relative Accuracy is:

RelScore = 1 - HD(pred, truth) / k.

RelativeAccuracy is the mean of RelScore over all test instances.

Overall Score
After computing Absolute Accuracy and Relative Accuracy, the overall score is defined as their harmonic mean:

Overall = 2 * AbsoluteAccuracy * RelativeAccuracy / (AbsoluteAccuracy + RelativeAccuracy).

Submission Format
For each submission, you must submit a plain text file inside a single zip file.

Each line of the text file must contain exactly one predicted hashed token corresponding to the masked position of the respective test instance.
The order of predictions must match the order of instances in the provided test file.
The zip file should contain only the prediction file.