# LLM Distillation with Active Learning

An example of distilling LLM output to a much smaller model, using active learning.

![chart showing active learning vs random strategy](/assets/results.jpeg)

## Why?

Often, an LLM can solve our problem, but is much more expensive to run or call via API.
This codebase demonstrates that you can distill the LLM output into a much smaller model,
even a classical bag of words model, and achieve good enough accuracy.

In this case, we also demonstrate an active learning strategy to be efficient in selecting
new training examples. At each iteration, we use uncertainty sampling to choose new datapoints to label.
The LLM is used as an oracle.
