# Intelligent Customer Support Assistant

*Speaking script · about 3 minutes*

## 0:00 · Opening

Imagine a customer types, “Why won’t my card work?” Maybe a payment was declined, or maybe the card hasn’t been activated. We built an assistant for a fictional bank that can tell similar requests apart, find the bank’s guidance, and show where the answer came from.

## 0:25 · How it works

First, DistilBERT narrows the search to the three most likely categories out of the 77 in BANKING77.

Next, Qwen3-Embedding represents questions as vectors, so we can match “declined” with “rejected.” FAISS searches more than 22,000 FAQ entries for similar questions. Then a BGE reranker reads the customer’s question alongside each candidate and picks the best three.

Finally, Qwen 3.8 27B, which we run on Northeastern’s Explorer cluster, writes a reply from those entries. Clicking a citation opens the original FAQ. If the category or FAQ match is weak, or Qwen decides the entries don’t answer the question, the assistant hands it off to a person.

## 1:30 · What the scores mean

On the BANKING77 test set, DistilBERT’s first guess was right **92%** of the time, compared with **88%** for our word-based baseline. The search put at least one relevant FAQ in the top three for **92.5%** of questions, compared with **54.7%** for BM25, our keyword search baseline.

Of the replies the assistant gave, **95.3%** cited at least one FAQ tagged with the right category. We also asked Qwen whether each cited sentence was supported by its sources. It found support for **99.75%** of cited sentences.

We also checked whether replies agreed with the bank’s reference answers. On 800 sampled replies per setup, **72%** agreed when Qwen had the retrieved FAQs, compared with **2.8%** without them. The same model that wrote the replies judged both source support and agreement with the bank’s answers.

## 2:45 · Demo

Let’s try a question and click through a citation to see what the assistant used to answer it.

---

[Project intro slide and speaker notes](<../Intelligent Customer Support Assistant — Project Intro.pptx>) · [Test results](../README.md#results-1204) · [End-to-end evaluation](../results/e2e/2026-12-04_job12409289/README.md)
