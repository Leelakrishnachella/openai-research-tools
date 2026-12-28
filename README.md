# OpenAI research tools

Two Python command-line projects for small research experiments. Both run offline by default with Python 3.10+ and the standard library. All sample data is synthetic.

## 1. Binary classifier evaluation

Run `python evaluate.py predictions.csv` to evaluate a CSV with columns `actual,predicted`. Each row represents one example. Use 1 for the positive class and 0 for the negative class.

The sample has two true positives, one true negative, one false positive and one false negative. Precision, recall and F1 each equal 0.666667. Undefined ratios appear as JSON null.

Add `--explain` to request a short interpretation through the OpenAI Responses API. Python computes the metrics. Only the aggregate report is sent for interpretation. Check any generated explanation against the counts.

## 2. Research abstract search

Run `python search.py papers.jsonl "sleep staging" -k 2` to rank papers by cosine similarity between word counts. The first result should be **Wrist sensors for sleep staging**. A zero score means no shared terms in offline mode.

Supply one JSON object per line with string fields `title` and `abstract`. Add `--embed` for semantic search with OpenAI embeddings. This sends your query and all titles and abstracts on every run. Use only material you have permission to share. Designed for small collections that fit one API request. Results are similarity scores, not evidence of study quality.

## Optional API setup

Install the Python SDK with `python -m pip install openai` and set OPENAI_API_KEY in your environment. Keep keys out of source files and commits. API calls may incur charges. Override either default model with `--model`.

- [Responses API guide](https://developers.openai.com/api/docs/guides/text)
- [Embeddings guide](https://developers.openai.com/api/docs/guides/embeddings)

## Tests and contributions

Run `python -m unittest -v`. Tests use simulated API responses and require no credentials. Live API calls have not been verified. For bug reports, include the command, Python version, and a minimal synthetic example. Please omit credentials and private datasets.
