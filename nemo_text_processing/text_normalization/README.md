# Text Normalization and Inverse Text Normalization

Text Normalization converts text from written form into its verbalized form, e.g. "123" -> "one hundred twenty three".
Inverse Text Normalization converts text from spoken form into written form, e.g. "one hundred twenty three" -> "123".
Both are the same `Normalizer`, built from a config in `configs/text_normalization` or `configs/inverse_text_normalization`.

See [NeMo documentation](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/stable/nlp/text_normalization/wfst/wfst_text_normalization.html) for details.

Tutorial with an overview of the package capabilities: [Text_(Inverse)_Normalization.ipynb](https://colab.research.google.com/github/NVIDIA/NeMo-text-processing/blob/main/tutorials/text_processing/Text_(Inverse)_Normalization.ipynb)

Tutorial on how to customize the underlying grammars: [WFST_Tutorial.ipynb](https://colab.research.google.com/github/NVIDIA/NeMo-text-processing/blob/main/tutorials/text_processing/WFST_Tutorial.ipynb)
