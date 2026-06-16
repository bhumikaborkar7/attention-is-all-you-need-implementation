Q.] How to run the code:

1. First run the dataset preparation script to download the English–German dataset from Kaggle; preprocess it and it will generate train_1k.txt
Command:
python download_data.py

2. Next run the Transformer model script:
python main.py
3. During execution; the model:
Loads the generated dataset (train_1k.txt)
Trains a SentencePiece BPE tokenizer if one does not already exist
Encodes English and German sentences into token ids
Trains a simplified Transformer based neural machine translation model for 3 epochs
Evaluates translation quality using the BLEU metric on 500 test samples
Saves the final BLEU score to results/bleu.txt

4. The model trains for 3 epochs on the dataset evaluates translation performance using the BLEU metric, and saves the final BLEU score to results/bleu.txt.
5. Example output:
Epoch 1, Loss: ...
Epoch 2, Loss: ...
Epoch 3, Loss: ...
FINAL BLEU: 46.427825989132515
Saved to: results/bleu.txt

====================================================================================================================================


Dependencies

The project requires the following Python libraries:
PyTorch= used to build and train the Transformer model
SentencePiece =used for BPE tokenization of English and German text
SacreBLEU=used to evaluate translation quality using the BLEU metric
NumPy=used for numerical operations and reproducibility
Pandas=used for dataset preprocessing and handling
KaggleHub=used to download the english german dataset from Kaggle

These dependencies can be installed using pip before running the project

=====================================================================================================================================

Q.] What to expect:
1. The dataset preparation script downloads the english german translation dataset and creates a cleaned file named train_1k.txt containing 1000 sentence pairs 

2. The model script trains a SentencePiece BPE tokenizer and a simplified transformer based Neural Machine Translation model

3. Training runs for 3 epochs and displays the loss after each epoch

4. After training the model is evaluated using the BLEU metric on 500 sentence pairs.

5. The final BLEU score is printed to the console and saved in results/bleu.txt

6. With the provided settings and fixed random seed the BLEU score is expected to be ~46 (in my designed model)

In the output:

Epoch: An epoch represents one complete pass of the entire training dataset through the model. During each epoch the model processes all training examples calculates the loss and updates its parameters to improve performance. Multiple epochs are used so that the model can learn patterns from the data more effectively. In this project the model was trained for 3 epochs meaning the entire dataset was processed 3 times

Loss: Loss is a measure of the difference between the models predicted translations and the actual target translations. A higher loss value indicates more prediction errors while a lower loss value indicates that the model is learning and producing translations closer to the expected output. During training the goal is to minimize the loss value over successive epochs.

BLEU (Bilingual Evaluation Understudy): BLEU is a metric used to measure translation quality by comparing the model's output with the reference translation. A higher BLEU score indicates better translation accuracy.

====================================================================================================================================

NOTE:
1. The original transformer paper Attention Is All You Need reported a BLEU score of approximately 27.3 on the WMT14 englisg german translation benchmark. In this implementation a BLEU score of 46.42 was achieved

Although the obtained BLEU score is higher the results are not directly comparable. The original research used a large scale dataset containing millions of sentence pairs a full transformer architecture with multiple encoder and decoder layers and evaluation on a separate unseen test set

2. This implementation uses only 1000 sentence pairs a simplified transformer model with a single attention block and evaluation on data that was already used during training

The higher BLEU score in this project is mainly due to the smaller dataset and the overlap between training and evaluation data which makes the translation task easier for the model

3. The original Transformer paper was trained on the large WMT14 English–German dataset containing millions of sentence pairs. Training such a model requires powerful GPUs and can take many hours or even days

Since this project was implemented on a laptop with limited computational resources a smaller dataset of 1000 sentence pairs was used

======================================================================================================================================

Simplifications Compared to the Original Transformer:

To keep the implementation simple and suitable for execution on a personal laptop, several components of the original Transformer architecture were omitted. These include:

Multi Head Attention: The original transformer uses multiple attention heads whereas this implementation uses a single attention mechanism

Multiple Encoder and Decoder Layers: The original model contains 6 encoder and 6 decoder layers while this implementation uses only one of each

Masked Self attention: Decoder masking was not implemented. Implementing masking would increase the complexity of the decoder and require additional computations. Since the focus was on demonstrating the basic working principles of the transformer architecture rather than reproducing the complete research model decoder masking was omitted.

Cross-Attention: The decoder does not attend separately to encoder outputs as in the original architecture

Dropout Regularization: Dropout layers used to reduce overfitting were omitted

Beam Search Decoding: Beam search was not implemented because it increases decoding complexity and execution time. Instead simple argmax prediction was used where the model selects the token with the highest probability at each step

Label Smoothing: Label smoothing was not implemented to keep the training process simple. The model uses the standard Cross Entropy Loss provided by PyTorch which is sufficient for demonstrating Transformer training on a small dataset

