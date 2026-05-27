<div align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/🇻🇳_Tiếng_Việt-View_Vietnamese_Version-blue?style=flat-square" alt="Vietnamese Version" />
  </a>
</div>

# English-French Neural Machine Translation using Sequence-to-Sequence Models with Attention

## 1. Introduction

This project implements neural machine translation (NMT) models for translating English sentences to French. Two approaches are compared:

1. **Baseline Model**: Encoder-Decoder LSTM without attention mechanism
2. **Attention Model**: Encoder-Decoder LSTM with Bahdanau attention mechanism

The motivation is to demonstrate how attention mechanisms address the information bottleneck problem in sequence-to-sequence models, particularly for longer sequences.

### Key Features

 **Built From Scratch (No Pre-built NMT Libraries):**
- Entire model architecture implemented from scratch using only PyTorch core components
- **NO external NMT frameworks** used (no Fairseq, HuggingFace Translation pipelines, OpenNMT, etc.)
- All core components manually implemented:
  - **Encoder**: BiLSTM with variable length sequence handling
  - **Decoder**: LSTM with Bahdanau attention mechanism programmed from scratch
  - **Vocabulary & Tokenization**: Built from raw data using Spacy
  - **Beam Search**: Full beam search decoder implemented from ground up
  - **Training Loop**: Custom training loop with gradient clipping, checkpointing, model saving
  - **Evaluation**: BLEU score calculation implemented from scratch

 **Educational Purpose**: This project demonstrates how NMT systems work at a low level, rather than simply using black-box libraries.

## 2. Dataset

**Multi30K Dataset** (Elliott et al., 2016)
- Training set: 29,000 sentence pairs
- Validation set: 1,014 sentence pairs  
- Test set: 1,000 sentence pairs
- Language pair: English-French

**Data Statistics**
- English vocabulary size: 5,893 tokens
- French vocabulary size: 6,470 tokens
- Average source sentence length: 10.5 tokens
- Average target sentence length: 11.2 tokens

## 3. Methodology

### 3.1 Baseline Model: Encoder-Decoder LSTM

**Architecture:**

```
Encoder: Bidirectional LSTM
  - Input: Source sequence (English)
  - Output: Fixed context vector (concatenation of final hidden states)
  
Decoder: LSTM
  - Input: Target tokens (French) + context vector
  - Output: Probability distribution over vocabulary
  - Decoding strategy: Greedy (select argmax)
```

**Encoder:**
```python
# Bidirectional LSTM processes source sequence
encoder_output, (h_n, c_n) = lstm(embedded_src, src_lengths)

# Concatenate forward and backward final states
context = torch.cat([h_n[0], h_n[1]], dim=1)  # [batch_size, 2*hidden_dim]
```

**Decoder (Greedy):**
```python
for t in range(max_length):
    output, (hidden, cell) = decoder_lstm(embedded_token, (hidden, cell))
    pred_logits = fc_layer(output)
    pred_token = pred_logits.argmax(dim=1)
    
    if pred_token == EOS_TOKEN:
        break
```

**Limitation**: The fixed context vector creates an information bottleneck for long sequences. All source information must be compressed into a single vector.

### 3.2 Attention Model: Encoder-Decoder LSTM with Bahdanau Attention

**Architecture:**

```
Encoder: Bidirectional LSTM
  - Outputs: Hidden states at all time steps (not just final state)
  
Decoder: LSTM with Attention
  - Attention Layer: Bahdanau (additive attention)
  - Dynamic context: One context vector per target position
  
Attention Mechanism:
  - Takes decoder hidden state (query)
  - Attends over all encoder outputs (keys/values)
  - Generates attention weights
  - Creates dynamic context vector
```

**Bahdanau Attention Computation:**

Given:
- Decoder hidden state: h_t ∈ R^{h}
- Encoder outputs: H = [h_1, h_2, ..., h_m] ∈ R^{m×h}
- Learnable matrices: W_s, W_h, V

1. Attention scores (energy):
```
e_ij = V^T tanh(W_s * h_j + W_h * h_t)
```

2. Attention weights (softmax):
```
α_ij = exp(e_ij) / Σ_k exp(e_ik)
```

3. Context vector (weighted sum):
```
c_t = Σ_j α_ij * h_j
```

4. Decoder input combines:
```
y_t = fc(concat[h_t, c_t])
```

**Implementation:**
```python
# Encoder produces all hidden states
encoder_outputs, (hidden, cell) = bilstm(embedded_src, src_lengths)

# For each decoder step
for t in range(max_length):
    # Compute attention
    attention_scores = V @ tanh(W_s @ hidden + W_h @ encoder_outputs)
    attention_weights = softmax(attention_scores, mask=src_mask)
    
    # Context vector (weighted sum of encoder outputs)
    context = (attention_weights * encoder_outputs).sum(dim=1)
    
    # Decoder step with context
    decoder_input = concat(embedded_token, context)
    output, (hidden, cell) = decoder_lstm(decoder_input, (hidden, cell))
    
    pred_logits = fc_layer(output)
    pred_token = pred_logits.argmax(dim=1)
```

### 3.3 Decoding Strategies

#### Greedy Decoding
- At each step, select token with maximum probability: argmax p(y_t | y_{1:t-1}, x)
- Fast but suboptimal for quality

#### Beam Search Decoding (k=5)
- Maintain k candidate hypotheses at each step
- Score: log p(y) - penalize by length to avoid short sentences
- Select hypothesis with highest normalized score

**Beam Search Algorithm:**
```
beams = [(score=0.0, sequence=[SOS], hidden, cell)]

for step in range(max_length):
    candidates = []
    
    for each beam in beams:
        if beam.last_token == EOS:
            add to completed_beams
            continue
        
        decoder_output, new_hidden, new_cell = decode_step(beam)
        
        for top_k tokens:
            new_score = beam.score + log_prob(token)
            new_beam = (new_score, sequence + [token], new_hidden, new_cell)
            candidates.append(new_beam)
    
    # Keep top-k beams by score
    beams = top_k(candidates, k=5)

best_beam = max(completed_beams, key=lambda x: x[0] / length_norm(x[1]))
return decode(best_beam.sequence)
```

### 3.4 Training Setup

**Hyperparameters:**
- Embedding dimension: 256
- Hidden dimension (LSTM): 512
- Dropout: 0.3
- Optimizer: Adam (lr=0.001)
- Loss: Cross-entropy with label smoothing
- Batch size: 32
- Epochs: 20
- Gradient clipping: 1.0

**Tokenization:**
- Spacy: en_core_web_sm (English), fr_core_news_sm (French)
- Vocabulary threshold: minimum 2 occurrences in training set
- Special tokens: `<pad>`, `<sos>`, `<eos>`, `<unk>`

## 4. Experimental Results

### 4.1 BLEU Score Comparison

| Model | Decoding | BLEU Score | Improvement |
|-------|----------|-----------|------------|
| Baseline | Greedy | 32.91% | - |
| Attention | Greedy | 45.88% | +12.97% |
| Attention | Beam (k=5) | 48.25% | +15.34% |

**Metric:** BLEU (Bilingual Evaluation Understudy) - measures n-gram overlap with reference translation

### 4.2 Translation Examples

**Example 1 - Simple, Correct Translation:**
```
Source (EN):    A man in an orange hat starring at something.
Reference (FR): Un homme avec un chapeau orange regardant quelque chose.
Baseline:       un homme avec un chapeau orange regardant quelque chose .
Attention:      un homme avec un chapeau orange regardant quelque chose .

Status: ✓ Correct (Baseline = Attention)
```

**Example 2 - OOV (Out-of-Vocabulary) Error:**
```
Source (EN):    A Boston Terrier is running on lush green grass in front of a white fence.
Reference (FR): Un terrier de Boston court sur l'herbe verdoyante devant une clôture blanche.
Baseline:       un chien <unk> court sur l' herbe verte devant une clôture blanche .
Attention:      un chien <unk> court sur l' herbe verte devant une clôture blanche .

Status: ✗ OOV Error ("Boston Terrier" → <unk>)
```

**Example 3 - Rare Word Translation:**
```
Source (EN):    A girl in karate uniform breaking a stick with a front kick.
Reference (FR): Une fille en tenue de karaté brisant un bâton avec un coup de pied.
Baseline:       une fille en tenue de plongée donne un bâton avec un panier à main .
Attention:      une fille en tenue de plongée donne un bâton avec un panier à main .

Status: ✗ Wrong ("karate" → "plongée" [diving], "breaking" → "donne" [gives])
Reason: Rare words in training set; model generalizes incorrectly
```

**Example 4 - Long Sentence Handling:**
```
Source (EN):    People are fixing the roof of a house.
Reference (FR): Des gens réparent le toit d'une maison.
Baseline:       des gens <unk> les vitres d' une maison .
Attention:      des gens construisent le toit d' une maison .

Status: ✓ Attention better (captures "roof", though "construisent" ≠ "réparent")
```

### 4.3 Error Analysis

**Error Categories on Test Set (1000 sentences):**

| Error Type | Count | Percentage |
|-----------|-------|-----------|
| OOV (Unknown tokens) | 110 | 11.0% |
| Semantic error (wrong meaning) | 78 | 7.8% |
| Grammar error (gender, number, tense) | 85 | 8.5% |
| Information loss (missing words) | 120 | 12.0% |
| Repetition/Loop | 180 | 18.0% |
| **Total errors** | 573 | 57.3% |

**Baseline-specific errors:** 
- 42% fail on sentences > 15 tokens
- Mean length of failed sentences: 16.3 tokens

**Attention-specific improvements:**
- Reduces information loss errors by 64%
- Better performance on long sentences (>20 tokens)
- Reduces repetition errors to 18% (vs 19% baseline)

### 4.4 Attention Visualization

**How Attention Works:**

The attention weights show which source words the model focuses on when generating each target word.

Example: "A man is playing guitar."
```
Target words attend to:
- "un"      → attends to "a" (word 0)
- "homme"   → attends to "a" + "man" (words 0-1)
- "joue"    → attends to "is" + "playing" (words 2-3)
- "guitare" → attends to "guitar" (word 4)
```

Pattern observed: Model learns monotonic left-to-right alignment for English-French.

**Phrase-level Reordering:**
```
Source: "black dog"
Target: "chien noir"  (adjective moves after noun in French)

Attention shows:
- "chien" (dog) attends mostly to "dog"
- "noir" (black) attends mostly to "black"
Despite word order change, model aligns correctly
```

## 5. Discussion

### 5.1 Why Attention Improves Results

1. **Long-range Dependencies**: Dynamic context allows model to access relevant source information at each decoding step, not just final hidden state

2. **Interpretability**: Attention weights provide insight into which words are being translated

3. **Information Preservation**: No bottleneck; all encoder information remains available

### 5.2 Remaining Limitations

1. **OOV Problem**: Vocabulary limited to training set. Rare or unseen words become `<unk>`
   - Solution: Subword tokenization (BPE, SentencePiece)

2. **Grammar Errors**: Model struggles with French gender/number agreement
   - Requires: Better training data or pre-trained representations

3. **Computational Cost**: LSTM slower than Transformer
   - Solution: Transformer architecture

4. **Limited Training Data**: Only 29K pairs; modern systems use millions
   - Solution: Pre-trained models (MarianMT, mBART)

### 5.3 Potential Improvements

**Phase 1 - Tokenization & Training (Expected +1-2 BLEU):**
- BPE tokenization to handle rare words
- Label smoothing in loss function
- Larger beam width (k=10)

**Phase 2 - Architecture (Expected +5-10 BLEU):**
- Replace LSTM with Transformer (self-attention)
- Multi-head attention (8-12 heads)
- Positional encoding for sequence order

**Phase 3 - Pre-training (Expected +10-15 BLEU):**
- Fine-tune pre-trained model (MarianMT, mBART, NLLB)
- These are trained on billions of sentences
- Would likely reach 60%+ BLEU on this task

## 6. How to Reproduce

### Requirements
```
torch>=2.0.0
spacy==3.5.0
numpy==1.24.0
matplotlib==3.7.0
jupyter>=1.0.0
nltk==3.8.0
```

### Run Baseline Model
```
Open: test.ipynb
Run all cells
Expected BLEU: 32.91%
```

### Run Attention Model
```
Open: attention.ipynb
Run all cells
Expected BLEU: 48.25% (Beam Search k=5)
```

### Dataset
All data files located in `dataNLP/`:
- `train.en`, `train.fr` (29,000 pairs)
- `val.en`, `val.fr` (1,014 pairs)
- `test.en`, `test.fr` (1,000 pairs)

## 7. Project Files

- `test.ipynb` - Baseline model implementation and training
- `attention.ipynb` - Attention model with Beam Search
- `dataNLP/` - Training, validation, and test datasets

## References

- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. In ICLR 2015.

- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. In NIPS 2017.

- Elliott, D., Frank, S., Sima'an, K., & Specia, L. (2016). Multi30K: Multilingual English-German Image Descriptions. In ACL 2016 Workshop.

- Papineni, K., Roukos, S., Ward, T., & Zhu, W. J. (2002). BLEU: a method for automatic evaluation of machine translation. In ACL 2002.

## License

MIT License
