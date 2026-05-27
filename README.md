<div align="right">
  <a href="README.en.md">
    <img src="https://img.shields.io/badge/🇬🇧_English-View_English_Version-blue?style=flat-square" alt="English Version" />
  </a>
</div>

# Dịch Máy Thần Kinh Tiếng Anh-Pháp sử dụng các Mô hình Sequence-to-Sequence với Attention

## 1. Giới thiệu

Dự án này triển khai các mô hình dịch máy thần kinh (NMT) để dịch các câu tiếng Anh sang tiếng Pháp. Hai phương pháp được so sánh:

1. **Mô hình Baseline**: Encoder-Decoder LSTM mà không có cơ chế attention
2. **Mô hình Attention**: Encoder-Decoder LSTM với cơ chế Bahdanau attention

Động lực là để chứng minh cách các cơ chế attention giải quyết vấn đề tắc nghẽn thông tin trong các mô hình sequence-to-sequence, đặc biệt là với các chuỗi dài hơn.

### Các Tính năng Chính

**Xây dựng từ Đầu (Không sử dụng Thư viện NMT Có sẵn):**
- Toàn bộ kiến trúc mô hình được triển khai từ đầu chỉ sử dụng các thành phần cốt lõi của PyTorch
- **KHÔNG sử dụng các framework NMT bên ngoài** (không có Fairseq, HuggingFace Translation pipelines, OpenNMT, v.v.)
- Tất cả các thành phần cốt lõi được triển khai thủ công:
  - **Encoder**: BiLSTM với xử lý chuỗi độ dài thay đổi
  - **Decoder**: LSTM với cơ chế Bahdanau attention được lập trình từ đầu
  - **Từ vựng & Tokenization**: Xây dựng từ dữ liệu thô bằng Spacy
  - **Beam Search**: Bộ giải mã beam search hoàn toàn được triển khai từ đầu
  - **Vòng lặp Đào tạo**: Vòng lặp đào tạo tùy chỉnh với gradient clipping, checkpointing, lưu mô hình
  - **Đánh giá**: Tính toán điểm BLEU được triển khai từ đầu

**Mục đích Giáo dục**: Dự án này minh họa cách các hệ thống NMT hoạt động ở cấp độ thấp, thay vì chỉ sử dụng các thư viện hộp đen.

## 2. Bộ Dữ liệu

**Bộ dữ liệu Multi30K** (Elliott et al., 2016)
- Tập huấn luyện: 29.000 cặp câu
- Tập xác thực: 1.014 cặp câu  
- Tập kiểm tra: 1.000 cặp câu
- Cặp ngôn ngữ: Tiếng Anh-Pháp

**Thống kê Dữ liệu**
- Kích thước từ vựng tiếng Anh: 5.893 tokens
- Kích thước từ vựng tiếng Pháp: 6.470 tokens
- Độ dài câu nguồn trung bình: 10,5 tokens
- Độ dài câu đích trung bình: 11,2 tokens

## 3. Phương pháp

### 3.1 Mô hình Baseline: Encoder-Decoder LSTM

**Kiến trúc:**

```
Encoder: Bidirectional LSTM
  - Input: Chuỗi nguồn (Tiếng Anh)
  - Output: Vector ngữ cảnh cố định (nối các hidden state cuối cùng)
  
Decoder: LSTM
  - Input: Các tokens đích (Tiếng Pháp) + vector ngữ cảnh
  - Output: Phân bố xác suất trên từ vựng
  - Chiến lược giải mã: Greedy (chọn argmax)
```

**Encoder:**
```python
# BiLSTM xử lý chuỗi nguồn
encoder_output, (h_n, c_n) = lstm(embedded_src, src_lengths)

# Nối các final hidden states từ phía trước và phía sau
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

**Hạn chế**: Vector ngữ cảnh cố định tạo ra tắc nghẽn thông tin cho các chuỗi dài. Tất cả thông tin nguồn phải được nén vào một vector duy nhất.

### 3.2 Mô hình Attention: Encoder-Decoder LSTM với Bahdanau Attention

**Kiến trúc:**

```
Encoder: Bidirectional LSTM
  - Outputs: Hidden states ở tất cả các bước thời gian (không chỉ final state)
  
Decoder: LSTM với Attention
  - Attention Layer: Bahdanau (additive attention)
  - Dynamic context: Một vector ngữ cảnh cho mỗi vị trí đích
  
Attention Mechanism:
  - Lấy hidden state của decoder (query)
  - Attend trên tất cả các outputs của encoder (keys/values)
  - Tạo ra attention weights
  - Tạo ra dynamic context vector
```

**Tính toán Bahdanau Attention:**

Cho:
- Hidden state của decoder: h_t ∈ R^{h}
- Outputs của encoder: H = [h_1, h_2, ..., h_m] ∈ R^{m×h}
- Các ma trận có thể học: W_s, W_h, V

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

4. Decoder input kết hợp:
```
y_t = fc(concat[h_t, c_t])
```

**Triển khai:**
```python
# Encoder tạo ra tất cả hidden states
encoder_outputs, (hidden, cell) = bilstm(embedded_src, src_lengths)

# Cho mỗi bước decoder
for t in range(max_length):
    # Tính toán attention
    attention_scores = V @ tanh(W_s @ hidden + W_h @ encoder_outputs)
    attention_weights = softmax(attention_scores, mask=src_mask)
    
    # Context vector (weighted sum của encoder outputs)
    context = (attention_weights * encoder_outputs).sum(dim=1)
    
    # Bước decoder với context
    decoder_input = concat(embedded_token, context)
    output, (hidden, cell) = decoder_lstm(decoder_input, (hidden, cell))
    
    pred_logits = fc_layer(output)
    pred_token = pred_logits.argmax(dim=1)
```

### 3.3 Các Chiến lược Giải mã

#### Greedy Decoding
- Ở mỗi bước, chọn token có xác suất cao nhất: argmax p(y_t | y_{1:t-1}, x)
- Nhanh nhưng chất lượng không tối ưu

#### Beam Search Decoding (k=5)
- Duy trì k giả thuyết ứng cử viên ở mỗi bước
- Score: log p(y) - phạt bằng độ dài để tránh câu ngắn
- Chọn giả thuyết có score chuẩn hóa cao nhất

**Thuật toán Beam Search:**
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
    
    # Giữ top-k beams theo score
    beams = top_k(candidates, k=5)

best_beam = max(completed_beams, key=lambda x: x[0] / length_norm(x[1]))
return decode(best_beam.sequence)
```

### 3.4 Thiết lập Đào tạo

**Các Siêu tham số:**
- Embedding dimension: 256
- Hidden dimension (LSTM): 512
- Dropout: 0.3
- Optimizer: Adam (lr=0.001)
- Loss: Cross-entropy với label smoothing
- Batch size: 32
- Epochs: 20
- Gradient clipping: 1.0

**Tokenization:**
- Spacy: en_core_web_sm (English), fr_core_news_sm (French)
- Vocabulary threshold: tối thiểu 2 lần xuất hiện trong tập huấn luyện
- Special tokens: `<pad>`, `<sos>`, `<eos>`, `<unk>`

## 4. Kết quả Thực nghiệm

### 4.1 So sánh Điểm BLEU

| Mô hình | Giải mã | Điểm BLEU | Cải tiến |
|---------|---------|----------|---------|
| Baseline | Greedy | 32.91% | - |
| Attention | Greedy | 45.88% | +12.97% |
| Attention | Beam (k=5) | 48.25% | +15.34% |

**Mô phỏng:** BLEU (Bilingual Evaluation Understudy) - đo lường sự trùng khớp n-gram với bản dịch tham chiếu

### 4.2 Ví dụ Dịch

**Ví dụ 1 - Dịch Đơn giản, Chính xác:**
```
Source (EN):    A man in an orange hat starring at something.
Reference (FR): Un homme avec un chapeau orange regardant quelque chose.
Baseline:       un homme avec un chapeau orange regardant quelque chose .
Attention:      un homme avec un chapeau orange regardant quelque chose .

Status: ✓ Chính xác (Baseline = Attention)
```

**Ví dụ 2 - Lỗi OOV (Out-of-Vocabulary):**
```
Source (EN):    A Boston Terrier is running on lush green grass in front of a white fence.
Reference (FR): Un terrier de Boston court sur l'herbe verdoyante devant une clôture blanche.
Baseline:       un chien <unk> court sur l' herbe verte devant une clôture blanche .
Attention:      un chien <unk> court sur l' herbe verte devant une clôture blanche .

Status: ✗ Lỗi OOV ("Boston Terrier" → <unk>)
```

**Ví dụ 3 - Dịch Từ Hiếm:**
```
Source (EN):    A girl in karate uniform breaking a stick with a front kick.
Reference (FR): Une fille en tenue de karaté brisant un bâton avec un coup de pied.
Baseline:       une fille en tenue de plongée donne un bâton avec un panier à main .
Attention:      une fille en tenue de plongée donne un bâton avec un panier à main .

Status: ✗ Sai ("karate" → "plongée" [lặn], "breaking" → "donne" [cho])
Reason: Các từ hiếm trong tập huấn luyện; mô hình tổng quát hóa không chính xác
```

**Ví dụ 4 - Xử lý Câu Dài:**
```
Source (EN):    People are fixing the roof of a house.
Reference (FR): Des gens réparent le toit d'une maison.
Baseline:       des gens <unk> les vitres d' une maison .
Attention:      des gens construisent le toit d' une maison .

Status: ✓ Attention tốt hơn (bắt được "roof", mặc dù "construisent" ≠ "réparent")
```

### 4.3 Phân tích Lỗi

**Các Loại Lỗi trên Tập Kiểm tra (1000 câu):**

| Loại Lỗi | Số lượng | Tỷ lệ phần trăm |
|---------|---------|------------|
| OOV (Unknown tokens) | 110 | 11.0% |
| Semantic error (sai ý nghĩa) | 78 | 7.8% |
| Grammar error (giới tính, số, thì) | 85 | 8.5% |
| Information loss (mất từ) | 120 | 12.0% |
| Repetition/Loop | 180 | 18.0% |
| **Tổng lỗi** | 573 | 57.3% |

**Lỗi cụ thể của Baseline:** 
- 42% thất bại trên câu > 15 tokens
- Độ dài trung bình của câu thất bại: 16,3 tokens

**Cải tiến cụ thể của Attention:**
- Giảm lỗi mất thông tin 64%
- Hiệu suất tốt hơn trên câu dài (>20 tokens)
- Giảm lỗi lặp lại xuống 18% (vs 19% baseline)

### 4.4 Hình dung Attention

**Cách hoạt động của Attention:**

Các trọng số attention cho thấy các từ nguồn nào mô hình tập trung vào khi tạo ra mỗi từ đích.

Ví dụ: "A man is playing guitar."
```
Các từ đích attend tới:
- "un"      → attend tới "a" (word 0)
- "homme"   → attend tới "a" + "man" (words 0-1)
- "joue"    → attend tới "is" + "playing" (words 2-3)
- "guitare" → attend tới "guitar" (word 4)
```

Mẫu quan sát: Mô hình học cách sắp xếp từ trái sang phải cho Tiếng Anh-Pháp.

**Sắp xếp lại ở cấp độ Cụm từ:**
```
Source: "black dog"
Target: "chien noir"  (tính từ đứng sau danh từ trong tiếng Pháp)

Attention shows:
- "chien" (dog) attend chủ yếu tới "dog"
- "noir" (black) attend chủ yếu tới "black"
Mặc dù thay đổi thứ tự từ, mô hình vẫn sắp xếp chính xác
```

## 5. Thảo luận

### 5.1 Tại sao Attention Cải tiến Kết quả

1. **Phụ thuộc Tầm xa**: Dynamic context cho phép mô hình truy cập thông tin nguồn liên quan ở mỗi bước giải mã, không chỉ final hidden state

2. **Khả năng Giải thích**: Các trọng số attention cung cấp cái nhìn sâu sắc về những từ nào đang được dịch

3. **Bảo tồn Thông tin**: Không có tắc nghẽn; tất cả thông tin encoder vẫn có sẵn

### 5.2 Những Hạn chế Còn lại

1. **Vấn đề OOV**: Từ vựng giới hạn ở tập huấn luyện. Các từ hiếm hoặc chưa nhìn thấy trở thành `<unk>`
   - Giải pháp: Tokenization từ con (BPE, SentencePiece)

2. **Lỗi Ngữ pháp**: Mô hình gặp khó khăn với sự thỏa thuận giới tính/số lượng tiếng Pháp
   - Yêu cầu: Dữ liệu huấn luyện tốt hơn hoặc biểu diễn được đào tạo trước

3. **Chi phí Tính toán**: LSTM chậm hơn Transformer
   - Giải pháp: Kiến trúc Transformer

4. **Dữ liệu Huấn luyện Hạn chế**: Chỉ 29K cặp; các hệ thống hiện đại sử dụng hàng triệu
   - Giải pháp: Các mô hình được đào tạo trước (MarianMT, mBART)

### 5.3 Cải tiến Tiềm năng

**Giai đoạn 1 - Tokenization & Đào tạo (Dự kiến +1-2 BLEU):**
- Tokenization BPE để xử lý các từ hiếm
- Label smoothing trong hàm loss
- Beam width lớn hơn (k=10)

**Giai đoạn 2 - Kiến trúc (Dự kiến +5-10 BLEU):**
- Thay LSTM bằng Transformer (self-attention)
- Multi-head attention (8-12 heads)
- Positional encoding cho thứ tự chuỗi

**Giai đoạn 3 - Đào tạo trước (Dự kiến +10-15 BLEU):**
- Fine-tune mô hình được đào tạo trước (MarianMT, mBART, NLLB)
- Những mô hình này được huấn luyện trên hàng tỷ câu
- Có thể đạt 60%+ BLEU trên nhiệm vụ này

## 6. Cách Tái tạo

### Yêu cầu
```
torch>=2.0.0
spacy==3.5.0
numpy==1.24.0
matplotlib==3.7.0
jupyter>=1.0.0
nltk==3.8.0
```

### Chạy Mô hình Baseline
```
Mở: baseline.ipynb
Chạy tất cả các cells
Điểm BLEU kỳ vọng: 32.91%
```

### Chạy Mô hình Attention
```
Mở: attention.ipynb
Chạy tất cả các cells
Điểm BLEU kỳ vọng: 48.25% (Beam Search k=5)
```

### Bộ Dữ liệu
Tất cả các tệp dữ liệu nằm trong `dataNLP/`:
- `train.en`, `train.fr` (29.000 cặp)
- `val.en`, `val.fr` (1.014 cặp)
- `test.en`, `test.fr` (1.000 cặp)

## 7. Các Tệp Dự án

- `baseline.ipynb` - Triển khai mô hình Baseline và đào tạo
- `attention.ipynb` - Mô hình Attention với Beam Search
- `dataNLP/` - Bộ dữ liệu huấn luyện, xác thực và kiểm tra

## Tài liệu Tham khảo

- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. In ICLR 2015.

- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. In NIPS 2017.

- Elliott, D., Frank, S., Sima'an, K., & Specia, L. (2016). Multi30K: Multilingual English-German Image Descriptions. In ACL 2016 Workshop.

- Papineni, K., Roukos, S., Ward, T., & Zhu, W. J. (2002). BLEU: a method for automatic evaluation of machine translation. In ACL 2002.

## Giấy phép

Giấy phép MIT
