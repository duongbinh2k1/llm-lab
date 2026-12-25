# MLP SwiGLU trong khối decoder

Mục 5.2, bài 1 đã dạy khối feed-forward có cổng: $\text{FFN}(x) = \big(\text{SiLU}(x W_\text{gate}) \odot x W_\text{up}\big) W_\text{down}$, không bias, độ rộng $d_\text{ff} \approx \tfrac{8}{3} d$ để giữ $8d^2$ tham số như FFN $4d$ thường, quy tắc làm tròn của Llama cho 11 008 (Llama 2 7B) và 14 336 (Llama 3 8B), backward qua cổng, và lý do FFN chiếm 2/3 tham số của một lớp MHA.

Ở đây MLP được nhìn như một thành phần của khối decoder thật: tên của các ma trận trong từng bộ code, độ rộng mà các mô hình gần đây thật sự chọn, phần tham số và tính toán của MLP khi attention dùng GQA và khi ngữ cảnh dài ra, cách gộp hai phép chiếu thành một, và cách chia MLP cho nhiều GPU.

Bài tập viết MLP SwiGLU theo đúng tên của Hugging Face, bản gộp `gate_up_proj` và phép chuyển qua lại giữa hai bản, cùng các hàm đếm tham số và FLOP của một lớp từ config, kiểm tra bằng bộ đếm FLOP của PyTorch.

## Ba phép chiếu và tên của chúng

Trong code của Hugging Face, MLP của Llama, Mistral và Qwen có ba lớp `nn.Linear` không bias:

```python
def forward(self, x):
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

`gate_proj` và `up_proj` đi từ $d$ lên $d_\text{ff}$; `down_proj` đi từ $d_\text{ff}$ về $d$. Trọng số của `nn.Linear` lưu theo dạng `(out_features, in_features)`, nên `gate_proj.weight` có dạng $(d_\text{ff}, d)$ và là $W_\text{gate}^\top$ trong công thức trên.

Code gốc của Meta cho Llama 3 dùng tên khác: `w2(F.silu(w1(x)) * w3(x))`. Như vậy `w1` là gate, `w3` là up và `w2` là down: số thứ tự không theo thứ tự tính. Một script chuyển đổi checkpoint chép nhầm `w2` vào `up_proj` sẽ bị báo lỗi ngay, vì `w2` có dạng $(d, d_\text{ff})$ còn `up_proj` có dạng $(d_\text{ff}, d)$. Chép nhầm `w1` và `w3` cho nhau thì không có lỗi nào: hai ma trận cùng dạng $(d_\text{ff}, d)$, và mô hình chỉ sinh ra văn bản kém đi. Hai phép chiếu không đối xứng, vì SiLU chỉ áp lên nhánh gate.

:::question meta-names

## Độ rộng của các mô hình thật

Quy tắc $\tfrac{8}{3}$ là điểm xuất phát, không phải luật. Độ rộng lấy từ `intermediate_size` trong `config.json`:

| Mô hình | $d$ | $d_\text{ff}$ | $d_\text{ff}/d$ |
|---|---|---|---|
| Llama 2 7B, OLMo 2 7B | 4 096 | 11 008 | 2,69 |
| Qwen3 8B | 4 096 | 12 288 | 3,00 |
| Llama 3 8B, Mistral 7B | 4 096 | 14 336 | 3,50 |
| Llama 3.2 1B | 2 048 | 8 192 | 4,00 |
| Qwen2.5 7B | 3 584 | 18 944 | 5,29 |

Gemma 7B dùng GeGLU (cổng GELU) với $d_\text{ff} = 24\,576 = 8d$. Config của nó ghi `hidden_act: gelu`, nhưng `GemmaConfig` của `transformers` coi đó là giá trị cũ, đổi thành `gelu_pytorch_tanh` (GELU xấp xỉ bằng tanh, thứ Gemma thật sự dùng) và in một cảnh báo. Một bản cài đặt đọc thẳng `hidden_act` sẽ dùng GELU chính xác, một hàm khác với hàm mà mô hình được huấn luyện. Các mô hình sau Llama 2 có xu hướng rộng hơn $\tfrac{8}{3}$, và Llama 3 8B đạt độ rộng của mình bằng hệ số `ffn_dim_multiplier = 1,3` của mục 5.2, bài 1. Khi viết code cho một họ mô hình, đọc `intermediate_size` từ config; đừng tính lại từ $d$.

:::question width-order

## Phần tham số của MLP khi attention dùng GQA

Mục 5.2, bài 1 tính phần 2/3 cho attention MHA với bốn ma trận $d \times d$. Với GQA (mục 8.3–8.6, bài 3), $W_K$ và $W_V$ chỉ có $H_{kv} \cdot d_{head}$ cột, nên attention nhỏ đi và MLP chiếm nhiều hơn. Một lớp có

$$P_\text{attn} = 2\, d\, H d_{head} + 2\, d\, H_{kv} d_{head}, \qquad P_\text{mlp} = 3\, d\, d_\text{ff}, \qquad P_\text{norm} = 2d$$

Llama 3 8B ($d = 4\,096$, $H = 32$, $H_{kv} = 8$, $d_{head} = 128$, $d_\text{ff} = 14\,336$): $P_\text{attn} = 2 \cdot 4\,096 \cdot 4\,096 + 2 \cdot 4\,096 \cdot 1\,024 = 41\,943\,040$, $P_\text{mlp} = 3 \cdot 4\,096 \cdot 14\,336 = 176\,160\,768$, cộng $8\,192$ tham số chuẩn hóa: $218\,112\,000$ mỗi lớp, MLP chiếm **80,8 %**. Tính như vậy cho các mô hình trong bảng:

| Mô hình | Attention mỗi lớp | MLP mỗi lớp | Phần của MLP |
|---|---|---|---|
| Llama 2 7B (MHA) | 67 108 864 | 135 266 304 | 66,8 % |
| Qwen3 8B (GQA 32/8) | 41 943 040 | 150 994 944 | 78,3 % |
| Llama 3 8B (GQA 32/8) | 41 943 040 | 176 160 768 | 80,8 % |
| Llama 3.2 1B (GQA 32/8) | 10 485 760 | 50 331 648 | 82,8 % |
| Qwen2.5 7B (GQA 28/4, có bias Q, K, V) | 29 364 736 | 203 685 888 | 87,4 % |

Qwen2.5 có bias cho Q, K và V (`bias=True` viết cố định trong code của Qwen2, không có khóa nào trong config; Qwen3 bỏ chúng): $3\,584 + 2 \cdot 512 = 4\,608$ tham số mỗi lớp, rất nhỏ nhưng phải đếm nếu muốn khớp tổng công bố. Mỗi dòng trong bảng, cộng embedding, lớp đầu ra và các lớp chuẩn hóa, cho đúng tổng tham số mà Hugging Face công bố cho checkpoint đó (bài 3).

Trên cả mô hình Llama 3 8B, MLP có $32 \cdot 176\,160\,768 = 5\,637\,144\,576$ tham số, 70,2 % của tổng; attention 16,7 %; embedding và lớp đầu ra 13,1 %.

Đây là con số quyết định tốc độ decode: ở batch 1, mỗi token sinh ra phải đọc toàn bộ trọng số từ bộ nhớ, và ở BF16 phần của MLP là $5\,637\,144\,576 \cdot 2$ byte $\approx 10{,}5$ GiB trong khoảng 15,0 GiB trọng số. Mỗi byte đó chỉ được dùng cho 1 FLOP (một phép nhân và một phép cộng trên hai byte), nên decode bị giới hạn bởi băng thông bộ nhớ (mục 14, bài 3 và mục 17.1). Lượng tử hóa trọng số (mục 21.1) giảm số byte này trước tiên.

:::question mlp-share

## FLOP mỗi token và độ dài ngữ cảnh

Ở forward, mỗi trọng số của một phép nhân ma trận tốn 2 FLOP cho mỗi token (một nhân, một cộng). Một token nhìn $n$ key còn tốn thêm phần **lõi attention**: $q k^\top$ cho mỗi head là $2 n d_{head}$ FLOP, tổng có trọng số các vector value thêm chừng đó, tức $4 n H d_{head}$ mỗi lớp. Với Llama 3 8B, mỗi lớp mỗi token:

$$\underbrace{2 P_\text{attn} = 83\,886\,080}_\text{phép chiếu Q, K, V, O} \qquad \underbrace{2 P_\text{mlp} = 352\,321\,536}_\text{MLP} \qquad \underbrace{4 \cdot n \cdot 4\,096 = 16\,384\, n}_\text{lõi attention}$$

| Ngữ cảnh $n$ | Phép chiếu attention | Lõi attention | MLP |
|---|---|---|---|
| 1 024 | 18,5 % | 3,7 % | 77,8 % |
| 4 096 | 16,7 % | 13,3 % | 70,0 % |
| 8 192 | 14,7 % | 23,5 % | 61,8 % |
| 32 768 | 8,6 % | 55,2 % | 36,2 % |
| 131 072 | 3,2 % | 83,1 % | 13,6 % |

Lõi attention bằng MLP khi $16\,384\, n = 352\,321\,536$, tức $n = 21\,504$, và bằng mọi phép nhân với trọng số cộng lại khi $n = 26\,624$. Với MHA, lõi attention bằng các phép chiếu Q, K, V, O ở $n = 2d$ (mục 8.3–8.6, bài 1); GQA làm các phép chiếu nhỏ đi, nên với Llama 3 8B điểm đó lùi về $n = 83\,886\,080 / 16\,384 = 5\,120$.

Dưới vài nghìn token, MLP là phần tính toán chính; đó là ngữ cảnh của gần như mọi bước huấn luyện và của prompt ngắn. Với ngữ cảnh 131 072 token, lõi attention chiếm hơn 4/5 tính toán của mỗi token cuối chuỗi. Bảng tính cho một token ở vị trí $n$; khi prefill cả chuỗi $n$ token với mask nhân quả, trung bình mỗi token chỉ nhìn khoảng $n/2$ key (mục 8.3–8.6, bài 2), nên điểm cân bằng của prefill nằm ở khoảng gấp đôi.

Bảng chỉ đếm FLOP. Phần trăm thời gian còn phụ thuộc vào việc mỗi phần bị giới hạn bởi tính toán hay băng thông, và lõi attention khi decode đọc KV cache với rất ít FLOP mỗi byte (mục 8.3–8.6, bài 3). Hàm `layer_flops_per_token` của bài tập cho đúng các con số trên, và test so phần MLP và lõi attention với `torch.utils.flop_counter.FlopCounterMode` chạy trên module thật.

:::question flop-crossover

## Gộp gate và up thành một phép nhân

`gate_proj` và `up_proj` nhận cùng một đầu vào. Xếp hai ma trận chồng lên nhau theo hàng được một ma trận $(2 d_\text{ff}, d)$, và một phép nhân cho cả hai kết quả:

```python
gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
return self.down_proj(F.silu(gate) * up)
```

Đây là cách MLP của Phi-3 được viết trong `transformers` (checkpoint của Phi-3 lưu sẵn `gate_up_proj`), và cách vLLM chạy Llama: nó tạo một lớp `gate_up_proj` và khi nạp checkpoint thì chép `gate_proj` vào nửa 0, `up_proj` vào nửa 1. Số FLOP không đổi; thứ thay đổi là số kernel (một thay vì hai), số lần đọc $x$ (một thay vì hai), và hình dạng của phép nhân: chiều đầu ra $2 d_\text{ff} = 28\,672$ thay vì hai lần 14 336, cho kernel nhân ma trận nhiều khối việc hơn trong một lần chạy. Lợi ích về tốc độ thường rất nhỏ khi mỗi phép đã đủ lớn (đo ở mục 13.2, bài 3).

Quy ước thứ tự là một phần của định dạng. Phi-3 đặt gate ở nửa đầu; một bản cài đặt đặt up ở nửa đầu sẽ đọc cùng checkpoint thành một hàm khác, mà không có lỗi shape nào. Phép chuyển giữa hai bản là chính xác: `cat` theo hàng rồi cắt lại cho đúng từng bit trọng số ban đầu, và đầu ra chỉ có thể chênh ở bit cuối do thứ tự cộng bên trong kernel khác nhau (mục 2.6, bài 2).

## Chia MLP cho nhiều GPU

Khi một lớp không vừa hay không đủ nhanh trên một GPU, tensor parallelism (song song hóa theo tensor) chia từng ma trận cho nhiều GPU. Với MLP, Megatron-LM (Shoeybi và cộng sự, 2019) chia ma trận thứ nhất theo **cột** của đầu ra và ma trận thứ hai theo **hàng** của đầu vào: mỗi GPU tính một khoảng $d_\text{ff}/t$ unit của riêng nó, áp hàm kích hoạt tại chỗ (vì hàm kích hoạt áp từng phần tử), nhân với phần $W_\text{down}$ tương ứng, và chỉ cần một phép cộng giữa các GPU (all-reduce) ở cuối.

Code của Meta cho Llama 3 khai báo đúng như vậy: `w1` và `w3` là `ColumnParallelLinear`, `w2` là `RowParallelLinear`. Mục 23.1, bài 2 cài đặt và đo phép chia này.

Với cổng, mỗi GPU phải nhận phần gate **và** phần up của cùng các unit. Cắt ma trận gộp $[W_\text{gate}; W_\text{up}]$ làm đôi theo hàng thì GPU thứ nhất nhận toàn gate, GPU thứ hai toàn up, và không GPU nào tính được $\text{SiLU}(\text{gate}) \odot \text{up}$. Cách đúng là cắt gate và up riêng rồi ghép từng cặp; vLLM làm việc đó khi nạp, theo chỉ số nửa 0 và nửa 1 ở trên. Làm tròn $d_\text{ff}$ lên bội của 256 hay 1 024 (mục 5.2, bài 1) cũng giúp chia đều cho số GPU.

:::question tp-split

**MoE thay MLP, không thay attention.** Mục 5.2, bài 1 đã nêu lý do: MLP áp riêng cho từng token, nên mixture-of-experts chọn cho mỗi token vài MLP "chuyên gia" trong nhiều MLP, tăng tổng tham số mà giữ nguyên FLOP mỗi token (mục 8.10; chia expert ra nhiều GPU ở mục 23.1, bài 3). Hai bảng tham số và FLOP ở trên thêm lý do định lượng: phần lớn tham số và, ở ngữ cảnh ngắn, phần lớn FLOP nằm ở MLP, nên đây là chỗ thay có lợi nhất.

:::question mlp-facts

## Bài tập

Bài tập dùng PyTorch trên CPU:

- `llama_ffn_dim`: quy tắc độ rộng của Llama (cắt bớt, nhân hệ số, làm tròn lên).
- `swiglu_forward` và `fused_swiglu_forward`: forward của `SwiGLUMLP` (tên của Hugging Face) và `FusedSwiGLUMLP` (gate ở nửa đầu của `gate_up_proj`).
- `fuse_gate_up` và `split_gate_up`: chuyển qua lại giữa hai bản, không dùng chung vùng nhớ với module gốc.
- `layer_param_counts`, `layer_flops_per_token` và `mlp_flop_fraction`: tham số và FLOP của một lớp từ config, kể cả GQA, `head_dim` tường minh và bias của Q, K, V.

Test kiểm tra kết quả so với công thức độc lập, rằng hai bản cho cùng đầu ra và cùng số FLOP đo bằng `FlopCounterMode`, các con số 41 943 040, 176 160 768 và 21 504 của bài, và rằng lõi attention đếm bằng công thức khớp bộ đếm FLOP trên `F.scaled_dot_product_attention`.

:::exercise swiglu-mlp

## Tóm tắt

- Đọc $d_\text{ff}$ từ `intermediate_size`, đừng tính lại từ $d$: tỉ lệ $\tfrac{8}{3}$ chỉ là điểm xuất phát.
- GQA thu nhỏ attention, nên MLP chiếm khoảng 80,8 % tham số mỗi lớp của Llama 3 8B, và phần lớn byte trọng số phải đọc khi decode.
- FLOP của MLP cố định theo token, còn lõi attention tăng theo số key: ngữ cảnh ngắn thì MLP là phần tính toán chính, ngữ cảnh rất dài thì lõi attention.
- Gate và up cùng dạng nhưng không đối xứng. Chép nhầm chúng cho nhau không gây lỗi shape; chia ma trận gộp cho nhiều GPU thì phải cắt riêng từng nửa rồi ghép.
- Mục 8.10 thay MLP bằng nhiều expert; mục 23.1, bài 2 chia MLP cho nhiều GPU.
