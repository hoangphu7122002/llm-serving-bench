# Kịch bản video: Mini-project: Một GPU rẻ phục vụ được bao nhiêu người dùng?

Deck: `docs/slides/mini-project.md` (speaker notes, origin/main). Tổng thời gian ước tính: **21:00** (khoảng 1260 s). Lời nói: khoảng 3.110 âm tiết tiếng Việt (mỗi từ hoặc số tính 1 âm tiết), tốc độ khoảng 150 âm tiết mỗi phút.

## Danh sách chuẩn bị khi quay

- Quay màn hình cùng file PDF slide ở chế độ toàn màn hình. Tắt thông báo và ẩn các cửa sổ khác.
- Thử mic: ghi 10 giây, nghe lại, kiểm tra âm lượng và tiếng ồn nền.
- Để kịch bản này ở màn hình thứ hai hoặc in ra giấy. Hãy nói tự nhiên như đang kể cho thầy cô nghe, đừng đọc từng chữ.
- Dừng lại và hít một hơi mỗi lần chuyển slide. Slide đánh dấu `[bỏ qua hoặc 10 s]` có thể cắt hoặc chỉ đọc một dòng.
- Chỗ nên dừng hoặc tách đoạn quay (khoảng mỗi 5 phút): cuối slide 11 (mốc 5:10), slide 22 (mốc 10:40), slide 35 (mốc 15:40) trong bảng mục lục bên dưới.
- Nếu quay hỏng, quay lại từ ranh giới slide gần nhất và cắt ghép khi dựng.

## Mục lục

| # | Slide | Thời gian | Cộng dồn |
|---|---|---|---|
| 1 | Một GPU rẻ phục vụ được bao nhiêu người dùng? | 30 s | 0:30 |
| 2 | Bài toán và kịch bản | 35 s | 1:05 |
| 3 | Ba mức mục tiêu độ trễ | 50 s | 1:55 |
| 4 | 49,1 M request và 4V | 35 s | 2:30 |
| 5 | Phân bố độ dài prompt | 30 s | 3:00 |
| 6 | Lượt đến: dồn cục và giờ cao điểm | 10 s | 3:10 |
| 7 | Ba loại request | 25 s | 3:35 |
| 8 | Prefill hay decode: theo token, theo thời gian GPU | 30 s | 4:05 |
| 9 | DuckDB, Polars hay PySpark trên 49 M dòng (bỏ qua hoặc 10 s) | 15 s | 4:20 |
| 10 | Roofline của L4: prefill và decode | 20 s | 4:40 |
| 11 | Số byte mỗi token, bf16 và FP8 | 30 s | 5:10 |
| 12 | Định luật Little: từ request ra người dùng | 35 s | 5:45 |
| 13 | Vì sao mô hình trên giấy quá lạc quan | 25 s | 6:10 |
| 14 | Các kỹ thuật đã thử trên một L4 | 35 s | 6:45 |
| 15 | Chunked prefill: đứng hình so với chờ token đầu | 30 s | 7:15 |
| 16 | FP8 và INT4: số byte so với chất lượng | 30 s | 7:45 |
| 17 | Prefix cache: +9 điểm trên L4, +2 đến 4 trên L40S | 40 s | 8:25 |
| 18 | SGLang, vLLM và TensorRT-LLM trên một L4 | 30 s | 8:55 |
| 19 | TensorRT-LLM trên một L4: budget 2.048 vẫn trượt (bỏ qua hoặc 10 s) | 20 s | 9:15 |
| 20 | Số người dùng trên mỗi L4 ở từng mức | 35 s | 9:50 |
| 21 | Soak 60 phút và giới hạn công suất của L4 | 25 s | 10:15 |
| 22 | Định tuyến theo độ dài và mở rộng | 25 s | 10:40 |
| 23 | GPU lớn hơn: TensorRT-LLM và Dynamo (bỏ qua hoặc 10 s) | 15 s | 10:55 |
| 24 | Những gì không hiệu quả trên L4 | 25 s | 11:20 |
| 25 | Hai L40S trên một máy | 50 s | 12:10 |
| 26 | MoE 30B và chi phí của multi-LoRA (bỏ qua hoặc 10 s) | 10 s | 12:20 |
| 27 | Offload với host pool 8 GB: không có lợi | 20 s | 12:40 |
| 28 | Host pool 64 GB: dự đoán và kết quả | 40 s | 13:20 |
| 29 | vLLM host offload: nhiều cache hit hơn, SLO không tăng | 20 s | 13:40 |
| 30 | Mô phỏng, và những gì máy L40S đã đo được (bỏ qua hoặc 10 s) | 15 s | 13:55 |
| 31 | Endpoint đã xây: bản chạy trên laptop | 30 s | 14:25 |
| 32 | Hàng đợi và quá tải (bỏ qua hoặc 10 s) | 10 s | 14:35 |
| 33 | Replica hoặc gateway bị lỗi (bỏ qua hoặc 10 s) | 10 s | 14:45 |
| 34 | Một request, từ key đến luồng trả lời | 25 s | 15:10 |
| 35 | Autoscaling từ không | 30 s | 15:40 |
| 36 | GPU snapshot: cold start từ 291 s xuống 14 s | 25 s | 16:05 |
| 37 | Người dùng thấy gì khi replica đang khởi động | 25 s | 16:30 |
| 38 | Batch API và worker | 25 s | 16:55 |
| 39 | Cùng hệ thống đó trên AWS | 25 s | 17:20 |
| 40 | Embedding: đường truy vấn và đường hàng loạt (bỏ qua hoặc 10 s) | 10 s | 17:30 |
| 41 | Chín bài kiểm tra trên GPU thật, chín lần đạt | 25 s | 17:55 |
| 42 | AWS: A và D đạt; B và H trượt ngưỡng | 30 s | 18:25 |
| 43 | SLO qua gateway, trên một L4 thật | 25 s | 18:50 |
| 44 | Người dùng trên mỗi GPU và mỗi đô la | 25 s | 19:15 |
| 45 | Chi phí cho 1.000 người dùng, và chiếc Mac | 20 s | 19:35 |
| 46 | Ba bài học và các giới hạn | 45 s | 20:20 |
| 47 | Câu trả lời, và thêm thời gian GPU sẽ làm được gì | 35 s | 20:55 |
| 48 | Câu hỏi | 5 s | 21:00 |

**Tổng: 21:00**

## Slide 1 — Một GPU rẻ phục vụ được bao nhiêu người dùng?

[~30s]

Xin chào các thầy cô và các bạn. Hôm nay chúng em trình bày mini-project: một GPU rẻ phục vụ được bao nhiêu người dùng mà độ trễ vẫn ổn. Một công ty đưa chúng em mô hình Qwen3-4B-Instruct-2507 và hai đến bốn GPU NVIDIA L4. Chúng em trả lời bằng trace thật, một mô hình trên giấy, và các phép đo trên GPU thật. Sau đó chúng em xây luôn endpoint.

## Slide 2 — Bài toán và kịch bản

[~35s]

Rồi, trước hết là bài toán. Một công ty muốn có trợ lý nội bộ cho nhân viên, và họ có vài GPU L4. L4 rẻ: bộ nhớ 24 GB, nhưng băng thông chỉ 300 GB mỗi giây. Câu hỏi là mỗi GPU và mỗi đô la phục vụ được bao nhiêu người, ở ba mức mục tiêu độ trễ. Số trên datasheet lạc quan quá, nên mọi con số ở đây hoặc là đo thật, hoặc được ghi rõ là ước tính.

## Slide 3 — Ba mức mục tiêu độ trễ

[~50s]

Vậy độ trễ được đo thế nào? Mỗi request có hai con số. TTFT, thời gian tới token đầu, là thời gian người dùng chờ trước khi câu trả lời bắt đầu. TPOT, thời gian cho mỗi token đầu ra, cho biết câu trả lời chảy mượt hay giật. Từ đó có ba mức. Mức strict là nửa giây và 30 mili giây. Mức standard là một giây và 50 mili giây. Đây là mức chúng em cam kết, vì quá một giây thì mạch suy nghĩ của người dùng bị đứt. Mức relaxed là hai giây và 100 mili giây. Một mức được coi là đạt khi ít nhất 90 phần trăm request thỏa cả hai giới hạn.

## Slide 4 — 49,1 M request và 4V

[~35s]

Giờ đến dữ liệu. Chúng em dùng ba trace công khai. Cộng lại là 49,1 triệu request và 93 tỷ token, nằm trong một file Parquet 353 MB. Nhìn theo 4V: prompt trung vị nằm giữa 340 và 1.930 token, nhưng cái đuôi dài tới 126 nghìn. Về velocity, giờ bận nhất gấp 1,7 đến 19,9 lần mức trung bình. Về veracity, trace chỉ có số token và thời điểm, không có nội dung và không có thời gian suy nghĩ của người dùng, nên phần đó chúng em phải mô hình hóa.

## Slide 5 — Phân bố độ dài prompt

[~30s]

Đây là phân bố độ dài prompt. Các thầy cô nhìn đường nét đứt: đó là mốc 3.000 token. Phần lớn prompt ngắn, nhưng đường cong nào cũng có đuôi dài. Trên L4, một prompt 3.000 token cần hơn nửa giây chỉ để đọc xong. Khoảng 29 phần trăm prompt trong bộ tạo tải của chúng em dài như vậy. Vì thế mức strict sẽ không bao giờ đạt.

## Slide 6 — Lượt đến: dồn cục và giờ cao điểm

[~10s]

Request đến theo từng đợt, không phải Poisson. Hệ số giờ cao điểm là 1,7, 3,0 và 19,9 lần mức trung bình.

## Slide 7 — Ba loại request

[~25s]

Để nói về 49 triệu request, chúng em gán nhãn bằng một quy tắc cố định. Azure code là code. Prompt từ 2.048 token trở lên với câu trả lời tối đa 100 token là RAG. Phần còn lại là chat. Kết quả là 57,4 phần trăm chat, 8,4 phần trăm RAG và 34,2 phần trăm code.

## Slide 8 — Prefill hay decode: theo token, theo thời gian GPU

[~30s]

Cái này hơi bất ngờ. Tính theo token, loại nào cũng nặng về prefill: 89 tỷ token prompt so với 3,7 tỷ token đầu ra. Tính theo thời gian GPU thì đảo ngược, vì một token decode tốn gấp khoảng 30 lần. Chat bị giới hạn bởi decode, với 25 phần trăm thời gian dành cho prefill. RAG và code bị giới hạn bởi prefill, với 76 và 74 phần trăm.

## Slide 9 — DuckDB, Polars hay PySpark trên 49 M dòng

[~15s]
[bỏ qua hoặc 10 s]

Cùng ba truy vấn, ba công cụ, kết quả giống hệt nhau. DuckDB thắng ở các truy vấn group-by, 0,28 và 0,33 giây. Polars nhanh nhất ở percentile, 3,0 giây. Nên chúng em dùng DuckDB và Polars, không dùng Spark.

## Slide 10 — Roofline của L4: prefill và decode

[~20s]

Giờ qua mô hình trên giấy. Roofline cho biết cái gì giới hạn một bước. Decode nằm ở phía bộ nhớ: mỗi bước đọc toàn bộ trọng số chỉ để xử lý vài token. Prefill nằm ở phía tính toán. Vì vậy L4 rẻ nhưng decode chậm.

## Slide 11 — Số byte mỗi token, bf16 và FP8

[~30s]

Hai công thức giải thích gần hết chuyện bộ nhớ. Với Qwen3-4B, KV cache là 144 KiB mỗi token ở bf16 và 72 KiB ở FP8. Trọng số là 8 GB ở bf16 và 4 GB ở FP8. Sàn của decode là 27,4 mili giây ở bf16 và 13,8 ở FP8. Chúng em đo được 33,9 và 21,6, khá gần sàn. Prefill thì tệ hơn: datasheet nói 0,033 mili giây mỗi token, đo thật là 0,197.

## Slide 12 — Định luật Little: từ request ra người dùng

[~35s]

Giờ đổi request ra người dùng, bằng định luật Little. Một người dùng chỉ chiếm GPU khi đang chờ trả lời, không chiếm khi đọc và suy nghĩ. Ví dụ: ba mươi request đang xử lý, ba mươi giây suy nghĩ và mười giây chờ cho ra 120 người dùng. Mô hình trên giấy dự đoán 3.907, 5.301 và 5.933 người cho ba mức. Nhưng một L4 thật cho khoảng 219, 498 và 1.297. Và theo phép đo, mức standard chỉ ở ngưỡng biên, 225.

## Slide 13 — Vì sao mô hình trên giấy quá lạc quan

[~25s]

Vậy con số đã đi đâu? Các thầy cô đọc từ trái sang phải. Bắt đầu với 5.301 người theo datasheet. Thêm prefill và overhead đo thật, con số tụt xuống 3.918. Thêm hàng đợi, trình mô phỏng cho 159, trong khi đo thật nằm giữa 225 và 320. Lý do là định luật Little không bao giờ tính phí prefill lên GPU.

## Slide 14 — Các kỹ thuật đã thử trên một L4

[~35s]

Rồi, giờ đến một GPU. Chúng em thử từng kỹ thuật trên một L4 với cùng tải. FP8 cho trọng số và KV cache là cái lớn nhất: ở concurrency tám, tỷ lệ đạt standard tăng từ 0,62 lên 0,92. Prefix cache đáng giá 9 điểm trên L4 với một seed, và 2 đến 4 điểm trên L40S với ba seed. Chunked prefill chỉ dời chỗ các lần trượt. EAGLE3 tệ nhất khi có tải, nên chúng em bỏ. Hầu hết chỉ chạy một seed.

## Slide 15 — Chunked prefill: đứng hình so với chờ token đầu

[~30s]

Một prompt dài đến giữa lúc batch đang bận sẽ chặn mọi bước decode từ 0,3 đến 0,6 giây. Người dùng thấy một khoảng đứng hình giữa hai token. Chunk 256 token giảm khoảng dừng dài nhất từ 617 xuống 104 mili giây ở 450 người dùng. Nhưng prompt dài trả giá: số lần trượt token đầu tăng từ 6,5 lên 13 phần trăm. Tính ra: 0,84 so với 0,82, vẫn dưới vạch 0,90.

## Slide 16 — FP8 và INT4: số byte so với chất lượng

[~30s]

Còn chất lượng thì sao? FP8 giảm một nửa trọng số và số byte KV mỗi token. Nó mất tối đa 0,5 điểm độ chính xác và dưới một phần trăm perplexity. INT4 tệ hơn: khoảng một điểm độ chính xác và 5 đến 11 phần trăm perplexity. Vậy lợi ích đến từ nửa nào? Trên một L40S, phần lớn là nhờ trọng số; cache FP8 chỉ có ý nghĩa khi pool gần đầy.

## Slide 17 — Prefix cache: +9 điểm trên L4, +2 đến 4 trên L40S

[~40s]

Prefix cache giữ lại KV của các prompt đã xử lý, để prefix lặp lại không phải tính lại. Trên L4, tỷ lệ hit chỉ có 14,9 phần trăm, vì thời gian suy nghĩ dài nên ít người quay lại lượt hai. Dù vậy, tỷ lệ đạt standard vẫn tăng từ 0,69 lên 0,78, chín điểm, với một seed. Trên một L40S, ba seed, cả SGLang và vLLM, mức tăng là 2 đến 4 điểm, ở hit 12 đến 13 phần trăm. GPU lớn hơn dư sức prefill hơn, nên mỗi token tiết kiệm được ít quan trọng hơn.

## Slide 18 — SGLang, vLLM và TensorRT-LLM trên một L4

[~30s]

Giờ so ba engine, cùng cấu hình FP8 và cùng tải. SGLang là engine chính của chúng em: standard ở ngưỡng biên tại 225 người dùng, 0,906 cộng trừ 0,017. vLLM nhìn tốt hơn ở một seed, nhưng ba seed thì hai bên tương đương trong nhiễu. TensorRT-LLM đạt 0,667 và 0,672 với budget 256, một cấu hình sai mà chúng em phát hiện sau. Chạy lại với 2.048 nó vẫn trượt, 0,767 đến 0,789.

## Slide 19 — TensorRT-LLM trên một L4: budget 2.048 vẫn trượt

[~20s]
[bỏ qua hoặc 10 s]

TensorRT-LLM với budget 2.048 trượt ngay từ 150 người dùng, do đuôi dài của thời gian mỗi token, không phải do hàng đợi. Chúng em đoán là do budget, nên thử trên một L40S: budget từ 512 đến 4.096 đều không đổi cái đuôi đó. Vậy không phải do budget, nguyên nhân vẫn còn mở.

## Slide 20 — Số người dùng trên mỗi L4 ở từng mức

[~35s]

Đây là kết quả chính của phần một GPU. Trục ngang là số người dùng, trục dọc là tỷ lệ request đạt. Chấm có thanh sai số là ba seed, đường nét đứt là vạch 0,90. Mức standard nằm sát vạch ở 225 người dùng: trung bình 0,906, nhưng trung bình trừ một độ lệch chuẩn là 0,889. Nên chúng em gọi là ở ngưỡng biên. Ở 260 thì trượt. Relaxed giữ được ở 260 và trượt khi tới 560. Strict không bao giờ đạt. Vậy một L4 phục vụ khoảng 225 người.

## Slide 21 — Soak 60 phút và giới hạn công suất của L4

[~25s]

Một câu hỏi tự nhiên: chạy lâu thì có xuống không? Chúng em soak 60 phút ở 200 người dùng: standard 0,923, strict 0,695, relaxed 0,983, trên 2.053 request. Không có gì trôi dạt. Một phát hiện thêm: L4 bị giới hạn công suất trong 85 phần trăm số mẫu, nên các ngưỡng của chúng em đã gồm giới hạn này.

## Slide 22 — Định tuyến theo độ dài và mở rộng

[~25s]

Rồi, giờ qua nhiều GPU. Cách tốt nhất là các replica độc lập cùng một router. Router gửi prompt từ 3.000 token trở lên vào một nhóm, còn prompt ngắn vào nhóm kia. Nhờ vậy câu hỏi ngắn không chờ sau một prefill dài. Hai L4 giữ được mức standard ở 640 người dùng, và trượt ở 800. Đó là 2,5 đến 2,8 lần ngưỡng của một GPU.

## Slide 23 — GPU lớn hơn: TensorRT-LLM và Dynamo

[~15s]
[bỏ qua hoặc 10 s]

Trên một L40S, TensorRT-LLM với budget 2.048 giữ được mức standard ở 1.518 người dùng với 0,933. Trên hai A100, router nhận biết KV của Dynamo thắng round robin, 0,983 so với 0,898 ở 1.500 người dùng.

## Slide 24 — Những gì không hiệu quả trên L4

[~25s]

Cũng có những thứ nghe hay nhưng thất bại. Ba cách bố trí đã thất bại trên hai L4. Tensor parallel đạt 0,880 và 0,872 ở 400 và 520 người dùng, thấp hơn replica thường. Tách prefill và decode đạt 0,569 và 0,243. Việc chuyển KV chỉ mất 0,03 giây, nên không phải thủ phạm. Chỉ có một GPU prefill, và chính nó là nút thắt.

## Slide 25 — Hai L40S trên một máy

[~50s]

Cuối cùng chúng em có hai L40S trên một máy, nối với nhau chỉ bằng PCIe. Một GPU ở đó khớp với L40S trên Modal trong phạm vi 0,02 cho cả ba engine. Hai replica với router theo độ dài giữ được 3.223 người dùng với SGLang và 3.548 với vLLM, gấp 2,2 đến 2,5 lần một GPU. Còn tensor parallel 2 chỉ giữ được 1.702. Cái này hơi bất ngờ, nên chúng em đã đo lý do. Mỗi lần all-reduce đều đi qua bộ nhớ host, tốn khoảng 15 phần trăm một bước decode, và thêm 9 mili giây ở mỗi bước có một chunk prefill. TensorRT-LLM với hai replica trượt ở mọi mức, luôn là do thời gian mỗi token. Mỗi cấu hình chỉ một seed.

## Slide 26 — MoE 30B và chi phí của multi-LoRA

[~10s]
[bỏ qua hoặc 10 s]

Một mô hình mixture-of-experts 30B trên hai L4 trượt mức standard ở 160 người dùng, 0,669. Trên hai L40S thì nó giữ được 700 người dùng khi chia tensor parallel, 950 khi chạy hai bản riêng, trong khi bản 4B giữ được 1.702 và 3.223. Nghĩa là mô hình to hơn vẫn phục vụ ít người hơn nhiều. Multi-LoRA với 16 adapter tốn khoảng 3 điểm ở 225 người dùng.

## Slide 27 — Offload với host pool 8 GB: không có lợi

[~20s]

Giờ qua offload. Offload giữ KV bị đẩy ra trong bộ nhớ host. Lần thử đầu không cho gì: tỷ lệ đạt standard vẫn là 0,78. 8 GB bộ nhớ host chứa khoảng 108 nghìn token, nhỏ hơn pool GPU 154 nghìn token. Offload chỉ có ích khi host pool lớn hơn pool GPU vài lần.

## Slide 28 — Host pool 64 GB: dự đoán và kết quả

[~40s]

Vậy chúng em chạy phép kiểm tra mà mô phỏng yêu cầu, với host pool 64 GB trên L4. Ở 520 người dùng, hit tăng từ 16,0 lên 29,2 phần trăm, nằm trong dự đoán, và tỷ lệ đạt standard tăng từ 0,582 lên 0,770, một seed. Trên một L40S, ba seed, host pool gấp bốn lần pool GPU, hit tăng từ 5 lên 15 phần trăm, nhưng SLO không nhúc nhích: GPU đó mới ở một phần ba ngưỡng, còn L4 ở gấp đôi ngưỡng. Vậy offload chỉ có lợi khi prefill là nút thắt.

## Slide 29 — vLLM host offload: nhiều cache hit hơn, SLO không tăng

[~20s]

Với vLLM offload trên L4, prefix hit tăng từ 0,233 lên 0,348 ở 320 người dùng, nhưng tỷ lệ đạt vẫn nằm trong nhiễu. Trên L40S với ba seed cũng vậy: hit từ 0,05 lên 0,14, SLO không đổi. LMCache không chạy được với bản vLLM của chúng em, nên không có số đo.

## Slide 30 — Mô phỏng, và những gì máy L40S đã đo được

[~15s]
[bỏ qua hoặc 10 s]

Trên hai L40S, chúng em đo định tuyến, một seed, ở 3.223 người dùng. Sticky routing tăng hit gần gấp đôi nhưng điểm thấp nhất, 0,910; router cache-aware của SGLang tốt nhất, 0,948. Nhiều cache hit hơn không có nghĩa là nhiều người dùng hơn: cân bằng tải mới quyết định.

## Slide 31 — Endpoint đã xây: bản chạy trên laptop

[~30s]

Rồi, giờ đến phần xây hệ thống. Người dùng gọi một URL kiểu OpenAI trên một gateway. Gateway kiểm tra key của phòng ban, áp dụng giới hạn chia đều, lấy một slot, rồi chuyển tiếp luồng token. Pool là SGLang trên một L4 cho mỗi replica trên Modal, từ không đến bốn replica, dùng GPU snapshot để khởi động nhanh. Gateway là code do chính chúng em viết.

## Slide 32 — Hàng đợi và quá tải

[~10s]
[bỏ qua hoặc 10 s]

Vượt phần chia của phòng ban: 429. Pool đầy: chờ tối đa 30 giây, rồi trả 503 kèm Retry-After.

## Slide 33 — Replica hoặc gateway bị lỗi

[~10s]
[bỏ qua hoặc 10 s]

Replica chết trước token đầu tiên thì được thử lại một lần. Nếu chết giữa chừng, gateway gửi một khung báo lỗi.

## Slide 34 — Một request, từ key đến luồng trả lời

[~25s]

Giờ ta đi theo một request. Gateway ánh xạ API key sang một phòng ban và xin một slot. Nếu pool đầy, nó trả ngay 503 kèm Retry-After, và scaler đếm lần từ chối đó. Thời gian đi đâu? Riêng engine cho token đầu trung vị là 0,13 giây. Qua gateway trên một L4 thật, trung vị là 0,45 đến 0,47 giây.

## Slide 35 — Autoscaling từ không

[~30s]

Vậy ai quyết định thêm replica? Khi pool ở không, nó không thấy tải. Nên một request bị từ chối chính là tín hiệu để scale up từ không. Ngoài ra, hệ thống scale up khi số request đang xử lý giữ ở mức từ 70 phần trăm dung lượng trở lên trong 30 giây. Trong mô phỏng, autoscaling tốn 42 đô la một ngày thường, so với 77 cho đội cố định bốn GPU, ít hơn 46 phần trăm.

## Slide 36 — GPU snapshot: cold start từ 291 s xuống 14 s

[~25s]

Còn request đầu tiên sau lúc rảnh thì sao? Một cold start mất 291 giây ở lần khởi động đầu khi bật snapshot. Khôi phục một snapshot mất 26 giây lần đầu và 14 giây lần hai. Cần nhớ giới hạn: đây là tính năng alpha của Modal, và redeploy sẽ làm các snapshot mất hiệu lực.

## Slide 37 — Người dùng thấy gì khi replica đang khởi động

[~25s]

Trong lúc khởi động, người dùng không được thấy dịch vụ hỏng. Khi chưa có replica, gateway giữ request tối đa 90 giây thay vì trả 503. Trên một L4 thật, chat đầu tiên được trả lời bằng 200 sau 60 giây. Nếu replica có nhưng đã đầy, nó trả 503 ngay, và điều đó khiến scaler thêm một replica.

## Slide 38 — Batch API và worker

[~25s]

Bên cạnh chat còn có đường hàng loạt. Batch API nhận một file JSONL, lưu vào S3, và đưa mỗi dòng thành một task vào SQS. Worker dùng ưu tiên batch, nên chỉ dùng các slot rảnh, không giành chỗ của chat. Sau 6 lần thử, task đi vào dead-letter queue và một alarm gửi e-mail cho người vận hành.

## Slide 39 — Cùng hệ thống đó trên AWS

[~25s]

Rồi, giờ là bản trên AWS. Cùng code đó chạy thành năm hàm Lambda. Gateway lấy slot trong DynamoDB. Không có hàng đợi, nên hết slot là trả 503 ngay. Rồi nó stream từ ứng dụng Modal. Một scaler chạy mỗi phút, đọc số từ chối và đặt số replica. Điểm đáng chú ý: không có load balancer, không ECS và không VPC. Terraform dựng 55 tài nguyên.

## Slide 40 — Embedding: đường truy vấn và đường hàng loạt

[~10s]
[bỏ qua hoặc 10 s]

Embedding truy vấn đã được đo. Lập chỉ mục hàng loạt trên GPU đi mượn mới chỉ là thiết kế.

## Slide 41 — Chín bài kiểm tra trên GPU thật, chín lần đạt

[~25s]

Chúng em chạy chín bài kiểm tra, từ A đến I, trên L4 thật. Một cold start trả lời chat đầu tiên sau 60 giây. Quá tải đưa dung lượng từ 8 lên 16 slot. Khi rảnh, hệ thống về lại không. Bài H tìm ra một lỗi thật: chỉ 20 trên 200 task batch hoàn thành. Sau khi sửa, 200 trên 200 trong 28 giây.

## Slide 42 — AWS: A và D đạt; B và H trượt ngưỡng

[~30s]

Trên AWS thì kết quả không đẹp bằng, và chúng em nói thẳng. A và D đạt. B và H trượt ngưỡng, nên chúng em không tuyên bố đạt. B: gateway không có hàng đợi, nên 71 phần trăm trong 193 chat trả về 200, còn ngưỡng là 80. H: 194 trên 200 task batch hoàn thành đúng hạn, vì worker concurrency là 2. Nghĩa là chậm, không phải sai.

## Slide 43 — SLO qua gateway, trên một L4 thật

[~25s]

Qua gateway trên một L4 thật, ở 4 đến 32 người dùng, không có gì lỗi. Relaxed đạt ở mọi mức. Standard trượt ở mọi nơi, 0,73 đến 0,87, kể cả ở bốn người dùng. Vậy đây là độ trễ của từng request, không phải do tải. Slot là giới hạn ràng buộc: khoảng 90 người dùng mỗi GPU.

## Slide 44 — Người dùng trên mỗi GPU và mỗi đô la

[~25s]

Đây là bảng tổng kết, với giả định 0,80 đô la mỗi giờ L4. Một L4: khoảng 225 người dùng, 281 người mỗi đô la-giờ. Hai L4: 640 người dùng, khoảng 320 mỗi GPU, 400 mỗi đô la-giờ. Bốn L4: giữ được 1.200, khoảng 300 mỗi GPU, 375 mỗi đô la-giờ. Quá hai GPU thì mỗi người dùng không rẻ hơn. Strict không bao giờ đạt.

## Slide 45 — Chi phí cho 1.000 người dùng, và chiếc Mac

[~20s]

Đổi sang giá: khoảng 3,6 đô la mỗi giờ cho một nghìn người dùng trên một L4, 2,5 trên hai và 2,7 trên bốn. Một chiếc MacBook với M1 Pro decode 29 token mỗi giây cho một request. Mac hợp để phát triển, không hợp cho production.

## Slide 46 — Ba bài học và các giới hạn

[~45s]

Rồi, tới phần kết. Ba bài học. Một: hãy đo, đừng tin datasheet. Mô hình trên giấy lạc quan hơn thực tế 17 đến 20 lần, vì thiếu prefill và hàng đợi. Hai: prefill quyết định số người dùng. Tách prompt dài và ngắn khi định tuyến cho ngưỡng gấp 2,5 đến 2,8 lần một GPU. Ba: một kỹ thuật chỉ tốt bằng khối lượng công việc mà nó gặp. Prefix cache cho 9 điểm trên L4, 2 đến 4 trên L40S; offload chỉ giúp GPU đang thiếu sức prefill. Các giới hạn: chủ yếu là L4, người dùng mô phỏng, nhiều kết quả chỉ một seed, đô la là ước tính, và các ca B và H trên AWS trượt ngưỡng.

## Slide 47 — Câu trả lời, và thêm thời gian GPU sẽ làm được gì

[~35s]

Vậy câu trả lời là gì? Một L4 phục vụ được khoảng 225 người ở mức standard, ba seed, ở ngưỡng biên. Hai L4 với định tuyến theo độ dài phục vụ 640, khoảng 320 mỗi GPU. Mức strict không bao giờ đạt, nên các mức nên phụ thuộc vào độ dài prompt. Chúng em cũng xây endpoint: gateway chia đều, scaler về không, batch API, và snapshot. Nếu có thêm thời gian GPU, chúng em sẽ chạy lại offload với ba seed trên một GPU sát ngưỡng, vì trên L40S còn dư sức, nó chỉ làm tăng hit.

## Slide 48 — Câu hỏi

[~5s]

Em xin cảm ơn. Code và báo cáo nằm trong repository. Rất mong nhận được câu hỏi.
