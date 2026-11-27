# Kịch bản video: Seminar: KV Cache Management Techniques for Efficient LLM Inference (các kỹ thuật quản lý KV cache để suy luận LLM hiệu quả)

Deck: `docs/slides/seminar.md` (speaker notes, origin/main). Tổng thời gian ước tính: **14:35** (khoảng 875 s). Lời đọc: khoảng 2500 tiếng (âm tiết) tiếng Việt, tức khoảng 170 tiếng mỗi phút. Tổng thời gian giữ nguyên từ bản tiếng Anh.

## Danh sách kiểm tra khi quay

- Quay màn hình cùng file PDF slide ở chế độ toàn màn hình. Tắt thông báo và đóng các cửa sổ khác.
- Thử mic: ghi 10 giây, nghe lại, kiểm tra âm lượng và tiếng ồn nền.
- Để kịch bản này ở màn hình thứ hai hoặc trên giấy. Hãy nói, đừng đọc từng chữ.
- Dừng lại và hít một hơi ở mỗi lần chuyển slide. Slide ghi `[bỏ qua hoặc 10 s]` có thể cắt hoặc đọc gọn trong một câu.
- Chỗ tốt để dừng hoặc chia đoạn quay: theo bảng thời gian trong mục lục bên dưới, quanh mốc 5:00 và 10:00.
- Nếu quay hỏng, quay lại từ ranh giới slide gần nhất và cắt khi dựng.

## Mục lục

| # | Slide | Thời gian | Tích lũy |
|---|---|---|---|
| 1 | KV Cache Management Techniques for Efficient LLM Inference | 30 s | 0:30 |
| 2 | Vì sao KV cache quan trọng | 30 s | 1:00 |
| 3 | Số byte KV trên mỗi token | 25 s | 1:25 |
| 4 | Bốn cách giảm chi phí của KV cache | 25 s | 1:50 |
| 5 | PagedAttention | 30 s | 2:20 |
| 6 | RadixAttention và prefix caching | 25 s | 2:45 |
| 7 | GQA, MQA, MLA | 30 s | 3:15 |
| 8 | Sliding window | 20 s | 3:35 |
| 9 | Attention lai và attention tuyến tính | 25 s | 4:00 |
| 10 | So sánh các kiến trúc: số byte KV trên mỗi token | 25 s | 4:25 |
| 11 | FP8, INT4, KIVI | 35 s | 5:00 |
| 12 | StreamingLLM | 30 s | 5:30 |
| 13 | H2O | 30 s | 6:00 |
| 14 | SnapKV | 25 s | 6:25 |
| 15 | MagicPIG (LSH) | 25 s | 6:50 |
| 16 | So sánh các phương pháp loại bỏ token | 25 s | 7:15 |
| 17 | Offload: các tầng nhớ và ai hỗ trợ | 30 s | 7:45 |
| 18 | Offload trong sáu hệ thống | 30 s | 8:15 |
| 19 | Chuyển KV cho kiểu tách prefill/decode | 30 s | 8:45 |
| 20 | Định tuyến nhận biết KV | 30 s | 9:15 |
| 21 | KV đa phương thức: quy mô của vấn đề | 25 s | 9:40 |
| 22 | KV đa phương thức: cắt tỉa, cache, tái sử dụng | 25 s | 10:05 |
| 23 | Kênh phụ của prefix cache | 25 s | 10:30 |
| 24 | Biện pháp giảm thiểu và cái giá phải trả | 30 s | 11:00 |
| 25 | So sánh các framework | 20 s | 11:20 |
| 26 | Bằng chứng của chúng tôi 1: prefix cache và FP8 KV | 30 s | 11:50 |
| 27 | Bằng chứng của chúng tôi 2: HiCache 8 GB không giúp gì | 30 s | 12:20 |
| 28 | Bằng chứng của chúng tôi 3: HiCache 64 GB có hiệu quả (1 seed) | 25 s | 12:45 |
| 29 | Kết quả âm tính trên L4 | 25 s | 13:10 |
| 30 | Vấn đề còn mở | 25 s | 13:35 |
| 31 | Tóm tắt: mỗi kỹ thuật tiết kiệm gì và tốn gì | 30 s | 14:05 |
| 32 | Tài liệu tham khảo (1 trên 3) (bỏ qua hoặc 10 s) | 10 s | 14:15 |
| 33 | Tài liệu tham khảo (2 trên 3) (bỏ qua hoặc 10 s) | 10 s | 14:25 |
| 34 | Tài liệu tham khảo (3 trên 3) (bỏ qua hoặc 10 s) | 10 s | 14:35 |

**Tổng: 14:35**

## Slide 1 — KV Cache Management Techniques for Efficient LLM Inference

[~30s]

Xin chào mọi người. Seminar hôm nay nói về một cấu trúc dữ liệu, là KV cache, và nhiều kỹ thuật để quản lý nó. Mỗi người dùng đều giữ một KV cache trên GPU, và nó giới hạn số người dùng mà một GPU phục vụ được. Mình trình bày bốn nhóm: làm cache nhỏ hơn trên mỗi token, giữ ít token hơn, tái sử dụng và chia tầng cho cache, và di chuyển hoặc định tuyến cache. Cuối cùng, mình cho xem các số đo thật của nhóm trên GPU L4.

## Slide 2 — Vì sao KV cache quan trọng

[~30s]

Khi một request đến, bước prefill (xử lý prompt) chạy cả prompt trong một lượt. Bước này bị giới hạn bởi tính toán, và nó ghi một vector Key và một vector Value cho mỗi token của prompt, ở mỗi layer. Sau đó, bước decode (sinh từng token) thêm một mục mỗi bước và đọc lại tất cả các mục trước đó, nên bị giới hạn bởi băng thông bộ nhớ. Trên card 24 GB, KV pool quyết định có bao nhiêu request chạy cùng lúc.

## Slide 3 — Số byte KV trên mỗi token

[~25s]

Kích thước trên mỗi token bằng hai, cho Key và Value, nhân số layer, nhân số KV head, nhân head dimension, nhân số byte mỗi phần tử. Với Qwen3-4B, đó là 36 layer, 8 KV head và head dimension 128. Kết quả là 144 KiB mỗi token với bf16, và 72 KiB với cache FP8. Trong các lần chạy SGLang của nhóm, một GPU L4 chứa được 199,770 token cache FP8.

## Slide 4 — Bốn cách giảm chi phí của KV cache

[~25s]

Đây là bản đồ tổng quát. Nhóm một làm cache nhỏ hơn trên mỗi token: ít KV head hơn, độ chính xác thấp hơn, hoặc state có kích thước cố định. Nhóm hai giữ ít token hơn: sliding window, loại bỏ token như StreamingLLM, H2O và SnapKV, hoặc MagicPIG. Nhóm ba là tái sử dụng và nơi cache được lưu: paging, prefix caching, offload. Nhóm bốn chuyển cache giữa các GPU, định tuyến request, và bao gồm cả hình ảnh lẫn bảo mật.

## Slide 5 — PagedAttention

[~30s]

PagedAttention là cách bố trí bộ nhớ của vLLM, và mọi engine khác ở đây đều sao chép nó. Trước đó, mỗi request được cấp một khối liền mạch, to theo câu trả lời dài nhất. Phần lớn khối đó bỏ trống. Cách sửa đến từ hệ điều hành: các block kích thước cố định, và một bảng block cho mỗi request. Bài báo vLLM cho biết gần như không lãng phí, và thông lượng gấp hai đến bốn lần FasterTransformer và Orca ở cùng độ trễ.

## Slide 6 — RadixAttention và prefix caching

[~25s]

Prefix caching bớt đi công việc chứ không bớt bộ nhớ. Nếu hai request có chung những token đầu, request thứ hai bỏ qua phần prefill đó. SGLang lưu các prompt trong một cây radix. vLLM dùng các block băm hash. SGLang báo thông lượng lên tới năm lần trên A10G, và bài báo báo tới 6.4 lần. Giới hạn là: phần prefix phải giống hệt nhau.

## Slide 7 — GQA, MQA, MLA

[~30s]

Cách rẻ nhất để thu nhỏ cache là lưu ít Key và Value hơn. Multi-query attention dùng chung một K và V cho tất cả các head. Grouped-query attention là cách ở giữa, và hầu như mọi mô hình mở đều dùng nó, kể cả các mô hình Qwen3 mà nhóm đang chạy. Multi-head latent attention, từ DeepSeek-V2, lưu một latent dùng chung cho mỗi token. Bài báo cho biết cache nhỏ hơn 93.3 phần trăm so với DeepSeek 67B và thông lượng sinh gấp 5.76 lần.

## Slide 8 — Sliding window

[~20s]

Sliding window đặt một mức trần cho cache. Một layer có cửa sổ W chỉ nhìn W token gần nhất. Mistral 7B dùng cửa sổ 4,096 cùng grouped-query attention, nên mức trần là 512 MiB cho mỗi sequence. Cái giá: các layer cục bộ quên những token ở xa.

## Slide 9 — Attention lai và attention tuyến tính

[~25s]

Một layer linear attention hoặc state-space giữ một state có kích thước cố định cho mỗi sequence, dù văn bản dài đến đâu. Qwen3-Next trộn 12 layer full attention với 36 layer Gated DeltaNet. Mình tính được 24 KiB mỗi token cho các layer attention, cộng thêm một state cố định khoảng 38 megabyte mỗi sequence. Prefix caching cho state cố định vẫn là bài toán mở.

## Slide 10 — So sánh các kiến trúc: số byte KV trên mỗi token

[~25s]

Biểu đồ này đặt các kiến trúc lên cùng một thang log. Qwen3-32B cần 256 KiB mỗi token, Mistral-7B cần 128 KiB trước khi bị chặn bởi cửa sổ. Gemma 3 27B cần 80 KiB ngoài phần cửa sổ. DeepSeek-V3 với latent attention cần 68.6 KiB. Qwen3-Next cần 24 KiB cộng một state cố định. Kiến trúc quyết định bậc độ lớn của cache.

## Slide 11 — FP8, INT4, KIVI

[~35s]

Lượng tử hóa (quantisation) cache làm mỗi mục nhỏ hơn. FP8 là lựa chọn mặc định thực tế: nó giảm một nửa số byte và không cần huấn luyện lại. KIVI xuống tới hai bit. Key được lượng tử hóa theo từng channel, còn value theo từng token. Bài báo cho biết bộ nhớ đỉnh thấp hơn 2.6 lần và thông lượng gấp 2.35 đến 3.47 lần. Trong các session của nhóm, trọng số INT4 làm perplexity tăng năm đến mười một phần trăm. FP8 cho cả trọng số và cache cho số người dùng gấp khoảng hai lần bf16, với độ chính xác gần như không đổi.

## Slide 12 — StreamingLLM

[~30s]

Khi những token đầu rơi ra khỏi cửa sổ, mô hình bị hỏng. Nó dồn rất nhiều attention vào những token đầu tiên. Các tác giả gọi chúng là attention sink (điểm hút attention). Giữ lại vài token đầu cộng với cửa sổ mới nhất sẽ khôi phục hành vi ổn định. Bài báo cho biết mô hình ngôn ngữ ổn định tới bốn triệu token mà không cần fine-tune, và nhanh hơn tới 22.2 lần so với baseline tính lại. Token đã bỏ là mất luôn.

## Slide 13 — H2O

[~30s]

H2O nhận thấy một nhúm token, gọi là heavy hitter, nhận phần lớn attention. Nó giữ các heavy hitter và các token gần nhất trong một ngân sách cố định, và quyết định lại ở mỗi bước. Với 20 phần trăm heavy hitter, bài báo cho biết thông lượng cao hơn tới 29 lần so với DeepSpeed Zero-Inference và Hugging Face Accelerate, và 3 lần so với FlexGen. Một token đã bị loại sẽ không bao giờ quay lại.

## Slide 14 — SnapKV

[~25s]

SnapKV nhắm vào các prompt dài. Mỗi head cứ nhìn vào cùng những đặc trưng của prompt trong lúc sinh, và một observation window ở cuối prompt tìm ra chúng. Vì vậy nó chọn các vị trí quan trọng cho từng head, một lần duy nhất sau prefill. Với 16K token đầu vào, bài báo cho biết sinh nhanh hơn 3.6 lần và hiệu quả bộ nhớ tốt hơn 8.2 lần.

## Slide 15 — MagicPIG (LSH)

[~25s]

MagicPIG giữ mọi token. Chọn Top-K gây hại ở một số tác vụ, vì attention không phải lúc nào cũng thưa. Nên nó lấy mẫu bằng locality-sensitive hashing. KV cache và các bảng hash nằm trong bộ nhớ CPU, và CPU tính attention trên phần mẫu. Bài báo cho biết thông lượng decode cao hơn tới năm lần. Kết quả chỉ là xấp xỉ.

## Slide 16 — So sánh các phương pháp loại bỏ token

[~25s]

StreamingLLM dùng một quy tắc cố định, với kích thước cache không đổi. H2O quyết định lại ở mỗi bước. SnapKV quyết định một lần, trước khi decode. MagicPIG không bỏ gì và chỉ đọc một mẫu. Rủi ro chung của ba phương pháp đầu: token đã bị loại là mất với mọi câu hỏi sau đó. Vì vậy chúng hợp với prompt dài và câu trả lời ngắn, hoặc streaming không dừng, hơn là trợ lý hội thoại nhiều lượt.

## Slide 17 — Offload: các tầng nhớ và ai hỗ trợ

[~30s]

Khi GPU pool đầy, engine có thể vứt các block nguội đi, hoặc chuyển chúng sang một tầng chậm hơn. Bốn tầng là bộ nhớ GPU, bộ nhớ host pinned, đĩa cục bộ, và kho từ xa. vLLM, SGLang với HiCache, TensorRT-LLM, Dynamo với KVBM, LMCache và Mooncake đều hỗ trợ một phần. Mọi kết quả đã công bố mà mình tìm được đều trên phần cứng cỡ H100 hoặc cluster, không có cái nào trên L4.

## Slide 18 — Offload trong sáu hệ thống

[~30s]

Sáu hệ thống, và mỗi con số đều do hãng công bố, trên các GPU khác nhau, nên không so sánh được với nhau. vLLM báo time-to-first-token thấp hơn 2 đến 22 lần trên H100. SGLang HiCache báo thông lượng tới 6 lần trên máy 8 GPU. TensorRT-LLM báo token đầu nhanh hơn tới 14 lần. Dynamo KVBM báo 2.2 đến 12 lần. Mooncake báo thêm 75 phần trăm request trong mức độ trễ mục tiêu. Không có cái nào trên L4.

## Slide 19 — Chuyển KV cho kiểu tách prefill/decode

[~30s]

Tách prefill và decode là đặt hai giai đoạn lên các GPU khác nhau. Một prefill dài không còn làm decode bị đứng. Cái giá: toàn bộ KV cache của mỗi prompt phải được chuyển đi. DistServe báo nhiều request hơn 7.4 lần, hoặc mục tiêu độ trễ chặt hơn 12.6 lần. Splitwise báo thông lượng 1.4 lần với chi phí thấp hơn 20 phần trăm. Với mô hình của nhóm, một prompt 3,000 token là 211 MiB cache FP8 phải chuyển cho mỗi request.

## Slide 20 — Định tuyến nhận biết KV

[~30s]

Định tuyến nhận biết KV đưa request đến chỗ có cache. Trong Dynamo, router giữ một cây radix toàn cục các block theo từng worker, và chọn worker có chi phí thấp nhất. Dynamo báo time-to-first-token nhanh hơn ba lần và độ trễ trung bình thấp hơn hai lần, một kết quả của hãng trên một workload. Mô phỏng của nhóm cho thấy sticky routing tăng hit rate khoảng gấp đôi hoặc gấp ba trên 2 và 4 GPU. Rủi ro: tải dồn vào replica đang giữ một prefix phổ biến.

## Slide 21 — KV đa phương thức: quy mô của vấn đề

[~25s]

Một token hình ảnh tốn số byte KV bằng một token văn bản. Cái thay đổi là một bức ảnh biến thành bao nhiêu token. Với 144 KiB mỗi token của Qwen3-VL-8B, một ảnh 1024 nhân 1024 khoảng 144 MiB, và một video ở mức trần token sẽ khoảng 31 GiB. Đây là số tính toán, không phải số đo.

## Slide 22 — KV đa phương thức: cắt tỉa, cache, tái sử dụng

[~25s]

Có hai cách giúp ích. Một, cắt tỉa token hình ảnh. FastV báo giảm 45 phần trăm FLOP trên LLaVA-1.5-13B. VisionZip báo giữ được 96.2 phần trăm điểm TextVQA với 64 trên 576 token. Hai, tái sử dụng. Trong vLLM, hash của ảnh được đưa vào khóa của mọi block chứa ảnh đó. Nên sửa bất kỳ đoạn văn bản nào phía trước sẽ làm đứt chuỗi, và ảnh phải prefill lại.

## Slide 23 — Kênh phụ của prefix cache

[~25s]

Cache hit làm token đầu nhanh hơn, nên bất cứ ai đo được thời gian request đều có thể biết người khác có gửi prefix đó hay không. Bài báo Early Bird báo tỷ lệ true-positive 0.88 ở tỷ lệ false-positive 0.10 chỉ từ một mẫu. Nó khôi phục được 89 phần trăm token của một prompt bị giấu. Bảy nhà cung cấp API thật dùng chung cache trên toàn cục.

## Slide 24 — Biện pháp giảm thiểu và cái giá phải trả

[~30s]

Mọi biện pháp phòng thủ đều đổi hit rate lấy sự cô lập. Trong vLLM và TensorRT-LLM, một cache salt được đưa vào hash của block đầu tiên. Bài báo Early Bird đề xuất chỉ chia sẻ theo đơn vị K token: K bằng bốn làm mức khôi phục giảm từ 91.5 xuống 49 phần trăm. Với workload của nhóm, các session chỉ chia sẻ 0.2 đến 1.0 phần trăm token của prompt giữa các người dùng, nên salt theo từng session sẽ tốn rất ít. Đó là cách hiểu của nhóm.

## Slide 25 — So sánh các framework

[~20s]

Bảng này so sánh bốn engine. vLLM và SGLang dùng cấu trúc paged hoặc radix với loại bỏ LRU. TensorRT-LLM thêm tái sử dụng một phần và giữ lại theo mức ưu tiên. Dynamo là một lớp nằm trên các engine khác, thêm các tầng nhớ, chuyển KV bằng NIXL và router nhận biết KV.

## Slide 26 — Bằng chứng của chúng tôi 1: prefix cache và FP8 KV

[~30s]

Giờ là các số đo của nhóm, trên một GPU L4 với Qwen3-4B. Ở 498 người dùng mô phỏng, tỷ lệ đạt chuẩn là 0.69 khi tắt radix cache và 0.78 khi bật. Chín điểm, dù hit rate chỉ là 14.9 phần trăm. Một seed. Thứ hai, cache FP8 là 72 KiB mỗi token, bằng một nửa bf16. FP8 cho cả trọng số và cache cho số người dùng gấp khoảng hai lần bf16 ở mỗi tier.

## Slide 27 — Bằng chứng của chúng tôi 2: HiCache 8 GB không giúp gì

[~30s]

HiCache với host pool 8 GB không thay đổi gì: hit là 14.6 phần trăm so với 14.9, và tỷ lệ đạt chuẩn là 0.78 ở cả hai. Mô phỏng CPU của nhóm giải thích điều này. 8 GB là 108 nghìn token, nhỏ hơn GPU pool 154 nghìn token, và HiCache ghi xuyên qua (write-through). Với host pool 16 GB, hit gần như không nhúc nhích, từ 21.6 lên 22.7 phần trăm. Nó chỉ tăng khi host pool gấp hai, bốn hoặc chín lần GPU pool.

## Slide 28 — Bằng chứng của chúng tôi 3: HiCache 64 GB có hiệu quả (1 seed)

[~25s]

Với host pool 64 GB, kết quả đã khác. Prefix hit tăng từ 23.1 lên 34.6 phần trăm ở 260 người dùng, và từ 16.0 lên 29.2 phần trăm ở 520. Ở 520 người dùng, tỷ lệ đạt chuẩn tăng từ 0.582 lên 0.770. Mô phỏng của nhóm dự đoán hit từ 23 đến 36 phần trăm, nên dự đoán được ủng hộ. Nhưng đó chỉ là một seed.

## Slide 29 — Kết quả âm tính trên L4

[~25s]

Không phải cái gì cũng chạy tốt. Tách prefill và decode trên hai GPU L4 đạt 0.569 ở 400 người dùng và 0.243 ở 520, so với 0.916 và 0.951 của hai replica với định tuyến theo độ dài. Nguyên nhân không phải việc chuyển KV, chỉ khoảng 0.03 giây. Nguyên nhân là hàng đợi prefill duy nhất. Kết quả âm tính ở đây nghĩa là không phải ở đây, chứ không phải không bao giờ.

## Slide 30 — Vấn đề còn mở

[~25s]

Ba vấn đề còn mở. Một: tái sử dụng vượt ra ngoài prefix khớp chính xác. Chỉ cần một token đầu bị đổi là cây radix và hash block đều đứt. Hai: các phương pháp có mất mát trên workload thật. Nhóm chỉ đo chất lượng cho FP8 và trọng số INT4, nên việc loại bỏ token trên trợ lý hội thoại nhiều lượt chưa được kiểm tra. Ba: chia sẻ so với cô lập. Salt theo từng người dùng xóa được rò rỉ, nhưng cũng xóa luôn hit rate.

## Slide 31 — Tóm tắt: mỗi kỹ thuật tiết kiệm gì và tốn gì

[~30s]

Toàn bộ bản đồ. Thay đổi kiến trúc tiết kiệm nhiều nhất, nhưng chúng được quyết định từ lúc huấn luyện. Lượng tử hóa là bước đầu rẻ tiền. Loại bỏ token giữ ít token hơn nhưng mất độ chính xác. Tái sử dụng prefix cho nhóm chín điểm, với cái giá là rò rỉ qua thời gian. Offload chỉ có lợi với pool 64 GB. Tách prefill và decode thất bại trên cấu hình L4 của nhóm. Với một hệ thống như của nhóm, thứ tự là: FP8, prefix cache, rồi một host pool lớn.

## Slide 32 — Tài liệu tham khảo (1 trên 3)

[~10s]
[bỏ qua hoặc 10 s]

Tiếp theo là ba slide tài liệu tham khảo. Các số trên slide lấy từ phần tóm tắt bài báo hoặc cấu hình đã tính. Cái gì mình không xác nhận được thì được đánh dấu là chưa kiểm chứng.

## Slide 33 — Tài liệu tham khảo (2 trên 3)

[~10s]
[bỏ qua hoặc 10 s]

Các bài về loại bỏ token, tài liệu framework, Mooncake, DistServe và Splitwise.

## Slide 34 — Tài liệu tham khảo (3 trên 3)

[~10s]
[bỏ qua hoặc 10 s]

Cảm ơn mọi người. Mọi câu hỏi đều được chào đón, và mình có thể mở bất kỳ link nào trong số này.
