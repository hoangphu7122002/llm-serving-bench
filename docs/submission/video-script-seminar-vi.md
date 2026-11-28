# Kịch bản video: Seminar: KV Cache Management Techniques for Efficient LLM Inference (các kỹ thuật quản lý KV cache để suy luận LLM hiệu quả)

Deck: `docs/slides/seminar.md` (speaker notes, origin/main). Tổng thời gian ước tính: **20:55** (khoảng 1255 s). Lời đọc: khoảng 3060 tiếng (âm tiết) tiếng Việt, tức khoảng 150 tiếng mỗi phút. Slide 11, 18, 20 và 24 dày số liệu nên được thêm 5 s để đọc chậm.

## Danh sách kiểm tra khi quay

- Quay màn hình cùng file PDF slide ở chế độ toàn màn hình. Tắt thông báo và đóng các cửa sổ khác.
- Thử mic: ghi 10 giây, nghe lại, kiểm tra âm lượng và tiếng ồn nền.
- Để kịch bản này ở màn hình thứ hai hoặc trên giấy. Hãy nói, đừng đọc từng chữ.
- Dừng lại và hít một hơi ở mỗi lần chuyển slide. Slide ghi `[bỏ qua hoặc 10 s]` có thể cắt hoặc đọc gọn trong một câu.
- Chỗ tốt để dừng hoặc chia đoạn quay: theo bảng thời gian trong mục lục bên dưới, khoảng mỗi 5 phút, quanh mốc 5:00, 10:00 và 15:00.
- Nếu quay hỏng, quay lại từ ranh giới slide gần nhất và cắt khi dựng.

## Mục lục

| # | Slide | Thời gian | Tích lũy |
|---|---|---|---|
| 1 | KV Cache Management Techniques for Efficient LLM Inference | 35 s | 0:35 |
| 2 | Vì sao KV cache quan trọng | 45 s | 1:20 |
| 3 | Số byte KV trên mỗi token | 40 s | 2:00 |
| 4 | Bốn cách giảm chi phí của KV cache | 35 s | 2:35 |
| 5 | PagedAttention | 40 s | 3:15 |
| 6 | RadixAttention và prefix caching | 45 s | 4:00 |
| 7 | GQA, MQA, MLA | 40 s | 4:40 |
| 8 | Sliding window | 30 s | 5:10 |
| 9 | Attention lai và attention tuyến tính | 40 s | 5:50 |
| 10 | So sánh các kiến trúc: số byte KV trên mỗi token | 35 s | 6:25 |
| 11 | FP8, INT4, KIVI | 55 s | 7:20 |
| 12 | StreamingLLM | 40 s | 8:00 |
| 13 | H2O | 40 s | 8:40 |
| 14 | SnapKV | 40 s | 9:20 |
| 15 | MagicPIG (LSH) | 30 s | 9:50 |
| 16 | So sánh các phương pháp loại bỏ token | 35 s | 10:25 |
| 17 | Offload: các tầng nhớ và ai hỗ trợ | 40 s | 11:05 |
| 18 | Offload trong sáu hệ thống | 45 s | 11:50 |
| 19 | Chuyển KV cho kiểu tách prefill/decode | 40 s | 12:30 |
| 20 | Định tuyến nhận biết KV | 50 s | 13:20 |
| 21 | KV đa phương thức: quy mô của vấn đề | 30 s | 13:50 |
| 22 | KV đa phương thức: cắt tỉa, cache, tái sử dụng | 30 s | 14:20 |
| 23 | Kênh phụ của prefix cache | 40 s | 15:00 |
| 24 | Biện pháp giảm thiểu và cái giá phải trả | 45 s | 15:45 |
| 25 | So sánh các framework | 25 s | 16:10 |
| 26 | Bằng chứng của chúng tôi 1: prefix cache và FP8 KV | 50 s | 17:00 |
| 27 | Bằng chứng của chúng tôi 2: HiCache 8 GB không giúp gì | 40 s | 17:40 |
| 28 | Bằng chứng của chúng tôi 3: host pool lớn làm tăng hit; SLO chỉ tăng khi GPU bận | 45 s | 18:25 |
| 29 | Kết quả âm tính trên L4 | 40 s | 19:05 |
| 30 | Vấn đề còn mở | 35 s | 19:40 |
| 31 | Tóm tắt: mỗi kỹ thuật tiết kiệm gì và tốn gì | 45 s | 20:25 |
| 32 | Tài liệu tham khảo (1 trên 3) (bỏ qua hoặc 10 s) | 10 s | 20:35 |
| 33 | Tài liệu tham khảo (2 trên 3) (bỏ qua hoặc 10 s) | 10 s | 20:45 |
| 34 | Tài liệu tham khảo (3 trên 3) (bỏ qua hoặc 10 s) | 10 s | 20:55 |

**Tổng: 20:55**

## Slide 1 — KV Cache Management Techniques for Efficient LLM Inference

[~35s]

Xin chào các bạn. Hôm nay mình nói về một thứ rất nhỏ mà rất quan trọng, là KV cache. Nói đơn giản là mỗi người chat với model đều giữ một KV cache trên GPU. Mình chia bài thành bốn nhóm: làm cache nhỏ hơn, giữ ít token hơn, tái sử dụng và chia tầng, rồi di chuyển hoặc định tuyến cache.  Cuối bài, mình cho các bạn xem số đo thật của nhóm trên GPU L4, kể cả những chỗ không chạy được.

## Slide 2 — Vì sao KV cache quan trọng

[~45s]

Rồi, vì sao có cache này? Khi một request đến, bước đầu là prefill, tức là xử lý prompt. Bước này bị giới hạn bởi tính toán. Với mỗi token ở mỗi layer, model ghi lại một vector Key và một vector Value. Các bạn nhìn hình: tám ô là prompt, rồi mỗi bước decode thêm đúng một ô. Decode là sinh từng token. Mỗi bước nó thêm một mục và phải đọc lại tất cả mục cũ. Nên decode bị giới hạn bởi băng thông bộ nhớ.  Trên card 24 GB, trọng số của model nhỏ chỉ chiếm vài GB. Phần còn lại là KV pool. Pool này quyết định bao nhiêu request chạy cùng lúc.

## Slide 3 — Số byte KV trên mỗi token

[~40s]

Vậy một token tốn bao nhiêu byte? Hai, cho Key và Value, nhân số layer, nhân số KV head, nhân head dimension, nhân số byte mỗi phần tử. Mình áp vào Qwen3-4B, model của nhóm. Nó có 36 layer, 8 KV head và head dimension 128. Kết quả là 144 KiB mỗi token với bf16, và 72 KiB với cache FP8.  Các bạn để ý, mọi cột đều giảm một nửa khi dùng FP8. Trong các lần chạy SGLang của nhóm, một GPU L4 chứa được 199,770 token cache FP8. Nghe nhiều, nhưng vài cuộc hội thoại dài vài nghìn token là đã đầy.

## Slide 4 — Bốn cách giảm chi phí của KV cache

[~35s]

Vậy thì làm sao giảm chi phí này? Nhóm một làm cache nhỏ hơn trên mỗi token: ít KV head hơn, độ chính xác thấp hơn, hoặc state có kích thước cố định. Nhóm hai giữ ít token hơn: sliding window, loại bỏ token như StreamingLLM, H2O và SnapKV, hoặc MagicPIG. Nhóm ba là tái sử dụng và nơi cache được lưu: paging, prefix caching, offload. Nhóm bốn chuyển cache giữa các GPU, định tuyến request, và bao gồm cả hình ảnh lẫn bảo mật. 

## Slide 5 — PagedAttention

[~40s]

Mình bắt đầu từ cái nền của mọi engine, là PagedAttention của vLLM. Ngày xưa, mỗi request được cấp một khối liền mạch, to bằng câu trả lời dài nhất có thể. Phần lớn khối đó bỏ trống. Cách sửa mượn từ hệ điều hành. Cắt pool thành các block kích thước cố định. Mỗi request có một bảng block, ánh xạ block logic sang bất kỳ block vật lý nào còn trống. Bài báo vLLM, ở SOSP 2023, cho biết gần như không lãng phí, và thông lượng gấp hai đến bốn lần FasterTransformer và Orca ở cùng độ trễ.

## Slide 6 — RadixAttention và prefix caching

[~45s]

Tiếp theo là prefix caching. Cái này khác một chút: nó bớt đi công việc chứ không bớt bộ nhớ. Ví dụ, hai request cùng bắt đầu bằng một đoạn hướng dẫn giống hệt nhau. Request thứ hai không cần prefill lại đoạn đó. SGLang lưu prompt trong một cây radix, còn vLLM dùng các block băm hash. SGLang báo thông lượng lên tới năm lần trên A10G. Với nhóm thì lợi ích nhỏ hơn: chín điểm trên một L4, và hai đến bốn điểm trên L40S với ba seed. Giới hạn là: phần prefix phải giống hệt nhau.

## Slide 7 — GQA, MQA, MLA

[~40s]

Cách rẻ nhất là lưu ít Key và Value hơn. Multi-query attention cho tất cả các head dùng chung một K và V. Grouped-query attention là đường giữa: chia head thành vài nhóm. Hầu như mọi model mở đều dùng nó, kể cả Qwen3 mà nhóm đang chạy. Multi-head latent attention, từ DeepSeek-V2, đi xa hơn: mỗi token chỉ lưu một latent dùng chung. Bài báo cho biết cache nhỏ hơn 93.3 phần trăm so với DeepSeek 67B, và thông lượng sinh gấp 5.76 lần. Từ config DeepSeek-V3, mình tính được 68.6 KiB mỗi token, so với 4,880 KiB nếu cache hết các head.

## Slide 8 — Sliding window

[~30s]

Rồi, một cách khác là đặt trần cho cache. Đó là sliding window. Một layer có cửa sổ W chỉ nhìn W token gần nhất, nên cache của nó không bao giờ vượt quá W lần số byte mỗi token. Ví dụ Mistral 7B dùng cửa sổ 4,096 cùng grouped-query attention. Từ config, mức trần là 512 MiB cho mỗi sequence, dù văn bản dài bao nhiêu. Cái giá: các layer cục bộ quên token ở xa.

## Slide 9 — Attention lai và attention tuyến tính

[~40s]

Cách cực đoan nhất là bỏ cache theo token ở phần lớn layer. Một layer linear attention hoặc state-space giữ một state có kích thước cố định cho mỗi sequence. Qwen3-Next trộn 12 layer full attention với 36 layer Gated DeltaNet. Mình tính được 24 KiB mỗi token cho các layer attention, cộng thêm một state cố định khoảng 38 megabyte mỗi sequence. Cẩn thận: kiểu dữ liệu của state chưa kiểm chứng, nếu là fp32 thì gấp đôi. Và vì state cố định không chia được thành block prefix, nên prefix caching cho nó vẫn là bài toán mở.

## Slide 10 — So sánh các kiến trúc: số byte KV trên mỗi token

[~35s]

Bây giờ các bạn nhìn biểu đồ này. Nó đặt các kiến trúc lên cùng một thang log. Qwen3-32B cần 256 KiB mỗi token. Mistral-7B cần 128 KiB, trước khi bị chặn bởi cửa sổ. Gemma 3 27B cần 80 KiB ngoài phần cửa sổ. DeepSeek-V3 với latent attention cần 68.6 KiB. Qwen3-Next cần 24 KiB cộng một state cố định. Cột có gạch chéo là giả định: DeepSeek-V3 nếu cache mọi head. Thông điệp là: kiến trúc quyết định bậc độ lớn của cache.

## Slide 11 — FP8, INT4, KIVI

[~55s]

Giờ là lượng tử hóa cache, cách thứ hai để mỗi mục nhỏ hơn. FP8 là lựa chọn mặc định thực tế: nó giảm một nửa số byte và không cần huấn luyện lại. KIVI xuống tới hai bit: Key lượng tử hóa theo từng channel, Value theo từng token, và bài báo cho biết bộ nhớ đỉnh thấp hơn 2.6 lần. Về phía nhóm, test INT4 là trên trọng số, và làm perplexity tăng năm đến mười một phần trăm. FP8 cho cả trọng số và cache cho số người dùng gấp khoảng hai lần bf16. Trên một L40S, nhóm tách hai phần ra: phần lớn lợi ích đến từ trọng số. Cache FP8 chỉ có ý nghĩa khi pool gần đầy: ở 1,700 người dùng là 0.899 so với 0.803.

## Slide 12 — StreamingLLM

[~40s]

Đầu tiên là StreamingLLM. Nếu chỉ giữ cửa sổ token mới nhất, thì khi những token đầu rơi ra ngoài, model hỏng. Lý do là model dồn attention rất mạnh vào những token đầu tiên, dù chúng chẳng mang nhiều nghĩa. Các tác giả gọi chúng là attention sink, điểm hút attention. Cách sửa: giữ vài token đầu, cộng với cửa sổ token mới nhất. Bài báo cho biết mô hình ổn định tới bốn triệu token mà không cần fine-tune, và nhanh hơn tới 22.2 lần so với baseline tính lại. Giới hạn là có chủ đích: token đã bỏ là mất luôn.

## Slide 13 — H2O

[~40s]

Tiếp theo là H2O. Ý tưởng là một nhúm token, gọi là heavy hitter, nhận phần lớn attention, và bỏ chúng đi thì hại rất nhiều. Nên H2O giữ các heavy hitter cùng các token gần nhất trong một ngân sách cố định, và quyết định lại ở mỗi bước. Với 20 phần trăm heavy hitter, bài báo cho biết thông lượng cao hơn tới 29 lần so với DeepSpeed Zero-Inference và Hugging Face Accelerate, và 3 lần so với FlexGen. Cái giá: một token đã bị loại sẽ không bao giờ quay lại.

## Slide 14 — SnapKV

[~40s]

Còn prompt rất dài thì có SnapKV. Quan sát của họ: mỗi head cứ nhìn vào cùng những đặc trưng của prompt trong lúc sinh, và có thể tìm ra chúng sớm bằng một observation window ở cuối prompt. Nên SnapKV chọn các vị trí quan trọng cho từng head, một lần duy nhất sau prefill. Với 16K token đầu vào, bài báo cho biết sinh nhanh hơn 3.6 lần và hiệu quả bộ nhớ tốt hơn 8.2 lần. Suy đoán của mình, chưa test: câu hỏi không ở cuối prompt thì rủi ro hơn.

## Slide 15 — MagicPIG (LSH)

[~30s]

MagicPIG thì đi ngược hướng: nó giữ mọi token. Các tác giả cho thấy chọn Top-K gây hại ở một số tác vụ, vì attention không phải lúc nào cũng thưa. Nên họ lấy mẫu bằng locality-sensitive hashing. KV cache và các bảng hash nằm trong bộ nhớ CPU, và CPU tính attention trên phần mẫu. Bài báo cho biết thông lượng decode cao hơn tới năm lần. Kết quả chỉ là xấp xỉ.

## Slide 16 — So sánh các phương pháp loại bỏ token

[~35s]

StreamingLLM dùng một quy tắc cố định, nên kích thước cache không đổi. H2O cộng dồn attention mà mỗi token nhận, và quyết định lại ở mỗi bước. SnapKV quyết định một lần, trước khi decode. MagicPIG thì khác: không bỏ gì và chỉ đọc một mẫu. Rủi ro chung của ba cái đầu: token đã bị loại là mất với mọi câu hỏi sau đó. Vì vậy chúng hợp với prompt dài và câu trả lời ngắn, hoặc streaming không dừng, hơn là trợ lý hội thoại nhiều lượt.

## Slide 17 — Offload: các tầng nhớ và ai hỗ trợ

[~40s]

Sang nhóm ba, phần offload. Khi GPU pool đầy, engine có hai lựa chọn: vứt các block nguội đi, hoặc chuyển chúng sang một tầng chậm hơn rồi nạp lại khi cần. Hình vẽ bốn tầng: bộ nhớ GPU, bộ nhớ host pinned qua PCIe, đĩa cục bộ, và kho từ xa. Một, mô phỏng CPU của nhóm nói offload chỉ có lợi khi host pool gấp vài lần GPU pool. Hai, mọi kết quả đã công bố mình tìm được đều trên phần cứng cỡ H100 hoặc cluster, không có cái nào trên L4.

## Slide 18 — Offload trong sáu hệ thống

[~45s]

Giờ là sáu hệ thống. Nhắc trước: mỗi con số do chính hãng công bố, trên các GPU khác nhau, nên đừng so với nhau. vLLM báo time-to-first-token thấp hơn 2 đến 22 lần trên H100. SGLang HiCache báo thông lượng tới 6 lần trên máy 8 GPU. TensorRT-LLM báo token đầu nhanh hơn tới 14 lần. Dynamo KVBM báo 2.2 đến 12 lần. Mooncake báo thêm 75 phần trăm request trong mức độ trễ mục tiêu. LMCache là một lớp nằm ngoài engine, và trang của họ không có số benchmark. Điểm chung: không cái nào trên L4.

## Slide 19 — Chuyển KV cho kiểu tách prefill/decode

[~40s]

Câu hỏi tiếp theo: sao không đặt prefill và decode lên hai GPU khác nhau? Lợi ích là một prefill dài không còn làm decode của mọi người bị đứng. Cái giá: toàn bộ KV cache của mỗi prompt phải đi từ GPU prefill sang GPU decode. DistServe báo nhiều request hơn 7.4 lần, hoặc mục tiêu độ trễ chặt hơn 12.6 lần. Splitwise báo thông lượng 1.4 lần với chi phí thấp hơn 20 phần trăm. Với model của nhóm, một prompt 3,000 token là 211 MiB cache FP8 phải chuyển cho mỗi request.

## Slide 20 — Định tuyến nhận biết KV

[~50s]

Còn nếu thay vì chuyển cache, mình chuyển request đến chỗ có cache? Đó là định tuyến nhận biết KV. Router của Dynamo giữ một cây radix các block theo từng worker, và chọn worker rẻ nhất. Dynamo báo token đầu nhanh hơn ba lần, nhưng đó là số của hãng. Nhóm đã đo bốn router trên hai L40S, một seed. Sticky routing tăng hit gần gấp đôi, từ 6.5 lên 11.9 phần trăm, nhưng lại có điểm thấp nhất, 0.910. Router cache-aware của SGLang có hit ngang vậy mà giữ hai hàng đợi đều nhau, nên tốt nhất, 0.948. Tức là tái sử dụng chỉ có lợi khi đi cùng cân bằng tải.

## Slide 21 — KV đa phương thức: quy mô của vấn đề

[~30s]

Giờ sang hình ảnh và video. Có một điều hơi bất ngờ: một token hình ảnh tốn số byte KV đúng bằng một token văn bản. Cái thay đổi là một bức ảnh biến thành bao nhiêu token. Với 144 KiB mỗi token của Qwen3-VL-8B, một ảnh 1024 nhân 1024 khoảng 144 MiB, và một video ở mức trần token sẽ khoảng 31 GiB. Các bạn nhớ nhé, đây là số tính toán, không phải số đo.

## Slide 22 — KV đa phương thức: cắt tỉa, cache, tái sử dụng

[~30s]

Có hai hướng. Một, cắt tỉa token hình ảnh. FastV báo giảm 45 phần trăm FLOP trên LLaVA-1.5-13B. VisionZip báo giữ được 96.2 phần trăm điểm TextVQA với 64 trên 576 token. Hai, tái sử dụng. Trong vLLM, hash của ảnh được đưa vào khóa của mọi block chứa ảnh đó. Hệ quả: sửa bất kỳ đoạn văn bản nào phía trước thì chuỗi hash đứt, và ảnh phải prefill lại.

## Slide 23 — Kênh phụ của prefix cache

[~40s]

Rồi, giờ là mặt trái của việc chia sẻ cache. Cache hit làm token đầu nhanh hơn. Nên ai đo được thời gian request đều có thể biết người khác có gửi prefix đó hay không. Bài báo Early Bird báo tỷ lệ true-positive 0.88 ở tỷ lệ false-positive 0.10, chỉ từ một mẫu. Nhóm cũng tự đo, chỉ trên engine của mình và chỉ với token ngẫu nhiên. Trên vLLM lúc rảnh, chỉ một lần thử là biết hit với prefix chung từ 32 token trở lên, AUC 0.94 đến 1.0. Khi có tải, chỉ prefix 512 token là còn lộ.

## Slide 24 — Biện pháp giảm thiểu và cái giá phải trả

[~45s]

Vậy phòng thủ thế nào? Mọi biện pháp đều đổi hit rate lấy sự cô lập. Trong vLLM và TensorRT-LLM, một cache salt được đưa vào hash của block đầu tiên. Nhóm thử thì vLLM làm đúng: AUC chỉ còn quanh mức đoán mò. Còn SGLang 0.5.20 bỏ qua salt, nên ở đó phải cô lập từ bên ngoài engine. Bài báo Early Bird đề xuất chỉ chia sẻ theo đơn vị K token. K bằng bốn làm mức khôi phục giảm từ 91.5 xuống 49 phần trăm. Với workload của nhóm, các session chỉ chia sẻ 0.2 đến 1.0 phần trăm token của prompt giữa các người dùng, nên salt theo từng session sẽ tốn rất ít.

## Slide 25 — So sánh các framework

[~25s]

vLLM và SGLang dùng cấu trúc paged hoặc radix với loại bỏ LRU. Router cache-aware của SGLang là thứ nhóm đã tự đo, ở slide định tuyến. TensorRT-LLM thêm tái sử dụng một phần và giữ lại theo mức ưu tiên. Dynamo là một lớp nằm trên các engine khác, thêm các tầng nhớ, chuyển KV bằng NIXL và router nhận biết KV.

## Slide 26 — Bằng chứng của chúng tôi 1: prefix cache và FP8 KV

[~50s]

Giờ đến số đo của nhóm, với Qwen3-4B. Biểu đồ là trên một GPU L4. Ở 498 người dùng mô phỏng, tỷ lệ đạt chuẩn là 0.69 khi tắt radix cache và 0.78 khi bật. Chín điểm, dù hit rate chỉ là 14.9 phần trăm, vì mỗi lần hit bỏ được việc prefill. Đây là một seed. Trên L40S, ba seed, cả SGLang và vLLM, lợi ích nhỏ hơn: hai đến bốn điểm, vì GPU này dư sức prefill hơn. Thứ hai, cache FP8 là 72 KiB mỗi token, bằng một nửa bf16. FP8 cho cả trọng số và cache cho số người dùng gấp khoảng hai lần bf16.

## Slide 27 — Bằng chứng của chúng tôi 2: HiCache 8 GB không giúp gì

[~40s]

Vậy tại sao HiCache 8 GB không đổi gì? Số đo: hit là 14.6 phần trăm so với 14.9, và tỷ lệ đạt chuẩn là 0.78 ở cả hai. Mô phỏng CPU của nhóm cho thấy điều ngược lại. 8 GB là 108 nghìn token, nhỏ hơn GPU pool 154 nghìn token. Và HiCache ghi xuyên qua (write-through), nên bản sao ở host chỉ là cái bóng của những gì GPU đang giữ. Với host pool 16 GB, hit gần như không nhúc nhích, từ 21.6 lên 22.7 phần trăm. Nó chỉ tăng khi host pool gấp hai, bốn hoặc chín lần GPU pool.

## Slide 28 — Bằng chứng của chúng tôi 3: host pool lớn làm tăng hit; SLO chỉ tăng khi GPU bận

[~45s]

Vậy thử host pool lớn thì sao? Trên một L4 với host pool 64 GB, ở 520 người dùng, hit tăng từ 16.0 lên 29.2 phần trăm, và tỷ lệ đạt chuẩn tăng từ 0.582 lên 0.770. Đó là một seed. Nhóm làm lại trên một L40S với ba seed, host pool gấp bốn lần GPU pool. Hit tăng gấp ba, từ khoảng 5 lên khoảng 15 phần trăm, nhưng tỷ lệ đạt không nhúc nhích. Lý do: L4 lúc đó chạy gấp đôi ngưỡng của nó, còn L40S chỉ ở một phần ba. Vậy offload chỉ có lợi khi prefill là nút thắt.

## Slide 29 — Kết quả âm tính trên L4

[~40s]

Không phải cái gì cũng chạy tốt,. Nhóm tách prefill và decode trên hai GPU L4 nối bằng PCIe. Tỷ lệ đạt chuẩn là 0.569 ở 400 người dùng và 0.243 ở 520, so với 0.916 và 0.951 của hai replica với định tuyến theo độ dài. Nguyên nhân không phải việc chuyển KV, vì nó chỉ khoảng 0.03 giây. Nguyên nhân là hàng đợi prefill duy nhất, nơi mọi prompt dài xếp hàng sau nhau. Kết quả âm tính ở đây nghĩa là không phải ở đây, chứ không phải không bao giờ.

## Slide 30 — Vấn đề còn mở

[~35s]

Còn ba vấn đề mở. Một: tái sử dụng vượt ra ngoài prefix khớp chính xác. Chỉ cần một token đầu bị đổi là cây radix và hash block đều đứt. Hai: các phương pháp có mất mát trên workload thật. Việc loại bỏ token trên trợ lý hội thoại nhiều lượt chưa được kiểm tra. Ba: chia sẻ so với cô lập. Cache dùng chung nào cũng lộ qua thời gian, và trên L40S lúc rảnh, một lần thử là đủ. Salt theo từng người dùng xóa được rò rỉ, nhưng cũng xóa luôn hit rate.

## Slide 31 — Tóm tắt: mỗi kỹ thuật tiết kiệm gì và tốn gì

[~45s]

Thay đổi kiến trúc tiết kiệm nhiều nhất, nhưng chúng được quyết định từ lúc huấn luyện. Lượng tử hóa là bước đầu rẻ tiền. Tái sử dụng prefix cho nhóm chín điểm trên L4 và hai đến bốn điểm trên L40S, với cái giá là rò rỉ qua thời gian. Offload làm tăng hit, nhưng tỷ lệ đạt chỉ tốt lên khi GPU bận. Tách prefill và decode thất bại trên L4; định tuyến có lợi nhờ cân bằng hàng đợi. Vậy với một hệ thống như của nhóm, thứ tự là: FP8, prefix cache, định tuyến cân bằng, rồi một host pool lớn ở nơi prefill là nút thắt.

## Slide 32 — Tài liệu tham khảo (1 trên 3)

[~10s]
[bỏ qua hoặc 10 s]

Ba slide tiếp theo là tài liệu tham khảo. Cái gì mình chưa xác nhận được thì đánh dấu là chưa kiểm chứng.

## Slide 33 — Tài liệu tham khảo (2 trên 3)

[~10s]
[bỏ qua hoặc 10 s]

Các bài về loại bỏ token, tài liệu framework, Mooncake, DistServe và Splitwise.

## Slide 34 — Tài liệu tham khảo (3 trên 3)

[~10s]
[bỏ qua hoặc 10 s]

Cảm ơn các bạn. Các lần chạy L40S của nhóm nằm ở changelog, bước 238 đến 242. Mọi câu hỏi đều được chào đón.
