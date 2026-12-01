import pytest

from app.textnorm.vi import normalize_vi, read_int


@pytest.mark.parametrize("n,s", [
    (0, "không"), (5, "năm"), (10, "mười"), (11, "mười một"), (15, "mười lăm"), (21, "hai mươi mốt"),
    (24, "hai mươi bốn"), (25, "hai mươi lăm"), (100, "một trăm"), (101, "một trăm linh một"),
    (110, "một trăm mười"), (1000, "một nghìn"), (1005, "một nghìn không trăm linh năm"),
    (2026, "hai nghìn không trăm hai mươi sáu"), (1_000_000, "một triệu"),
    (1_000_005, "một triệu không trăm linh năm"),
    (1_234_567_890, "một tỷ hai trăm ba mươi bốn triệu năm trăm sáu mươi bảy nghìn tám trăm chín mươi"),
    (2_000_000_000_000, "hai nghìn tỷ"),
])
def test_read_int(n, s):
    assert read_int(n) == s


def test_canonical_sentences():
    assert normalize_vi("Chào bạn, Claude đã hoàn thành công việc.") == "Chào bạn, Clốt đã hoàn thành công việc."
    t = normalize_vi("Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.")
    assert t == ("Hôm nay chỉ số vi en in đếch tăng mười hai phẩy năm điểm, "
                 "thanh khoản đạt hơn hai mươi nghìn tỷ đồng.")
    t = normalize_vi("Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán.")
    assert "bản bin" in t and "ba tét" in t and "mô đun" in t


@pytest.mark.parametrize("src,expect", [
    ("tăng 5,25%", "tăng năm phẩy hai mươi lăm phần trăm"),
    ("giá 100.000đ", "giá một trăm nghìn đồng"),
    ("giá 100.000 đồng", "giá một trăm nghìn đồng"),
    ("trả 50k", "trả năm mươi nghìn"),
    ("$100", "một trăm đô la"),
    ("ngày 30/11/2026", "ngày ba mươi tháng mười một năm hai nghìn không trăm hai mươi sáu"),
    ("sinh 5/4/2000", "sinh ngày năm tháng tư năm hai nghìn"),
    ("lúc 9:30", "lúc chín giờ ba mươi phút"),
    ("lúc 14:05", "lúc mười bốn giờ linh năm phút"),
    ("lúc 12:00", "lúc mười hai giờ"),
    ("hẹn 9h30", "hẹn chín giờ ba mươi"),
    ("gọi 0912345678", "gọi không chín một hai ba bốn năm sáu bảy tám"),
    ("2.500,5", "hai nghìn năm trăm phẩy năm"),
    ("0,05", "không phẩy không năm"),
    ("-5 độ", "âm năm độ"),
    ("5-10 phút", "năm đến mười phút"),
    ("thứ 4", "thứ tư"),
    ("1/2 chai", "một phần hai chai"),
    ("TP.HCM", "Thành phố Hồ Chí Minh"),
    ("km/h", "ki lô mét trên giờ"),
])
def test_patterns(src, expect):
    assert normalize_vi(src) == expect


def test_lexicon_and_acronyms():
    assert normalize_vi("Claude") == "Clốt"
    assert normalize_vi("builds") == "bin"                  # số nhiều
    assert normalize_vi("CPU 16GB") == "xi pi diu mười sáu ghi ga bai"
    assert normalize_vi("AI") == "ây ai"
    assert normalize_vi("ai đó") == "ai đó"                 # 'ai' tiếng Việt không bị đọc thành AI
    assert normalize_vi("XYZ") == "ích quai di"             # viết tắt lạ → đọc từng chữ cái
    assert normalize_vi("SĐT") == "số điện thoại"


def test_vietnamese_plain_text_unchanged():
    s = "Tôi đang ở nhà, bạn có khỏe không?"
    assert normalize_vi(s) == s
    assert normalize_vi("an ba to no") == "an ba to no"      # từ ASCII tiếng Việt không dấu giữ nguyên


def test_cleanup():
    assert normalize_vi("Xem https://x.com/a nhé") == "Xem liên kết nhé"
    assert normalize_vi("**đậm** và `đoạn` 😀") == "đậm và đoạn"
    assert normalize_vi("") == ""
