"""Human-friendly Indonesian labels, questions, and Likert scale explanations."""

LIKERT_INTENSITY = {
    1: "1 · Sangat Rendah",
    2: "2 · Rendah",
    3: "3 · Sedang",
    4: "4 · Tinggi",
    5: "5 · Sangat Tinggi",
}

LIKERT_WORKLOAD = {
    1: "1 · Sangat Ringan",
    2: "2 · Ringan",
    3: "3 · Sedang",
    4: "4 · Berat",
    5: "5 · Sangat Berat",
}

LIKERT_DIFFICULTY = {
    1: "1 · Sangat Mudah",
    2: "2 · Mudah",
    3: "3 · Cukup Sulit",
    4: "4 · Sulit",
    5: "5 · Sangat Sulit",
}

LIKERT_QUALITY = {
    1: "1 · Sangat Buruk",
    2: "2 · Buruk",
    3: "3 · Cukup Baik",
    4: "4 · Baik",
    5: "5 · Sangat Baik",
}

LIKERT_SUPPORT = {
    1: "1 · Sangat Rendah",
    2: "2 · Rendah",
    3: "3 · Cukup",
    4: "4 · Tinggi",
    5: "5 · Sangat Tinggi",
}

LIKERT_REGULARITY = {
    1: "1 · Tidak Teratur",
    2: "2 · Kurang Teratur",
    3: "3 · Cukup Teratur",
    4: "4 · Teratur",
    5: "5 · Sangat Teratur",
}

LIKERT_FINANCIAL = {
    1: "1 · Sangat Sulit",
    2: "2 · Sulit",
    3: "3 · Cukup",
    4: "4 · Baik",
    5: "5 · Sangat Baik",
}

GROUP_META = {
    "Akademik": {
        "code": "01",
        "tab_label": "01 · Akademik",
        "subtitle": "Beban kuliah, tekanan tugas & ujian, manajemen waktu, serta keterlibatan belajar.",
        "accent": "#0f766e",
    },
    "Psikologis": {
        "code": "02",
        "tab_label": "02 · Psikologis",
        "subtitle": "Pengelolaan tekanan, kekhawatiran, regulasi emosi, dan dukungan lingkungan.",
        "accent": "#2563eb",
    },
    "Gaya Hidup": {
        "code": "03",
        "tab_label": "03 · Gaya Hidup",
        "subtitle": "Pola tidur, pola makan, aktivitas fisik, penggunaan gadget, dan konsumsi kafein.",
        "accent": "#059669",
    },
    "Personal": {
        "code": "04",
        "tab_label": "04 · Personal",
        "subtitle": "Kondisi finansial dan kebiasaan serta status personal mahasiswa.",
        "accent": "#6366f1",
    },
}

FEATURE_UI = {
    # --- Akademik ---
    "Semester": {
        "label": "Semester Saat Ini",
        "question": "Pilih semester ganjil yang sedang Anda jalani saat ini.",
        "control": "semester",
        "scale_note": "Pilihan mengikuti cakupan data pelatihan (Semester 1 hingga 13 ganjil).",
        "sample": "Semester 5",
    },
    "Jumlah_SKS": {
        "label": "Jumlah SKS",
        "question": "Total Satuan Kredit Semester (SKS) yang Anda ambil pada semester ini.",
        "control": "slider",
        "unit": "SKS",
        "format": "%d SKS",
        "default": 18,
        "sample": 18,
    },
    "Status_Bekerja": {
        "label": "Status Bekerja",
        "question": "Apakah Anda sedang kuliah sambil bekerja (penuh waktu, paruh waktu, atau rutin)?",
        "control": "binary",
        "option_labels": {"Tidak": "Tidak Bekerja", "Ya": "Ya, Sambil Bekerja"},
        "sample": "Tidak",
    },
    "Beban_Perkuliahan": {
        "label": "Beban Perkuliahan",
        "question": "Seberapa berat total beban perkuliahan yang Anda rasakan pada semester ini?",
        "control": "likert",
        "scale_labels": LIKERT_WORKLOAD,
        "anchors": ("Sangat Ringan", "Sangat Berat"),
        "sample": 3,
    },
    "Tekanan_Jumlah_Tugas": {
        "label": "Tekanan Jumlah Tugas",
        "question": "Seberapa besar tekanan yang Anda rasakan akibat banyaknya jumlah tugas kuliah?",
        "control": "likert",
        "scale_labels": LIKERT_INTENSITY,
        "anchors": ("Sangat Rendah", "Sangat Tinggi"),
        "sample": 4,
    },
    "Tekanan_Deadline": {
        "label": "Tekanan Deadline",
        "question": "Seberapa besar tekanan akibat tenggat waktu (deadline) pengumpulan tugas?",
        "control": "likert",
        "scale_labels": LIKERT_INTENSITY,
        "anchors": ("Sangat Rendah", "Sangat Tinggi"),
        "sample": 4,
    },
    "Kesulitan_Memahami_Materi": {
        "label": "Kesulitan Memahami Materi",
        "question": "Seberapa sulit Anda memahami materi perkuliahan yang diajarkan di kelas?",
        "control": "likert",
        "scale_labels": LIKERT_DIFFICULTY,
        "anchors": ("Sangat Mudah", "Sangat Sulit"),
        "sample": 3,
    },
    "Tekanan_Ujian": {
        "label": "Tekanan Ujian",
        "question": "Seberapa besar tekanan atau stres yang Anda rasakan saat menghadapi ujian/evaluasi?",
        "control": "likert",
        "scale_labels": LIKERT_INTENSITY,
        "anchors": ("Sangat Rendah", "Sangat Tinggi"),
        "sample": 3,
    },
    "Kesulitan_Manajemen_Waktu": {
        "label": "Kesulitan Manajemen Waktu",
        "question": "Seberapa sulit Anda mengatur waktu antara kuliah, tugas, istirahat, dan kegiatan lain?",
        "control": "likert",
        "scale_labels": LIKERT_DIFFICULTY,
        "anchors": ("Sangat Mudah", "Sangat Sulit"),
        "sample": 3,
    },
    "Durasi_Belajar_Mandiri": {
        "label": "Durasi Belajar Mandiri",
        "question": "Rata-rata durasi belajar mandiri di luar jam perkuliahan per hari.",
        "control": "slider",
        "unit": "jam/hari",
        "format": "%d jam/hari",
        "default": 2,
        "sample": 2,
    },
    "Persentase_Kehadiran": {
        "label": "Persentase Kehadiran",
        "question": "Perkiraan tingkat kehadiran Anda di kelas sepanjang semester ini.",
        "control": "slider",
        "unit": "%",
        "format": "%d%%",
        "default": 90,
        "sample": 90,
    },
    # --- Psikologis ---
    "Kesulitan_Mengendalikan_Tekanan": {
        "label": "Kesulitan Mengendalikan Tekanan",
        "question": "Seberapa sulit Anda mengelola stres atau tekanan yang muncul selama kuliah?",
        "control": "likert",
        "scale_labels": LIKERT_DIFFICULTY,
        "anchors": ("Sangat Mudah", "Sangat Sulit"),
        "sample": 3,
    },
    "Tingkat_Kekhawatiran": {
        "label": "Tingkat Kekhawatiran",
        "question": "Seberapa tinggi rasa khawatir atau cemas Anda terkait perkuliahan dan hasil studi?",
        "control": "likert",
        "scale_labels": LIKERT_INTENSITY,
        "anchors": ("Sangat Rendah", "Sangat Tinggi"),
        "sample": 4,
    },
    "Pengendalian_Emosi": {
        "label": "Pengendalian Emosi",
        "question": "Seberapa baik kemampuan Anda mengendalikan emosi saat menghadapi hambatan kuliah?",
        "control": "likert",
        "scale_labels": LIKERT_QUALITY,
        "anchors": ("Sangat Buruk", "Sangat Baik"),
        "sample": 3,
    },
    "Dukungan_Sosial": {
        "label": "Dukungan Sosial",
        "question": "Seberapa besar dukungan yang Anda terima dari teman sebaya atau lingkungan sosial?",
        "control": "likert",
        "scale_labels": LIKERT_SUPPORT,
        "anchors": ("Sangat Rendah", "Sangat Tinggi"),
        "sample": 4,
    },
    "Dukungan_Keluarga": {
        "label": "Dukungan Keluarga",
        "question": "Seberapa besar dukungan emosional maupun praktis yang Anda terima dari keluarga?",
        "control": "likert",
        "scale_labels": LIKERT_SUPPORT,
        "anchors": ("Sangat Rendah", "Sangat Tinggi"),
        "sample": 4,
    },
    "Keseimbangan_Psikologis": {
        "label": "Keseimbangan Psikologis",
        "question": "Seberapa seimbang dan stabil kondisi mental/psikologis Anda secara keseluruhan?",
        "control": "likert",
        "scale_labels": LIKERT_QUALITY,
        "anchors": ("Sangat Buruk", "Sangat Baik"),
        "sample": 3,
    },
    # --- Gaya Hidup ---
    "Durasi_Tidur": {
        "label": "Durasi Tidur",
        "question": "Rata-rata lama tidur Anda setiap hari (dalam jam).",
        "control": "slider",
        "unit": "jam/hari",
        "format": "%.1f jam",
        "default": 6.0,
        "sample": 6.0,
    },
    "Kualitas_Tidur": {
        "label": "Kualitas Tidur",
        "question": "Bagaimana kualitas tidur Anda (nyenyak dan terasa segar saat bangun)?",
        "control": "likert",
        "scale_labels": LIKERT_QUALITY,
        "anchors": ("Sangat Buruk", "Sangat Baik"),
        "sample": 3,
    },
    "Keteraturan_Jadwal_Tidur": {
        "label": "Keteraturan Jadwal Tidur",
        "question": "Seberapa teratur jam tidur dan jam bangun Anda setiap harinya?",
        "control": "likert",
        "scale_labels": LIKERT_REGULARITY,
        "anchors": ("Sangat Tidak Teratur", "Sangat Teratur"),
        "sample": 3,
    },
    "Keteraturan_Pola_Makan": {
        "label": "Keteraturan Pola Makan",
        "question": "Seberapa teratur jadwal dan pola makan Anda sehari-hari?",
        "control": "likert",
        "scale_labels": LIKERT_REGULARITY,
        "anchors": ("Sangat Tidak Teratur", "Sangat Teratur"),
        "sample": 3,
    },
    "Frekuensi_Aktivitas_Fisik": {
        "label": "Frekuensi Aktivitas Fisik",
        "question": "Berapa hari dalam seminggu Anda rutin berolahraga atau beraktivitas fisik?",
        "control": "frequency",
        "scale_note": "0 hari = Tidak pernah · 7 hari = Setiap hari",
        "sample": 2,
    },
    "Durasi_Penggunaan_Gadget": {
        "label": "Durasi Penggunaan Gadget",
        "question": "Rata-rata waktu penggunaan gadget/layar (HP, laptop, dll.) per hari.",
        "control": "slider",
        "unit": "jam/hari",
        "format": "%d jam/hari",
        "default": 6,
        "sample": 6,
    },
    "Frekuensi_Konsumsi_Kafein": {
        "label": "Frekuensi Konsumsi Kafein",
        "question": "Berapa hari dalam seminggu Anda mengonsumsi kopi, teh berkafein, atau minuman energi?",
        "control": "frequency",
        "scale_note": "0 hari = Tidak pernah · 7 hari = Setiap hari",
        "sample": 3,
    },
    # --- Personal ---
    "Kondisi_Finansial": {
        "label": "Kondisi Finansial",
        "question": "Bagaimana kondisi keuangan Anda dalam mencukupi kebutuhan studi dan harian?",
        "control": "likert",
        "scale_labels": LIKERT_FINANCIAL,
        "anchors": ("Sangat Sulit", "Sangat Baik"),
        "sample": 3,
    },
    "Status_Merokok": {
        "label": "Status Merokok",
        "question": "Apakah Anda memiliki kebiasaan merokok (rokok konvensional maupun vape)?",
        "control": "binary",
        "option_labels": {"Tidak": "Tidak Merokok", "Ya": "Ya, Merokok"},
        "sample": "Tidak",
    },
    "Konsumsi_Alkohol": {
        "label": "Konsumsi Alkohol",
        "question": "Apakah Anda mengonsumsi minuman beralkohol?",
        "control": "binary",
        "option_labels": {"Tidak": "Tidak Mengonsumsi", "Ya": "Ya, Mengonsumsi"},
        "sample": "Tidak",
    },
    "Status_Hubungan_Romantis": {
        "label": "Status Hubungan Romantis",
        "question": "Apakah Anda saat ini sedang menjalin hubungan romantis?",
        "control": "binary",
        "option_labels": {"Tidak": "Tidak Memiliki Pasangan", "Ya": "Ya, Memiliki Pasangan"},
        "sample": "Tidak",
    },
}

DIMENSION_META = (
    {
        "key": "Exhaustion",
        "subtitle": "Kelelahan Emosional & Fisik",
        "description": "Tingkat kelelahan energi dan stamina belajar akibat tuntutan akademik yang berkepanjangan.",
        "color": "#0f766e",
        "soft_bg": "#f0fdfa",
        "border": "#99f6e4",
    },
    {
        "key": "Cynicism",
        "subtitle": "Sikap Menjauh / Sinisme",
        "description": "Kecenderungan menarik diri, berkurangnya minat, atau bersikap apatis terhadap kegiatan perkuliahan.",
        "color": "#2563eb",
        "soft_bg": "#eff6ff",
        "border": "#bfdbfe",
    },
    {
        "key": "Inefficacy",
        "subtitle": "Penurunan Efikasi Akademik",
        "description": "Perasaan kurang mampu, kurang percaya diri, atau kurang efektif dalam menyelesaikan tuntutan studi.",
        "color": "#6366f1",
        "soft_bg": "#eef2ff",
        "border": "#c7d2fe",
    },
)


def describe_feature_scale(column_name, spec):
    """Return a short human-readable description of a feature's valid scale."""
    ui = FEATURE_UI.get(column_name, {})
    control = ui.get("control")
    if control == "likert":
        low, high = ui["anchors"]
        return f"Likert 1–5 (1 = {low}, 5 = {high})"
    if control == "frequency":
        return "0–7 hari/minggu"
    if control == "slider":
        unit = ui.get("unit", "")
        return f"{spec['min_value']}–{spec['max_value']} {unit}".strip()
    if control == "semester":
        return "Semester 1, 3, 5, 7, 9, 11, 13"
    if control == "binary":
        return "Ya / Tidak"
    return str(spec.get("kind", ""))
