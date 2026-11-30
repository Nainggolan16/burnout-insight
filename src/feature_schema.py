"""Training-aligned feature order and input schema from df_prepared.csv."""

FEATURE_GROUPS = (
    {
        "name": "Akademik",
        "features": (
            ("Semester", "Semester"),
            ("Jumlah_SKS", "Jumlah SKS"),
            ("Status_Bekerja", "Status Bekerja"),
            ("Beban_Perkuliahan", "Beban Perkuliahan"),
            ("Tekanan_Jumlah_Tugas", "Tekanan Jumlah Tugas"),
            ("Tekanan_Deadline", "Tekanan Deadline"),
            ("Kesulitan_Memahami_Materi", "Kesulitan Memahami Materi"),
            ("Tekanan_Ujian", "Tekanan Ujian"),
            ("Kesulitan_Manajemen_Waktu", "Kesulitan Manajemen Waktu"),
            ("Durasi_Belajar_Mandiri", "Durasi Belajar Mandiri"),
            ("Persentase_Kehadiran", "Persentase Kehadiran"),
        ),
    },
    {
        "name": "Psikologis",
        "features": (
            ("Kesulitan_Mengendalikan_Tekanan", "Kesulitan Mengendalikan Tekanan"),
            ("Tingkat_Kekhawatiran", "Tingkat Kekhawatiran"),
            ("Pengendalian_Emosi", "Pengendalian Emosi"),
            ("Dukungan_Sosial", "Dukungan Sosial"),
            ("Dukungan_Keluarga", "Dukungan Keluarga"),
            ("Keseimbangan_Psikologis", "Keseimbangan Psikologis"),
        ),
    },
    {
        "name": "Gaya Hidup",
        "features": (
            ("Durasi_Tidur", "Durasi Tidur"),
            ("Kualitas_Tidur", "Kualitas Tidur"),
            ("Keteraturan_Jadwal_Tidur", "Keteraturan Jadwal Tidur"),
            ("Keteraturan_Pola_Makan", "Keteraturan Pola Makan"),
            ("Frekuensi_Aktivitas_Fisik", "Frekuensi Aktivitas Fisik"),
            ("Durasi_Penggunaan_Gadget", "Durasi Penggunaan Gadget"),
            ("Frekuensi_Konsumsi_Kafein", "Frekuensi Konsumsi Kafein"),
        ),
    },
    {
        "name": "Personal",
        "features": (
            ("Kondisi_Finansial", "Kondisi Finansial"),
            ("Status_Merokok", "Status Merokok"),
            ("Konsumsi_Alkohol", "Konsumsi Alkohol"),
            ("Status_Hubungan_Romantis", "Status Hubungan Romantis"),
        ),
    },
)

FEATURE_COLUMNS = tuple(
    column_name
    for group in FEATURE_GROUPS
    for column_name, _display_label in group["features"]
)

SEMESTER_CATEGORIES = (
    "Semester 1",
    "Semester 3",
    "Semester 5",
    "Semester 7",
    "Semester 9",
    "Semester 11",
    "Semester 13",
)


def _integer(minimum, maximum):
    return {
        "kind": "integer",
        "dtype": "int64",
        "model_dtype": "int64",
        "nullable": False,
        "min_value": minimum,
        "max_value": maximum,
    }


def _number(minimum, maximum, step):
    return {
        "kind": "number",
        "dtype": "float64",
        "model_dtype": "float64",
        "nullable": False,
        "min_value": minimum,
        "max_value": maximum,
        "step": step,
    }


def _category(categories, model_dtype="object"):
    return {
        "kind": "category",
        "dtype": "object",
        "model_dtype": model_dtype,
        "nullable": False,
        "categories": tuple(categories),
    }


# Ranges and categories below are observed in the local prepared dataset.
# Semester and string categories are converted/preserved by preprocessing.py
# exactly as in the training notebook. No scaling or category encoding is used.
FEATURE_SCHEMA = {
    "Semester": _category(SEMESTER_CATEGORIES, model_dtype="int64"),
    "Jumlah_SKS": _integer(3, 20),
    "Status_Bekerja": _category(("Ya", "Tidak")),
    "Beban_Perkuliahan": _integer(1, 5),
    "Tekanan_Jumlah_Tugas": _integer(1, 5),
    "Tekanan_Deadline": _integer(1, 5),
    "Kesulitan_Memahami_Materi": _integer(1, 5),
    "Tekanan_Ujian": _integer(1, 5),
    "Kesulitan_Manajemen_Waktu": _integer(1, 5),
    "Durasi_Belajar_Mandiri": _integer(0, 12),
    "Persentase_Kehadiran": _integer(13, 100),
    "Kesulitan_Mengendalikan_Tekanan": _integer(1, 5),
    "Tingkat_Kekhawatiran": _integer(1, 5),
    "Pengendalian_Emosi": _integer(1, 5),
    "Dukungan_Sosial": _integer(1, 5),
    "Dukungan_Keluarga": _integer(1, 5),
    "Keseimbangan_Psikologis": _integer(1, 5),
    "Durasi_Tidur": _number(1.0, 16.0, 0.5),
    "Kualitas_Tidur": _integer(1, 5),
    "Keteraturan_Jadwal_Tidur": _integer(1, 5),
    "Keteraturan_Pola_Makan": _integer(1, 5),
    "Frekuensi_Aktivitas_Fisik": _integer(0, 7),
    "Durasi_Penggunaan_Gadget": _integer(0, 12),
    "Frekuensi_Konsumsi_Kafein": _integer(0, 7),
    "Kondisi_Finansial": _integer(1, 5),
    "Status_Merokok": _category(("Ya", "Tidak")),
    "Konsumsi_Alkohol": _category(("Ya", "Tidak")),
    "Status_Hubungan_Romantis": _category(("Ya", "Tidak")),
}


def is_feature_schema_verified():
    """Return true only when every model input has a complete definition."""
    if set(FEATURE_SCHEMA) != set(FEATURE_COLUMNS):
        return False

    for column_name in FEATURE_COLUMNS:
        spec = FEATURE_SCHEMA[column_name]
        kind = spec.get("kind")
        dtype = spec.get("dtype")
        model_dtype = spec.get("model_dtype")

        if kind not in {"integer", "number", "category", "text"}:
            return False
        if not dtype or not model_dtype or "nullable" not in spec:
            return False

        if kind == "integer":
            if dtype not in {"int8", "int16", "int32", "int64", "Int64"}:
                return False
            if "min_value" not in spec or "max_value" not in spec:
                return False
        elif kind == "number":
            if dtype not in {"float32", "float64", "Float64"}:
                return False
            if "min_value" not in spec or "max_value" not in spec or "step" not in spec:
                return False
        elif kind == "category":
            if not spec.get("categories"):
                return False
            if dtype not in {"object", "string", "category", "bool"}:
                return False
        elif kind == "text" and dtype not in {"object", "string"}:
            return False

        if column_name == "Semester":
            if kind != "category" or not allowed_categories(column_name, spec):
                return False
            if model_dtype != "int64":
                return False
        if column_name == "Jumlah_SKS" and kind in {"integer", "number"}:
            try:
                if effective_max_value(column_name, spec) < spec["min_value"]:
                    return False
            except (TypeError, ValueError):
                return False

        minimum = spec.get("min_value")
        maximum = effective_max_value(column_name, spec) if kind in {"integer", "number"} else spec.get("max_value")
        if minimum is not None and maximum is not None:
            try:
                if minimum > maximum:
                    return False
            except TypeError:
                return False

    return True


def allowed_categories(column_name, spec=None):
    """Return data-backed dropdown values with the research constraints applied."""
    spec = spec if spec is not None else FEATURE_SCHEMA.get(column_name, {})
    categories = list(spec.get("categories", ()))
    if column_name == "Semester":
        return [value for value in categories if _is_odd_semester(value)]
    if column_name == "Jumlah_SKS":
        return [value for value in categories if _number_value(value) is not None and _number_value(value) <= 20]
    return categories


def effective_max_value(column_name, spec):
    maximum = spec["max_value"]
    return min(maximum, 20) if column_name == "Jumlah_SKS" else maximum


def _is_odd_semester(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, str) and value.startswith("Semester "):
        value = value.removeprefix("Semester ")
    numeric = _number_value(value)
    return numeric is not None and numeric.is_integer() and int(numeric) % 2 == 1


def _number_value(value):
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


assert len(FEATURE_COLUMNS) == 28
assert len(set(FEATURE_COLUMNS)) == 28
assert is_feature_schema_verified()
