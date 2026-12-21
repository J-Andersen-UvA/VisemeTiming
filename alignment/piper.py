"""Read Dutch phonemes from Piper and map them to viseme candidates."""

import ctypes as C
import os


PHONEME_MAP = {
    phoneme: viseme
    for viseme, phonemes in {
        "bp": "bp", "m": "m", "tdn": "tdn", "fv": "fv", "sz": "sz",
        "shCh": "ʃʒ", "l": "lɫ", "aa": "aɑ", "eh": "eɛ", "ih": "iɪj",
        "oh": "oɔ", "oe": "uʊw", "uu": "yʏ", "eu": "øœ", "schwa": "əɐ",
    }.items()
    for phoneme in phonemes
}


class PiperChunk(C.Structure):
    _fields_ = [
        ("samples", C.c_void_p), ("sampleCount", C.c_size_t),
        ("sampleRate", C.c_int), ("isLast", C.c_bool),
        ("phonemes", C.POINTER(C.c_uint32)), ("phonemeCount", C.c_size_t),
        ("phonemeIds", C.c_void_p), ("idCount", C.c_size_t),
        ("alignments", C.c_void_p), ("alignmentCount", C.c_size_t),
    ]


def piperCandidates(runtime, model):
    with os.add_dll_directory(str(runtime)):
        piper = C.CDLL(str(runtime / "piper.dll"))
        piper.piper_create.argtypes = [C.c_char_p] * 3
        piper.piper_create.restype = C.c_void_p
        piper.piper_free.argtypes = [C.c_void_p]
        piper.piper_free.restype = None
        piper.piper_synthesize_start.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p]
        piper.piper_synthesize_next.argtypes = [C.c_void_p, C.POINTER(PiperChunk)]
        synth = piper.piper_create(str(model).encode(), None, str(runtime / "espeak-ng-data").encode())
        if not synth:
            raise RuntimeError(f"Piper could not load {model}")
        try:
            while True:
                text = yield
                if piper.piper_synthesize_start(synth, text.encode(), None) != 0:
                    raise RuntimeError(f"Piper could not phonemize {text!r}")
                phones = []
                chunk = PiperChunk()
                while True:
                    status = piper.piper_synthesize_next(synth, C.byref(chunk))
                    if status not in (0, 1):
                        raise RuntimeError(f"Piper failed on {text!r}")
                    points = chunk.phonemes[:chunk.phonemeCount] if chunk.phonemes else []
                    phones.extend(chr(point) for i, point in enumerate(points)
                                  if point and (i == 0 or points[i-1] == 0))
                    if status == 1 or chunk.isLast:
                        break
                candidates = []
                for phone in phones:
                    if phone == "ː" and candidates:
                        previous, viseme = candidates[-1]
                        candidates[-1] = (previous + phone, viseme)
                    elif phone.isalpha() and phone not in "ˈˌ":
                        candidates.append((phone, PHONEME_MAP.get(phone, "NULL")))
                yield candidates
        finally:
            piper.piper_free(synth)
