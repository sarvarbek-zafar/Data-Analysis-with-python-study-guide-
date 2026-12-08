"""
14-bob: o'zbek matni bilan ishlash uchun yordamchi funksiyalar va namuna
ma'lumot (mijoz sharhlari) generatori.

    from matn import (apostrof_normallash, kirill_lotin, lotin_kirill,
                      telefon_normallash, tokenlar, sharhlar_yarat)
"""
import re
import unicodedata
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- tutuq
# o' va g' uchun ishlatiladigan barcha "o'xshash" belgilar
APOSTROFLAR = "'\u2018\u2019\u02bb\u02bc`\u00b4"     # ' ‘ ’ ʻ ʼ ` ´


def apostrof_normallash(matn, belgi="'"):
    """Barcha tutuq/apostrof variantlarini bitta belgiga keltiradi."""
    if not isinstance(matn, str):
        return matn
    return re.sub(f"[{APOSTROFLAR}]", belgi, matn)


def rasmiy_imlo(matn):
    """o', g' dan keyin -- ʻ (U+02BB), boshqa joyda -- ʼ (U+02BC)."""
    matn = apostrof_normallash(matn)
    matn = re.sub(r"([oOgG])'", "\\1\u02bb", matn)
    return matn.replace("'", "\u02bc")


# ------------------------------------------------------- kirill -> lotin
KL = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z",
      "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
      "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x",
      "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'", "ь": "", "ы": "i", "э": "e",
      "ю": "yu", "я": "ya", "ё": "yo", "ў": "o'", "қ": "q", "ғ": "g'",
      "ҳ": "h"}
UNLILAR = set("аеёиоуўэюяaeiou")


def kirill_lotin(matn):
    """O'zbek kirill yozuvini lotin yozuviga o'giradi (asosiy qoidalar)."""
    if not isinstance(matn, str):
        return matn
    natija = []
    for i, h in enumerate(matn):
        k = h.lower()
        oldingi = matn[i - 1].lower() if i > 0 else " "
        if k == "е":
            # so'z boshida, unli yoki ъ/ь dan keyin -- "ye"
            lat = "ye" if (not oldingi.isalpha() or oldingi in UNLILAR
                           or oldingi in "ъь") else "e"
        elif k == "ц":
            # unlidan keyin -- "ts", boshqa joyda -- "s"
            lat = "ts" if oldingi in UNLILAR else "s"
        elif k in KL:
            lat = KL[k]
        else:
            natija.append(h)
            continue
        if h.isupper():
            keyingi = matn[i + 1] if i + 1 < len(matn) else " "
            oldingi_asl = matn[i - 1] if i > 0 else " "
            butun_katta = keyingi.isupper() or (not keyingi.isalpha()
                                                and oldingi_asl.isupper())
            lat = lat.upper() if butun_katta else lat.capitalize()
        natija.append(lat)
    return "".join(natija)


# ------------------------------------------------------- lotin -> kirill
LK_IKKI = [("o'", "ў"), ("g'", "ғ"), ("sh", "ш"), ("ch", "ч"), ("yo", "ё"),
           ("yu", "ю"), ("ya", "я"), ("ye", "е")]
LK_BIR = {"a": "а", "b": "б", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "ҳ",
          "i": "и", "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
          "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в",
          "x": "х", "y": "й", "z": "з", "'": "ъ"}


def lotin_kirill(matn):
    """Lotin yozuvini kirillga o'giradi (soddalashtirilgan: e/э, ts kabi
    istisnolar hisobga olinmaydi)."""
    if not isinstance(matn, str):
        return matn
    s = apostrof_normallash(matn)
    natija, i = [], 0
    while i < len(s):
        juft = s[i:i + 2]
        for lat, kir in LK_IKKI:
            if juft.lower() == lat:
                natija.append(kir.upper() if juft[0].isupper() else kir)
                i += 2
                break
        else:
            h = s[i]
            k = LK_BIR.get(h.lower())
            if k is None:
                natija.append(h)
            else:
                if h.lower() == "e" and (i == 0 or not s[i - 1].isalpha()):
                    k = "э"                     # so'z boshidagi e -- э
                natija.append(k.upper() if h.isupper() else k)
            i += 1
    return "".join(natija)


def yozuv_turi(matn):
    """'lotin', 'kirill', 'aralash' yoki 'yo'q'."""
    kir = len(re.findall(r"[\u0400-\u04FF]", matn))
    lat = len(re.findall(r"[A-Za-z]", matn))
    if kir and lat:
        return "aralash"
    return "kirill" if kir else ("lotin" if lat else "yo'q")


# ---------------------------------------------------------------- telefon
TELEFON_RE = re.compile(r"(?:\+?998[\s\-]?)?\(?(\d{2})\)?[\s\-]?(\d{3})"
                        r"[\s\-]?(\d{2})[\s\-]?(\d{2})")


def telefon_normallash(matn):
    """Matndan birinchi O'zbekiston telefon raqamini +998XXXXXXXXX ko'rinishida
    qaytaradi; topilmasa -- None."""
    m = TELEFON_RE.search(matn) if isinstance(matn, str) else None
    return "+998" + "".join(m.groups()) if m else None


# ---------------------------------------------------------------- so'zlar
SOZ_RE = re.compile(r"[a-zA-Z\u0400-\u04FF']+")
STOP_SOZLAR = set("""va bilan uchun bu u ham lekin emas edi bor yo'q juda
ancha bir shu men biz siz ular mening sizning ekan endi hali ko'p kam
deb dan da ga ni ning o'z hamma har qilib qildi ishlaydi""".split())


def tokenlar(matn, stop=True):
    """Matnni kichik harfli so'zlar ro'yxatiga ajratadi."""
    s = apostrof_normallash(kirill_lotin(matn)).lower()
    sozlar = [w.strip("'") for w in SOZ_RE.findall(s)]
    sozlar = [w for w in sozlar if len(w) > 1]
    return [w for w in sozlar if w not in STOP_SOZLAR] if stop else sozlar


# ---------------------------------------------------------- kayfiyat
IJOBIY_SOZ = set("""yaxshi zo'r ajoyib a'lo mamnun mamnunman tavsiya tez chiroyli
qulay sifatli mazali yoqdi rahmat oson toza yangi xushbo'y tabiiy xushmuomala
puxta yorqin chidaydi""".split())
SALBIY_SOZ = set("""yomon buzildi sekin kutdim farq sifatsiz yirtilgan
shikastlangan o'tgan xafa afsus qimmat past dog' so'kilib tugaydi xira
to'kilgan bermadi ko'tarmadi kelmadi o'chdi bermayman qilmayman""".split())


def kayfiyat(matn):
    """Lug'atga asoslangan oddiy kayfiyat bahosi: ijobiy - salbiy so'zlar.
    "emas" oldidagi so'zning ishorasini teskarisiga o'giradi."""
    if not isinstance(matn, str):
        return np.nan
    sozlar = tokenlar(matn, stop=False)
    ball = 0
    for i, w in enumerate(sozlar):
        w = re.sub(r"(.)\1{2,}", r"\1", w)          # zo'rrr -> zo'r
        b = (w in IJOBIY_SOZ) - (w in SALBIY_SOZ)
        if b and i + 1 < len(sozlar) and sozlar[i + 1] == "emas":
            b = -b
        ball += b
    return ball


# ---------------------------------------------------------- sharhlar
IJOBIY = {
    "Elektronika": ["Telefon juda tez ishlaydi", "Batareyasi uzoq chidaydi",
                    "Ekrani yorqin, kamerasi zo'r", "Quloqchin ovozi ajoyib",
                    "Narxiga nisbatan sifati a'lo"],
    "Kiyim": ["Mato yumshoq, o'lchami to'g'ri keldi", "Ko'ylak rasmdagidek chiroyli",
              "Sifati zo'r, yuvilgandan keyin ham o'zgarmadi",
              "Krossovka qulay, oyoq charchamaydi"],
    "Kitoblar": ["Kitob ajoyib, bir o'tirishda o'qib chiqdim",
                 "Qog'ozi sifatli, muqovasi chiroyli", "Bolalarga juda yoqdi",
                 "Tarjimasi yaxshi, o'qish oson"],
    "Oziq-ovqat": ["Asal tabiiy, mazasi zo'r", "Mahsulot yangi va mazali",
                   "Yong'oq toza, sifatli", "Choy xushbo'y, yana olaman"],
}
SALBIY = {
    "Elektronika": ["Telefon bir haftada buzildi", "Batareyasi tez tugaydi",
                    "Ekranida dog' bor ekan", "Quloqchin ovozi past, sifati yomon"],
    "Kiyim": ["O'lchami to'g'ri kelmadi", "Rasmdagidan butunlay farq qiladi",
              "Mato sifatsiz, birinchi yuvishdayoq rangi o'chdi",
              "Tikuvi so'kilib ketdi"],
    "Kitoblar": ["Kitob varaqlari yirtilgan edi", "Bosma sifati yomon, harflar xira",
                 "Muqovasi shikastlangan holda keldi"],
    "Oziq-ovqat": ["Mahsulot muddati o'tgan ekan", "Asal shakar qo'shilgandek",
                   "Qadoq yirtilgan, ichi to'kilgan"],
}
YETKAZISH_IJOBIY = ["Tez yetkazib berishdi", "Kuryer xushmuomala ekan",
                    "Ertasiga yetib keldi", "Qadoqlash puxta"]
YETKAZISH_SALBIY = ["Yetkazib berish juda sekin", "Ikki hafta kutdim",
                    "Kuryer telefonni ko'tarmadi", "Operator javob bermadi"]
NEYTRAL = ["Oddiy mahsulot", "Narxiga yarasha", "Yomon emas, lekin zo'r ham emas",
           "Kutganimdek", "Umuman olganda normal", "O'rtacha"]
YAKUN_IJOBIY = ["Hammaga tavsiya qilaman!", "Rahmat!", "Juda mamnunman.",
                "Yana buyurtma beraman.", "Zo'r do'kon!"]
YAKUN_SALBIY = ["Boshqa buyurtma bermayman.", "Pulimni qaytarishlarini kutaman.",
                "Tavsiya qilmayman.", "Afsus.", "Juda xafa bo'ldim."]


def _buzish(matn, rng):
    """Real sharhlardagi kabi "shovqin" qo'shadi."""
    r = rng.random()
    if r < 0.30:                                    # apostrof varianti
        matn = matn.replace("'", rng.choice(["\u02bb", "\u2018", "\u2019", "`"]))
    if rng.random() < 0.12:                         # hammasi katta harf
        matn = matn.upper()
    if rng.random() < 0.15:                         # ortiqcha bo'shliq va !!!
        matn = re.sub(" ", "  ", matn, count=1) + " !!!"
    if rng.random() < 0.08:                         # cho'zilgan harf
        matn = re.sub(r"zo'r", "zo'rrr", matn)
    if rng.random() < 0.04:                         # kirill "о" lotin so'zda
        matn = matn.replace("o", "\u043e", 2)
    return matn


def sharhlar_yarat(n=600, seed=14):
    rng = np.random.default_rng(seed)
    kat = rng.choice(list(IJOBIY), n, p=[0.35, 0.3, 0.15, 0.2])
    qatorlar = []
    for i in range(n):
        k = kat[i]
        u = rng.random()
        if u < 0.55:
            yulduz = int(rng.choice([4, 5], p=[0.35, 0.65]))
            qism = [rng.choice(IJOBIY[k])]
            if rng.random() < 0.5:
                qism.append(rng.choice(YETKAZISH_IJOBIY))
            qism.append(rng.choice(YAKUN_IJOBIY))
        elif u < 0.82:
            yulduz = int(rng.choice([1, 2], p=[0.55, 0.45]))
            qism = [rng.choice(SALBIY[k])]
            if rng.random() < 0.5:
                qism.append(rng.choice(YETKAZISH_SALBIY))
            qism.append(rng.choice(YAKUN_SALBIY))
        else:
            yulduz = 3
            qism = [rng.choice(NEYTRAL)]
            if rng.random() < 0.4:
                qism.append(rng.choice(YETKAZISH_IJOBIY + YETKAZISH_SALBIY))
        matn = ". ".join(q.rstrip(".!") for q in qism[:-1]) + ". " + qism[-1] \
            if len(qism) > 1 else qism[0]
        if rng.random() < 0.06:                     # telefon raqami qoldirilgan
            tel = (f"{rng.choice([90, 91, 93, 94, 97, 99])} "
                   f"{rng.integers(100, 1000)} {rng.integers(10, 100)} "
                   f"{rng.integers(10, 100)}")
            matn += rng.choice([f" Aloqa uchun: {tel}", f" Tel: +998 {tel}",
                                f" Menga qo'ng'iroq qiling {tel}"])
        matn = _buzish(matn, rng)
        if rng.random() < 0.18:                     # kirill yozuvida
            matn = lotin_kirill(matn)
        qatorlar.append((i + 1, k, yulduz, matn))
    df = pd.DataFrame(qatorlar, columns=["sharh_id", "kategoriya", "yulduz", "matn"])
    df.loc[rng.choice(n, 5, replace=False), "matn"] = None         # bo'sh sharh
    return df


if __name__ == "__main__":
    s = sharhlar_yarat()
    print(s.head(10).to_string())
