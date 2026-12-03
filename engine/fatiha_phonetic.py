"""
Hafs phonetic transcription of Al-Fatiha as recited with a stop at the end of
every ayah (murattal / mujawwad).  One entry per word; each phone is
(symbol, class, tag) where tag carries the tajweed rule the checker needs.

classes: V short vowel, VV long vowel / madd, N nasal, L liquid/glide,
FU voiceless fricative, FV voiced fricative, S stop, Q pharyngeal/glottal
"""
H = "harakah"

def P(sym, cls, tag=""):
    return (sym, cls, tag)

a, i, u = P("a", "V"), P("i", "V"), P("u", "V")
aa = lambda tag="tabii:2": P("aa", "VV", tag)
ii = lambda tag="tabii:2": P("ii", "VV", tag)
uu = lambda tag="tabii:2": P("uu", "VV", tag)

AYAT = [
  # 0: isti'adha
  [("أَعُوذُ", [P("ʔ","S"), a, P("ʕ","Q"), uu(), P("ð","FV"), u]),
   ("بِاللَّهِ", [P("b","S"), i, P("l","L","lam_jalala:tarqeeq"), P("l","L","lam_jalala:tarqeeq"), aa(), P("h","FU"), i]),
   ("مِنَ", [P("m","N"), i, P("n","N"), a]),
   ("الشَّيْطَانِ", [P("ʃ","FU","shamsiyya"), P("ʃ","FU"), a, P("y","L","leen"), P("tˤ","S","tafkheem"), aa("tabii:2|mufakham"), P("n","N"), i]),
   ("الرَّجِيمِ", [P("r","L","shamsiyya|tarqeeq_kasr_after"), P("r","L"), a, P("dʒ","S","qalqalah_letter"), ii("arid:2/4/6"), P("m","N","waqf")])],
  # 1: basmala
  [("بِسْمِ", [P("b","S"), i, P("s","FU","hams|safeer"), P("m","N"), i]),
   ("اللَّهِ", [P("l","L","lam_jalala:tarqeeq"), P("l","L","lam_jalala:tarqeeq"), aa(), P("h","FU"), i]),
   ("الرَّحْمَٰنِ", [P("r","L","shamsiyya|tafkheem"), P("r","L","tafkheem"), a, P("ħ","FU","hams"), P("m","N"), aa(), P("n","N"), i]),
   ("الرَّحِيمِ", [P("r","L","shamsiyya|tafkheem"), P("r","L","tafkheem"), a, P("ħ","FU"), ii("arid:2/4/6"), P("m","N","waqf")])],
  # 2
  [("الْحَمْدُ", [P("ʔ","S"), a, P("l","L","qamariyya:izhar"), P("ħ","FU","hams"), a, P("m","N","izhar_shafawi"), P("d","S"), u]),
   ("لِلَّهِ", [P("l","L"), i, P("l","L","lam_jalala:tarqeeq"), P("l","L","lam_jalala:tarqeeq"), aa(), P("h","FU"), i]),
   ("رَبِّ", [P("r","L","tafkheem"), a, P("b","S","shadda"), P("b","S"), i]),
   ("الْعَالَمِينَ", [P("l","L","qamariyya:izhar"), P("ʕ","Q"), aa(), P("l","L"), a, P("m","N"), ii("arid:2/4/6"), P("n","N","waqf")])],
  # 3
  [("الرَّحْمَٰنِ", [P("ʔ","S"), a, P("r","L","shamsiyya|tafkheem"), P("r","L","tafkheem"), a, P("ħ","FU","hams"), P("m","N"), aa(), P("n","N"), i]),
   ("الرَّحِيمِ", [P("r","L","shamsiyya|tafkheem"), P("r","L","tafkheem"), a, P("ħ","FU"), ii("arid:2/4/6"), P("m","N","waqf")])],
  # 4
  [("مَالِكِ", [P("m","N"), aa(), P("l","L"), i, P("k","S","hams"), i]),
   ("يَوْمِ", [P("y","L"), a, P("w","L","leen:no_madd"), P("m","N"), i]),
   ("الدِّينِ", [P("d","S","shamsiyya"), P("d","S"), ii("arid:2/4/6"), P("n","N","waqf")])],
  # 5
  [("إِيَّاكَ", [P("ʔ","S"), i, P("y","L","shadda"), P("y","L"), aa(), P("k","S","hams"), a]),
   ("نَعْبُدُ", [P("n","N"), a, P("ʕ","Q","sakin"), P("b","S","qalqalah_sughra"), u, P("d","S"), u]),
   ("وَإِيَّاكَ", [P("w","L"), a, P("ʔ","S"), i, P("y","L","shadda"), P("y","L"), aa(), P("k","S","hams"), a]),
   ("نَسْتَعِينُ", [P("n","N"), a, P("s","FU","hams|safeer"), P("t","S","hams"), a, P("ʕ","Q"), ii("arid:2/4/6"), P("n","N","waqf")])],
  # 6
  [("اهْدِنَا", [P("ʔ","S"), i, P("h","FU","hams:sakin"), P("d","S"), i, P("n","N"), P("a","V","alif_dropped_wasl")]),
   ("الصِّرَاطَ", [P("sˤ","FU","shamsiyya|itbaq|tafkheem|safeer"), P("sˤ","FU"), i, P("r","L","tafkheem"), aa("tabii:2|mufakham"), P("tˤ","S","itbaq"), a]),
   ("الْمُسْتَقِيمَ", [P("l","L","qamariyya:izhar"), P("m","N"), u, P("s","FU","hams|safeer"), P("t","S"), a, P("q","S","istila:kasr"), ii("arid:2/4/6"), P("m","N","waqf")])],
  # 7
  [("صِرَاطَ", [P("sˤ","FU","tafkheem:kasr"), i, P("r","L","tafkheem"), aa("tabii:2|mufakham"), P("tˤ","S","itbaq"), a]),
   ("الَّذِينَ", [P("l","L","shadda"), P("l","L"), a, P("ð","FV","rakhawa"), ii(), P("n","N"), a]),
   ("أَنْعَمْتَ", [P("ʔ","S"), a, P("n","N","izhar_halqi"), P("ʕ","Q"), a, P("m","N","izhar_shafawi"), P("t","S"), a]),
   ("عَلَيْهِمْ", [P("ʕ","Q"), a, P("l","L"), a, P("y","L","leen"), P("h","FU"), i, P("m","N","izhar_shafawi")]),
   ("غَيْرِ", [P("ɣ","FV","istila"), a, P("y","L","leen"), P("r","L","tarqeeq"), i]),
   ("الْمَغْضُوبِ", [P("l","L","qamariyya:izhar"), P("m","N"), a, P("ɣ","FV","istila:sakin"), P("dˤ","S","istitalah|itbaq|jahr"), uu(), P("b","S"), i]),
   ("عَلَيْهِمْ", [P("ʕ","Q"), a, P("l","L"), a, P("y","L","leen"), P("h","FU"), i, P("m","N","izhar_shafawi")]),
   ("وَلَا", [P("w","L"), a, P("l","L"), P("a","V","alif_dropped_wasl")]),
   ("الضَّالِّينَ", [P("dˤ","S","shamsiyya|istitalah|itbaq"), P("dˤ","S"), aa("lazim_kalimi_muthaqqal:6"), P("l","L","shadda|tarqeeq"), P("l","L"), ii("arid:2/4/6"), P("n","N","waqf")])],
]
