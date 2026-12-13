# Animals-10 Képosztályozás Multimodális Transfer Learning Megközelítéssel

## 1. A projekt célja
A projekt célja a Hugging Face `Rapidata/Animals-10` adathalmazán található 10 állatosztály (*Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel*) nagy pontosságú osztályozása. A megoldás kezeli az adathalmaz két fő kihívását: az **osztály-kiegyensúlyozatlanságot (class imbalance)** és az **adatszivárgás-mentes (leakage-free) Train / Validation / Test felosztást**.

## 2. Felhasznált technológiák
- **Nyelv és mélytanulási keretrendszer:** Python 3, TensorFlow / Keras (`MobileNetV2`)
- **Képfeldolgozás és adatelemzés:** OpenCV (`cv2`), NumPy, Scikit-learn, Hugging Face `datasets`
- **Vizualizáció:** Matplotlib, Seaborn

## 3. A megvalósítás lépései
1. **Adattisztítás és Szűrés:**
  - Sérült vagy túl kisméretű (`< 32x32 px`) képek kiszűrése.
  - OpenCV alapú minőségellenőrzés: homályos képek (Laplacian variancia `< 30.0`), valamint túl sötét (`< 15.0`) vagy kiégett (`> 245.0`) képek eltávolítása (23 554 képből 23 535 tiszta kép maradt).
2. **Feature Engineering és Normalizálás:**
  - 4 új meta-jellemző kinyerése: eredeti képarány, átlagos fényerő, kontraszt és Canny-élsűrűség.
  - Képek skálázása `[0, 1]` tartományba (majd `MobileNetV2` előfeldolgozás), meta-jellemzők standardizálása (`StandardScaler` kizárólag a tanítóhalmazra illesztve).
3. **Adatfeltárás (EDA) és Adatfelosztás:**
  - Osztályeloszlás és Canny-élsűrűség vizualizációja.
  - Stratifikált felosztás **70% Train / 15% Validation / 15% Test** arányban.
  - In-model adataugmentáció (`RandomFlip`, `RandomRotation`, `RandomZoom`) csak tanítás közben, kiegészítve kiegyensúlyozott osztálysúlyokkal (`class_weight`).
4. **Modellarchitektúra és Tanítás:**
  - Mivel a futtatási környezetben nem állt rendelkezésre dedikált videókártya (GPU), a gyorsabb tanítás és a kiemelkedő pontosság érdekében az előtanított, könnyűsúlyú **`MobileNetV2`** modell került felhasználásra (Transfer Learning, a felső 30 réteg finomhangolásával).
  - Kétbemenetű (multimodális) architektúra: a `MobileNetV2` gerincháló kimenete összefűzve a 4 kinyert meta-jellemzővel, kiegészítve 7 explicit rejtett réteggel (`2 Conv2D + 5 Dense`), `BatchNormalization`, `GlobalAveragePooling2D` és `Dropout` rétegekkel.
  - `EarlyStopping` (`val_loss`, `patience=3`, `restore_best_weights=True`) és `ReduceLROnPlateau` callbackek alkalmazása.

## 4. Eredmények (Teszthalmaz – 3531 kép)
- **Teszt Accuracy:** `96.35%`
- **Balanced Accuracy:** `96.04%`
- **Macro F1-Score:** `0.9588` (cél: `> 0.90`)
- **Weighted F1-Score:** `0.9635` (cél: `> 0.90`)
- Minden egyes állatosztály F1-értéke meghaladta a **0.91**-et (legalacsonyabb: *Sheep* – `0.9139`, legmagasabb: *Spider* – `0.9877`).

## 5. Konklúzió
A CPU-barát, előtanított `MobileNetV2` architektúra finomhangolása, a kinyert meta-jellemzők, valamint a stratifikált adatfelosztás és osztálysúlyozás kombinációja videókártya nélkül is gyorsan, túltanulás nélkül és kiemelkedő általánosító képességgel oldotta meg a 10 osztályos képfelismerési feladatot.